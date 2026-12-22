"""Build and check Dory2 packs from NVIDIA's BF16 or mixed NVFP4/MXFP8/BF16 checkpoints.

Store the 52 physical layers once. Each projection keeps the format assigned by the release.
The runtime chooses the recurrent depth. Its state and caches are separate for each pass.
"""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np

import checkpoint as C
import model_sections as S
from checkpoint_matrices import Checkpoint, MatrixPlan, CODE_CHUNK, TYPE_ID, mxfp8, write_pack
from model_file import ModelFile, Stream, TENSOR_ALIGN, verify_all
import tokenizer

ARCH = "dory2"
LAYERS = "GMGMGAMGMGMGAMGMGMGAMGMGMGAMGMGMGAMGMGMGMGAMGMGMGMGM"
KIND = {"G": "linear_attention", "M": "mlp", "A": "full_attention"}
WIDTH, VOCAB, FF, COND = 3072, 131072, 12288, 256
EXPECTED = {
    "model_type": ARCH, "hidden_size": WIDTH, "vocab_size": VOCAB, "intermediate_size": FF,
    "n_input_layers": 14, "n_recurrent_layers": 24, "n_output_layers": 14,
    "num_hidden_layers": len(LAYERS), "layer_types": [KIND[l] for l in LAYERS],
    "hidden_act": "relu2", "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
    "linear_num_value_heads": 96, "linear_value_head_dim": 32, "linear_num_key_heads": 8,
    "linear_key_head_dim": 64, "linear_conv_kernel_dim": 4, "linear_num_householder": 3,
    "loop_conditioning_hidden_size": COND, "loop_conditioning_max_loops": 4, "loop_adapter_rank": COND,
    "loop_input_mixing": True, "rms_norm_eps": 1e-5, "max_position_embeddings": 262144,
    "tie_word_embeddings": False,
}


def shapes():
    """Names and uncompressed dimensions in checkpoint order (rows, input width for projections)."""
    required = {"model.embed_tokens.weight": [VOCAB, WIDTH], "lm_head.weight": [VOCAB, WIDTH],
                "model.norm_f.weight": [WIDTH], "model.loop_seam.entry_norm.weight": [WIDTH],
                "model.state_update.base_alpha_raw": [WIDTH]}

    def linear(base, n, k, bias=True):
        required[base + ".weight"] = [n, k]
        if bias:
            required[base + ".bias"] = [n]

    linear("model.loop_conditioner.mlp.0", COND, COND * 2)
    linear("model.loop_conditioner.mlp.2", COND, COND)
    for head in ("entry_beta", "entry_gamma", "exit_gate", "input_mix"):
        linear("model.loop_seam." + head, WIDTH, COND)
    linear("model.state_update.proj", WIDTH, WIDTH)
    for i, kind in enumerate(LAYERS):
        p = f"model.layers.{i}."
        required[p + "norm.weight"] = [WIDTH]
        if i >= 14:
            c = p + "loop_conditioning."
            for head in ("beta_head", "gamma_head", "gate_head"):
                linear(c + head, WIDTH, COND)
            linear(c + "adapter_gate", COND, COND)
            linear(c + "down_proj", COND, WIDTH, False)
            linear(c + "up_proj", WIDTH, COND, False)
        p += "mixer."
        if kind == "M":
            linear(p + "up_proj", FF, WIDTH, False)
            linear(p + "down_proj", WIDTH, FF, False)
        elif kind == "A":
            for proj, n in (("q", WIDTH), ("k", 1024), ("v", 1024), ("o", WIDTH)):
                linear(p + proj + "_proj", n, WIDTH, False)
        else:
            for proj, n in (("q", 512), ("k", 1536), ("v", 9216), ("z", WIDTH),
                            ("a", 96), ("b", 288), ("out", WIDTH)):
                linear(p + proj + "_proj", n, WIDTH, False)
            required[p + "conv1d.weight"] = [11264, 1, 4]
            required[p + "norm.weight"] = [WIDTH]
            required[p + "A_log"] = required[p + "dt_bias"] = [96]
    return required


class Plan(MatrixPlan):
    def __init__(self, ck):
        self.ck, self.items = ck, []
        if ck.config.get("recurrent_kv_cache_mode", "per_loop") != "per_loop":
            raise S.ConvertError("Dory2 requires independent caches for each loop")
        for key, value in EXPECTED.items():
            if ck.config.get(key) != value:
                raise S.ConvertError(f"config.json: Dory2 expects {key} = {value}")
        spec = shapes()
        self.mixed = "per_tensor_quantization" in ck.config
        formats = {k: "BF16" for k in spec}
        if self.mixed:
            q = ck.config["per_tensor_quantization"]
            path = ck.dir / "quantization_allocation.json"
            if not isinstance(q, dict) or q.get("allocation") != path.name or not path.is_file():
                raise S.ConvertError("Dory2 needs the release's quantization_allocation.json")
            try:
                allocation = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                raise S.ConvertError(f"cannot read quantization_allocation.json: {e}") from e
            formats = allocation.get("formats") if isinstance(allocation, dict) else None
            if not isinstance(formats, dict) or set(formats) != set(spec):
                raise S.ConvertError("quantization_allocation.json: tensor names differ from the Dory2 model")
        for name, shape in spec.items():
            self.tensor(name, shape, formats[name])
        extra = set(ck.t) - {s for item in self.items for s in item[5]}
        if extra:
            raise S.ConvertError(f"unconsumed checkpoint tensor: {min(extra)}")

    def tensor(self, name, shape, fmt):
        ck = self.ck
        if len(shape) != 2:
            if fmt != "BF16":
                raise S.ConvertError(f"{name}: expected BF16")
            ck.need(name, "BF16", shape)

            def widened():
                return S._bf16_to_f32(np.frombuffer(ck.raw(name), dtype="<u2")).tobytes()
            self.add(name, "F32", [math.prod(shape)], widened, "bf16_to_f32", [name])
            return
        rows, k = shape
        base = name.removesuffix(".weight")
        if fmt == "BF16":
            ck.need(name, "BF16", shape)

            def chunks():
                stride = max(1, CODE_CHUNK // (2 * k))
                for r in range(0, rows, stride):
                    yield ck.raw_rows(name, r, min(stride, rows - r), 2 * k).tobytes()
            self.add(name, "BF16", [k, rows], lambda: Stream(2 * k * rows, chunks()), "as_stored", [name])
        elif name == "model.embed_tokens.weight":
            raise S.ConvertError("Dory2 expects a BF16 embedding")
        elif fmt == "NVFP4":
            self.fp4(base, [base], k, [rows])
        elif fmt == "MXFP8":
            mxfp8(self, ck, base, [base], k, [rows], scale=".weight_scale", planes=True)
        else:
            raise S.ConvertError(f"{name}: unknown format {fmt}")


def model_kv(plan, name):
    kv = {
        "general.architecture": ARCH, "general.type": "model", "general.name": name,
        "general.file_type": TYPE_ID["NVFP4_PLANES" if plan.mixed else "BF16"],
        "general.license": "openmdw-1.1", "general.sampling.temp": C.f32(1.0),
        "general.sampling.top_p": C.f32(0.95), "general.sampling.top_k": 0,
        "dory2.block_count": len(LAYERS), "dory2.context_length": EXPECTED["max_position_embeddings"],
        "dory2.embedding_length": WIDTH, "dory2.feed_forward_length": FF, "dory2.vocab_size": VOCAB,
        "dory2.attention.head_count": 24, "dory2.attention.head_count_kv": 8,
        "dory2.attention.key_length": 128, "dory2.attention.value_length": 128,
        "dory2.attention.layer_norm_rms_epsilon": C.f32(EXPECTED["rms_norm_eps"]),
        "dory2.layer_types": LAYERS, "dory2.recurrent_kv_cache_mode": "per_loop",
    }
    kv.update(C.tokenizer_kv(plan.ck, ARCH, tokenizer.DORY2_SPLIT))
    if kv["tokenizer.ggml.tokens"][10:14] != ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]:
        raise S.ConvertError("expected Dory2 chat and reasoning tokens")
    return kv


def metadata(ck, kv, tensors, fingerprint):
    return {
        "format": "basalt", "version": 2, "name": kv["general.name"], "arch": ARCH,
        "converter": {"tool": "tools/convert/convert.py"},
        "sources": [{"path": p.name, "size": p.stat().st_size,
                     "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.shards],
        "gguf_kv": kv, "tensors": tensors, "license": {"name": "OpenMDW-1.1"},
        "checkpoint": {"config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest()},
    }


def build(a, Job, fingerprint, die):
    if Path(a.out).exists() and not a.force:
        die(f"{a.out} exists (use --force to overwrite)")
    try:
        plan = Plan(Checkpoint(a.checkpoint))
        name = a.name or ("NVIDIA Nemotron Labs Dory2.0 4B " + ("NVFP4" if plan.mixed else "BF16"))
        kv = model_kv(plan, name)
        write_pack(a, Job, die, kv, plan, lambda tensors: metadata(plan.ck, kv, tensors, fingerprint))
    except S.ConvertError as e:
        die(str(e))


def verify(a, fingerprint):
    """Repeat the conversion against the pack in bounded memory, including every scale and the tokenizer."""
    bad = verify_all(a.verify)
    if bad:
        raise S.ConvertError("checksum mismatch: " + ", ".join(bad))
    m = ModelFile(a.verify)
    plan = Plan(Checkpoint(a.checkpoint))
    meta = json.loads(m.read("meta"))
    kv = model_kv(plan, meta["name"])
    with tempfile.TemporaryDirectory() as tmp:
        tokenizer.extract_metadata(kv, Path(tmp))
        for p in (Path(tmp) / "tokenizer").iterdir():
            if m.read(f"tokenizer/{p.name}") != p.read_bytes():
                raise S.ConvertError(f"tokenizer mismatch: {p.name}")
    path, start, length = m.at("gguf")
    pos, tensors = 0, {}
    with open(path, "rb") as f:
        for item in plan.items:
            name, fmt, shape, _, how, _ = item
            pos += (-pos) % TENSOR_ALIGN
            n = plan.type_bytes(fmt, shape)
            tensors[name] = {"type": fmt, "type_id": TYPE_ID[fmt], "shape": shape, "bytes": n, "offset": pos, "how": how}
            f.seek(start + pos)
            b = plan.tensor_bytes(item)
            for data in b.chunks if isinstance(b, Stream) else (b,):
                if f.read(len(data)) != data:
                    raise S.ConvertError(f"tensor bytes differ: {name}")
            pos += n
    if pos != length or meta != metadata(plan.ck, kv, tensors, fingerprint):
        raise S.ConvertError("pack metadata differs from the checkpoint")
    print(f"OK: {len(plan.ck.t)} source tensors, {len(tensors)} packed tensors, metadata and tokenizer")
    return True

"""Lossless checkpoint layouts shared by converters for mixed-precision dense models."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import time

import numpy as np

import checkpoint_file as C
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

TYPE_ID = {"F32": 0, "BF16": 30, "NVFP4_PLANES": 45, "MXFP8": 46, "MXFP8_PLANES": 47}
CODE_CHUNK = 64 << 20          # bytes of code rows read at once
ROW_CHUNK = 1024


def pad128(n: int) -> int:
    return (n + 127) // 128 * 128


def planes_bytes(rows: int, K: int) -> int:
    """Bytes of an NVFP4_PLANES matrix of `rows` (a multiple of 128) x K: the codes, then the scales."""
    return rows * K // 2 + rows * K // 16


def scale_tiles(sc: np.ndarray) -> np.ndarray:
    """UE4M3 scales [rows, K/16] (rows in 128s) -> the NVFP4_PLANES scale tiles: per 128 rows and 4 groups a 512-byte tile
    (tiles row-block major), byte (r % 32) * 16 + ((r % 128) // 32) * 4 + g % 4 (include/basalt/kernels/nvfp4_planes.hpp)."""
    rows, groups = sc.shape
    return np.ascontiguousarray(sc.reshape(rows // 128, 4, 32, groups // 4, 4).transpose(0, 3, 2, 1, 4)).reshape(-1)


class Checkpoint(C.Checkpoint):
    """The release's shards; `need` checks a tensor's dtype and shape."""

    def need(self, name: str, dtype: str, shape: list[int] | None = None):
        if name not in self.t:
            raise S.ConvertError(f"{self.dir.name}: no tensor {name}")
        _, _, dt, sh, _ = self.t[name]
        if dt != dtype or (shape is not None and sh != shape):
            raise S.ConvertError(f"{name} is {dt} {sh}, expected {dtype} {shape}")

    def raw_rows(self, name: str, row0: int, rows: int, row_bytes: int) -> np.ndarray:
        p, off, _, _, _ = self.t[name]
        return np.fromfile(p, dtype=np.uint8, count=rows * row_bytes, offset=off + row0 * row_bytes).reshape(rows, row_bytes)

    def raw(self, name: str) -> bytes:
        p, off, _, _, n = self.t[name]
        with open(p, "rb") as f:
            f.seek(off)
            return f.read(n)

    def f32(self, name: str) -> float:
        p, off, dt, sh, n = self.t[name]
        if dt != "F32" or n != 4:
            raise S.ConvertError(f"{name} is {dt} {sh}, expected one F32")
        return float(np.fromfile(p, dtype="<f4", count=1, offset=off)[0])


def mxfp8_blocks(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """E4M3 codes [rows][K] and UE8M0 scales [rows][K/32] -> type 46 rows: per 128 values the 4 scales, then the codes."""
    rows, K = codes.shape
    return np.concatenate([scales.reshape(rows, K // 128, 4), codes.reshape(rows, K // 128, 128)], axis=2).reshape(-1)


def blocks_split(b: np.ndarray, rows: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    """mxfp8_blocks undone: type 46 bytes -> codes [rows][K], scales [rows][K/32]."""
    t = b.reshape(rows, K // 128, 132)
    return np.ascontiguousarray(t[:, :, 4:]).reshape(rows, K), np.ascontiguousarray(t[:, :, :4]).reshape(rows, K // 32)


def mxfp8(plan, ck, name, bases, K, rows, scale=".weight_scale_inv", *, planes=False):
    """MXFP8 matrices `bases` (`<base>.weight` F8_E4M3 [r][K], scale U8 [r][K/32]) stacked by rows into
    one type 46 matrix, or the codes then the scales as two contiguous planes (type 47)."""
    for b, r in zip(bases, rows):
        ck.need(b + ".weight", "F8_E4M3", [r, K])
        ck.need(b + scale, "U8", [r, K // 32])

    def chunks():
        for b, r in zip(bases, rows):
            for r0 in range(0, r, ROW_CHUNK):
                n = min(ROW_CHUNK, r - r0)
                c = ck.raw_rows(b + ".weight", r0, n, K)
                s = ck.raw_rows(b + scale, r0, n, K // 32)
                if ((c & 0x7F) == 0x7F).any() or (s == 0xFF).any():
                    raise S.ConvertError(f"{b}: a NaN E4M3 code or UE8M0 scale")
                yield c.tobytes() if planes else mxfp8_blocks(c, s).tobytes()
        if planes:
            for b, r in zip(bases, rows):
                for r0 in range(0, r, ROW_CHUNK):
                    yield ck.raw_rows(b + scale, r0, min(ROW_CHUNK, r - r0), K // 32).tobytes()
    fmt = "MXFP8_PLANES" if planes else "MXFP8"
    plan.add(name + ".weight", fmt, [K, sum(rows)], chunks, "mxfp8_planes" if planes else "mxfp8_blocks",
             [b + s for b in bases for s in (".weight", scale)])


class MatrixPlan:
    """Tensors in pack order, with source names and a function yielding each tensor's bytes."""

    def add(self, name, type_name, ne, fn, how, srcs):
        self.items.append((name, type_name, ne, fn, how, srcs))

    def fp4(self, name, bases, K, rows=None, ck=None):
        """NVFP4 matrices `bases` (each `<base>.weight` U8 [r][K/2], `.weight_scale` F8_E4M3 [r][K/16], `.weight_scale_2`
        F32) of `ck` (the model's release by default) stacked by rows into one NVFP4_PLANES matrix, padded to whole
        128-row tiles, and its shared tensor scale."""
        ck = ck or self.ck
        if rows is None:
            rows = [ck.t[bases[0] + ".weight"][3][0]]
        for b, r in zip(bases, rows):
            ck.need(b + ".weight", "U8", [r, K // 2])
            ck.need(b + ".weight_scale", "F8_E4M3", [r, K // 16])
        s2 = [ck.f32(b + ".weight_scale_2") for b in bases]
        if len(set(s2)) != 1:
            raise S.ConvertError(f"{name}: {', '.join(bases)} have different tensor scales {s2}")
        if not np.isfinite(s2[0]) or s2[0] <= 0:
            raise S.ConvertError(f"{name}: tensor scale {s2[0]}")
        n, R = sum(rows), pad128(sum(rows))

        def chunks():
            for b, r in zip(bases, rows):
                step = max(1, CODE_CHUNK // (K // 2))
                for r0 in range(0, r, step):
                    yield ck.raw_rows(b + ".weight", r0, min(step, r - r0), K // 2).tobytes()
            if R > n:
                yield bytes((R - n) * K // 2)
            sc = np.zeros((R, K // 16), np.uint8)
            at = 0
            for b, r in zip(bases, rows):
                u = ck.raw_rows(b + ".weight_scale", 0, r, K // 16)
                if (u & 0x80).any() or (u == 0x7F).any():
                    raise S.ConvertError(f"{b}.weight_scale: a UE4M3 scale with the sign bit set or NaN")
                sc[at:at + r] = u
                at += r
            yield scale_tiles(sc).tobytes()
        self.add(name + ".weight", "NVFP4_PLANES", [K, R], chunks, "nvfp4_as_stored",
                 [b + s for b in bases for s in (".weight", ".weight_scale")])
        self.add(name + ".scale", "F32", [1], lambda b=bases[0]: ck.raw(b + ".weight_scale_2"), "weight_scale_2",
                 [b + ".weight_scale_2" for b in bases])

    @staticmethod
    def type_bytes(type_name, ne):
        if type_name == "NVFP4_PLANES":
            return planes_bytes(ne[1], ne[0])
        if type_name == "MXFP8_PLANES":
            return ne[1] * (ne[0] // 32) * 33
        if type_name == "MXFP8":
            return ne[1] * ne[0] // 128 * 132
        return (2 if type_name == "BF16" else 4) * int(np.prod(ne))

    def tensor_bytes(self, item):
        """A tensor's bytes, whole or as chunks (Stream)."""
        name, type_name, ne, fn, _, _ = item
        n = self.type_bytes(type_name, ne)
        if type_name in ("NVFP4_PLANES", "MXFP8", "MXFP8_PLANES"):
            return Stream(n, fn())
        b = fn()
        if isinstance(b, Stream):
            return b
        if len(b) != n:
            raise S.ConvertError(f"{name}: {len(b)} bytes, expected {n}")
        return b


def write_pack(a, Job, die, kv, plan, metadata):
    """Stage and publish a tokenizer, tensor plan and metadata as a single pack."""
    import tokenizer
    out = pathlib.Path(a.out)
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            t = time.time()
            offs = w.add_parts("gguf", [plan.tensor_bytes(it) for it in plan.items], TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tens = {}
            for (name_, type_name, ne, _, how, _), off in zip(plan.items, offs):
                tens[name_] = {"type": type_name, "type_id": TYPE_ID[type_name], "shape": [int(x) for x in ne],
                               "bytes": plan.type_bytes(type_name, ne), "offset": off, "how": how}
            meta = metadata(tens)
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")

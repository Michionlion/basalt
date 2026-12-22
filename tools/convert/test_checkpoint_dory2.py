"""Dory2 checkpoint validation and byte layout on a small mixed release."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_dory2 as D  # noqa: E402


class Dory2(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = dict(D.EXPECTED, per_tensor_quantization={"allocation": "quantization_allocation.json"})
        self.shape = {"a.weight": [96, 256], "b.weight": [288, 256], "c.weight": [7, 256], "d.weight": [2, 1, 4]}
        self.formats = dict(zip(self.shape, ("NVFP4", "MXFP8", "BF16", "BF16")))
        rng = np.random.default_rng(23)
        self.tensors = {
            "a.weight": ("U8", rng.integers(256, size=(96, 128), dtype="u1")),
            "a.weight_scale": ("F8_E4M3", rng.integers(127, size=(96, 16), dtype="u1")),
            "a.weight_scale_2": ("F32", np.array([0.0125], dtype="<f4")),
            "b.weight": ("F8_E4M3", rng.integers(127, size=(288, 256), dtype="u1")),
            "b.weight_scale": ("U8", rng.integers(255, size=(288, 8), dtype="u1")),
            "c.weight": ("BF16", rng.integers(65536, size=(7, 256), dtype="<u2")),
            "d.weight": ("BF16", np.arange(0x3F7C, 0x3F84, dtype="<u2").reshape(2, 1, 4)),
        }

    def plan(self):
        (self.root / "config.json").write_text(json.dumps(self.config))
        (self.root / "quantization_allocation.json").write_text(json.dumps({"formats": self.formats}))
        header, body = {}, bytearray()
        for name, (dt, a) in self.tensors.items():
            header[name] = {"dtype": dt, "shape": a.shape, "data_offsets": [len(body), len(body) + a.nbytes]}
            body.extend(a.tobytes())
        h = json.dumps(header).encode()
        (self.root / "model-00001-of-00001.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + body)
        with patch.object(D, "shapes", return_value=self.shape):
            return D.Plan(D.Checkpoint(self.root))

    def packed(self):
        plan = self.plan()
        packed = {}
        for item in plan.items:
            name, fmt, shape = item[:3]
            raw = plan.tensor_bytes(item)
            data = b"".join(raw.chunks) if isinstance(raw, D.Stream) else raw
            self.assertEqual(len(data), plan.type_bytes(fmt, shape))
            packed[name] = data
        return packed

    def test_shapes(self):
        s = D.shapes()
        self.assertEqual(len(s), 774)
        self.assertEqual(s["lm_head.weight"], [131072, 3072])
        self.assertEqual(s["model.layers.0.mixer.v_proj.weight"], [9216, 3072])
        self.assertEqual(s["model.layers.0.mixer.conv1d.weight"], [11264, 1, 4])
        self.assertNotIn("model.layers.13.loop_conditioning.up_proj.weight", s)
        self.assertEqual(s["model.layers.14.loop_conditioning.up_proj.weight"], [3072, 256])

    def test_bytes(self):
        packed = self.packed()
        c = np.frombuffer(packed["a.weight"], dtype="u1")
        codes = c[:128 * 128].reshape(128, 128)
        np.testing.assert_array_equal(codes[:96], self.tensors["a.weight"][1])
        self.assertFalse(codes[96:].any())
        scales = c[128 * 128:]
        for r in range(128):
            for g in range(16):
                index = (g // 4) * 512 + (r % 32) * 16 + (r // 32) * 4 + g % 4
                self.assertEqual(scales[index], self.tensors["a.weight_scale"][1][r, g] if r < 96 else 0)
        self.assertEqual(packed["a.scale"], self.tensors["a.weight_scale_2"][1].tobytes())
        self.assertEqual(packed["b.weight"], self.tensors["b.weight"][1].tobytes() +
                         self.tensors["b.weight_scale"][1].tobytes())
        self.assertEqual(packed["c.weight"], self.tensors["c.weight"][1].tobytes())
        self.assertEqual(packed["d.weight"], (self.tensors["d.weight"][1].astype("<u4") << 16).tobytes())

    def test_bf16(self):
        del self.config["per_tensor_quantization"]
        self.shape = {k: self.shape[k] for k in ("c.weight", "d.weight")}
        self.tensors = {k: self.tensors[k] for k in self.shape}
        self.assertFalse(self.plan().mixed)
        self.assertEqual(self.packed()["c.weight"], self.tensors["c.weight"][1].tobytes())

    def test_plane_geometry(self):
        self.assertEqual(D.MatrixPlan.type_bytes("MXFP8_PLANES", [32, 3]), 99)
        self.assertEqual(D.MatrixPlan.type_bytes("MXFP8_PLANES", [3072, 96]), 304128)

    def test_invalid_allocation(self):
        self.formats = None
        with self.assertRaisesRegex(D.S.ConvertError, "quantization_allocation.json"):
            self.plan()
        self.config["per_tensor_quantization"] = None
        with self.assertRaisesRegex(D.S.ConvertError, "quantization_allocation.json"):
            self.plan()

    def test_incompatible_model(self):
        self.config["recurrent_kv_cache_mode"] = "shared"
        with self.assertRaisesRegex(D.S.ConvertError, "independent caches"):
            self.plan()
        self.config.update(recurrent_kv_cache_mode="per_loop", linear_num_householder=1)
        with self.assertRaisesRegex(D.S.ConvertError, "linear_num_householder"):
            self.plan()

    def test_incomplete_allocation(self):
        del self.formats["a.weight"]
        with self.assertRaisesRegex(D.S.ConvertError, "tensor names"):
            self.plan()

    def test_invalid_scale(self):
        self.tensors["a.weight_scale"][1][0, 0] = 128
        with self.assertRaisesRegex(D.S.ConvertError, "UE4M3"):
            self.packed()
        self.tensors["a.weight_scale"][1][0, 0] = 0
        self.tensors["b.weight_scale"][1][1, 0] = 255
        with self.assertRaisesRegex(D.S.ConvertError, "UE8M0"):
            self.packed()

    def test_missing_and_extra(self):
        self.tensors["extra"] = self.tensors["c.weight"]
        with self.assertRaisesRegex(D.S.ConvertError, "unconsumed"):
            self.plan()
        del self.tensors["extra"], self.tensors["b.weight_scale"]
        with self.assertRaisesRegex(D.S.ConvertError, "no tensor"):
            self.plan()


if __name__ == "__main__":
    unittest.main()

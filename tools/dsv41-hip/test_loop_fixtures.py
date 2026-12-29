#!/usr/bin/env python3
"""Loop fixture generators: pinned SHA-256 regression cases and the numpy temporary-elision preflight.

    python3 -B tools/dsv41-hip/test_loop_fixtures.py
"""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None

HERE = Path(__file__).resolve().parent
if np is not None:
    sys.path.insert(0, str(HERE))
    import gen_pr3_loop_fixtures as pr3  # noqa: E402
    import gen_pr7_loopcd_fixtures as pr7  # noqa: E402
else:
    pr3 = None
    pr7 = None

# Pinned from the verified-correct fixtures (numpy 2.3.5); all 14 non-chunk cases must match byte-for-byte.
# The 7 2048-row *_chunk cases are verified by tf-dsv41-hip-loop-test on GPU rather than regenerated per host run.
PINNED = {
    "col_prefill": "2f724601d00ef6106e8101b1e1079fc30f3b09c7b5ebdf94e716bdc81663e6d3",
    "col_t1": "51e8105cdae7e6a250e1fc41005ae052ebcf14fb024c76a80efb1f70af949fb0",
    "entry_prefill": "d46f8960886e86522ce0c674085dd0fe297a9815422ff2877fe8e234d0a9ab0a",
    "entry_t1": "768aa63e4a52ddb6826f0d185f08e4b984bda671ad0a645eaee87f053c504c47",
    "loopcd_prefill": "7879334841c5a0edc14015728a3e1057ea91408c268c73bc17f3ec0420f1febe",
    "loopcd_t1": "968cc854d21132fe5798c757b3a67a31e393c747572ef96497dbfe2041318b19",
    "rep_prefill": "71229483c52e5f68e40db686307fc663f1f0e22280d7d697df2a87f3fccbbcaa",
    "rep_t1": "3da9b51c871b3bab5783297dbf359ca61f59811ac54e0d1dd8900cdf628dbae5",
    "w2_prefill": "6027f7cf73f4b8054805d11c8b10ddf6695329d1d60bed62776960e26254796b",
    "w2_t1": "2eb7ea232de6b70840fcf244a1ed20d90a9c938a05df2efb091254fbed57bd5d",
    "woa_prefill": "751445b4e88349aaf2b75a120f41e6a903a4b824684b01284297d8e703eadd1f",
    "woa_t1": "25817a28334f9d6bd1b2c2cd51594f4d14a065ea3d009fc62766b3e899ce646d",
    "wob_prefill": "284750ad875324756f7f5f954f7d6d7db41e274778bfb16a64c761194330bd5c",
    "wob_t1": "6b3ddf01028e48ab64ba9ff2e5653101290c605ed7776a443cb0ef6279628d4f",
}

PR3_CASES = (
    (
        ("entry_t1", 1, pr3.gen_entry, ()),
        ("entry_prefill", 5, pr3.gen_entry, ()),
        ("rep_t1", 1, pr3.gen_lora, (pr3.REP_K, pr3.REP_N)),
        ("rep_prefill", 5, pr3.gen_lora, (pr3.REP_K, pr3.REP_N)),
        ("col_t1", 1, pr3.gen_lora, (pr3.COL_K, pr3.COL_N)),
        ("col_prefill", 5, pr3.gen_lora, (pr3.COL_K, pr3.COL_N)),
        ("woa_t1", 1, pr3.gen_woa, ()),
        ("woa_prefill", 5, pr3.gen_woa, ()),
        ("wob_t1", 1, pr3.gen_row_local, (pr3.WO_B_K,)),
        ("wob_prefill", 5, pr3.gen_row_local, (pr3.WO_B_K,)),
        ("w2_t1", 1, pr3.gen_row_local, (pr3.W2_K,)),
        ("w2_prefill", 5, pr3.gen_row_local, (pr3.W2_K,)),
    )
    if pr3 is not None
    else ()
)
PR7_CASES = (("loopcd_t1", 1), ("loopcd_prefill", 5))


def file_sha(module, prefix, name, rows, fn, args):
    """Generate one case into a temp dir and return its safetensors file SHA-256."""
    assert np is not None
    rng = np.random.default_rng([module.SEED, rows, module.seed_for(name)])
    tensors = fn(rng, rows, *args)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{prefix}_{name}_case.safetensors"
        module.write_safetensors(path, tensors)
        return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipIf(np is None, "numpy not installed")
class NumpyPreflight(unittest.TestCase):
    def test_a_supported_numpy_build_has_no_temporary_elision_hazard(self):
        assert pr3 is not None and pr7 is not None
        self.assertIsNone(pr3.numpy_hazard())
        self.assertIsNone(pr7.numpy_hazard())


@unittest.skipIf(np is None, "numpy not installed")
class PinnedFixtures(unittest.TestCase):
    def test_pr3_cases_reproduce_their_pinned_file_hashes(self):
        for name, rows, fn, args in PR3_CASES:
            with self.subTest(case=name):
                self.assertEqual(file_sha(pr3, "pr3", name, rows, fn, args), PINNED[name])

    def test_pr7_cases_reproduce_their_pinned_file_hashes(self):
        assert pr7 is not None
        for name, rows in PR7_CASES:
            with self.subTest(case=name):
                self.assertEqual(file_sha(pr7, "pr7", name, rows, pr7.gen_case, ()), PINNED[name])


if __name__ == "__main__":
    if np is None and os.environ.get("REQUIRE_LOOP_FIXTURES_PY") == "1":
        sys.exit("REQUIRE_LOOP_FIXTURES_PY=1: numpy is required to run pinned loop fixture tests")
    unittest.main()

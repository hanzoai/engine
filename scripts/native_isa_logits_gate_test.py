import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import native_isa_logits_gate as m

class LogitTests(unittest.TestCase):
    def test_match(self):
        r = m.compare([1, 2, 3], [1, 2, 3])
        self.assertAlmostEqual(r["cosine"], 1)
        self.assertTrue(r["argmax_equal"])

    def test_bad_vectors(self):
        for a, b in [([], []), ([1], [1, 2]), ([float("nan")], [1]), ([0], [1])]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                m.compare(a, b)

    def test_raw_prefix_drift_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            ref = {f"{kind}{n}": dict(input_ids=list(range(n)), model_sha256="a"*64,
                   logits=[10, 2, 1]) for kind in ("raw", "formatted") for n in (128, 512)}
            a, b = Path(d)/"ref.json", Path(d)/"got.json"
            a.write_text(json.dumps(ref))
            def run():
                return subprocess.run([sys.executable, m.__file__, str(a), str(b)],
                                      capture_output=True, text=True)
            b.write_text(json.dumps(ref))
            self.assertEqual(run().returncode, 0)
            ref["raw512"]["logits"] = [10, -8, -7]
            b.write_text(json.dumps(ref))
            self.assertEqual(run().returncode, 1)

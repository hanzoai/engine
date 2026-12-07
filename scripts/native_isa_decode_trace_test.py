import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import native_isa_decode_trace as m

class DecodeTraceTests(unittest.TestCase):
    def run_trace(self, events):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"trace.jsonl"
            p.write_text("\n".join(json.dumps(dict(request="r", token=i, phase="decode", event=e))
                                  for i, e in events))
            return subprocess.run([sys.executable, m.__file__, str(p)], capture_output=True, text=True)

    def test_steady_and_rebuild(self):
        r = self.run_trace([(0,"submit"),(0,"token_done"),(1,"graph_rebuild"),
                            (1,"submit"),(1,"submit"),(1,"token_done")])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["graph_rebuild_tokens"], 1)

    def test_excess_submits(self):
        self.assertEqual(self.run_trace([(0,"submit"),(0,"submit"),(0,"token_done")]).returncode, 1)

    def test_incomplete(self):
        self.assertNotEqual(self.run_trace([(0,"submit")]).returncode, 0)

import unittest
from unittest.mock import patch
from engine_research_executor import _run_engine_unit_ab, _run_qmm_stage
from pathlib import Path
import tempfile

class EvidenceIntegrityTests(unittest.TestCase):
    def test_identical_path_rejected(self):
        with patch("engine_research_executor.subprocess.run") as run:
            result = _run_engine_unit_ab("cargo", {"trial_id":"t","objective_id":"replay_gdn"}, "gdn")
            self.assertEqual(result["status"], "failed")
            run.assert_not_called()

    def test_stale_qmm_ledger_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"qmm_stage_ledger").mkdir()
            with patch("engine_research_executor.subprocess.run") as run:
                result = _run_qmm_stage("cargo", {"trial_id":"t","objective_id":"gguf_qmm"}, root)
                self.assertEqual(result["status"], "failed")
                run.assert_not_called()

if __name__ == "__main__":
    unittest.main()

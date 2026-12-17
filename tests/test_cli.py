import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRED_ARGS = ["--label-col", "predicted_label", "--confidence-col", "confidence",
             "--true-col", "true_label"]


def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "drift_sentinel", *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=120)


class TestCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        result = run_cli("synth", "--out-dir", str(self.dir), "--rows", "800")
        self.assertEqual(result.returncode, 0, result.stderr)

    def tearDown(self):
        self.tmp.cleanup()

    def test_synth_writes_both_csvs(self):
        self.assertTrue((self.dir / "reference.csv").exists())
        self.assertTrue((self.dir / "current.csv").exists())

    def test_profile_then_gate_against_saved_profile_fails_on_drift(self):
        profile = self.dir / "profile.json"
        result = run_cli("profile", str(self.dir / "reference.csv"),
                         "-o", str(profile), *PRED_ARGS)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(profile.read_text())
        self.assertEqual(data["format"], "drift-sentinel/profile")
        self.assertEqual(data["n_rows"], 800)

        gate = run_cli("gate", str(profile), str(self.dir / "current.csv"),
                       "-o", str(self.dir / "report.html"), *PRED_ARGS)
        self.assertEqual(gate.returncode, 1, gate.stdout + gate.stderr)
        self.assertIn("gate: FAIL", gate.stdout)
        self.assertIn("income", gate.stdout)
        self.assertIn("DriftSentinel report",
                      (self.dir / "report.html").read_text())

    def test_gate_passes_on_identical_data(self):
        gate = run_cli("gate", str(self.dir / "reference.csv"),
                       str(self.dir / "reference.csv"), *PRED_ARGS)
        self.assertEqual(gate.returncode, 0, gate.stdout + gate.stderr)
        self.assertIn("gate: PASS", gate.stdout)
        self.assertIn("health 100/100", gate.stdout)

    def test_compare_json_format(self):
        result = run_cli("compare", str(self.dir / "reference.csv"),
                         str(self.dir / "current.csv"),
                         "--format", "json", *PRED_ARGS)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertFalse(data["gate_passed"])
        self.assertEqual(data["reference_rows"], 800)

    def test_compare_markdown_default(self):
        result = run_cli("compare", str(self.dir / "reference.csv"),
                         str(self.dir / "reference.csv"), *PRED_ARGS)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("# DriftSentinel report", result.stdout)
        self.assertIn("Gate: **PASS**", result.stdout)

    def test_missing_input_is_clean_error_exit_2(self):
        result = run_cli("gate", str(self.dir / "nope.csv"),
                         str(self.dir / "current.csv"))
        self.assertEqual(result.returncode, 2)
        self.assertIn("error:", result.stderr)

    def test_no_drift_synth_gate_passes(self):
        healthy = self.dir / "healthy"
        result = run_cli("synth", "--out-dir", str(healthy),
                         "--rows", "1500", "--seed", "5", "--no-drift")
        self.assertEqual(result.returncode, 0, result.stderr)
        gate = run_cli("gate", str(healthy / "reference.csv"),
                       str(healthy / "current.csv"), *PRED_ARGS)
        self.assertEqual(gate.returncode, 0, gate.stdout + gate.stderr)


if __name__ == "__main__":
    unittest.main()

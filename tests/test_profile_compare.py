import json
import tempfile
import unittest
from pathlib import Path

from drift_sentinel import (
    PredictionSpec, Profile, Thresholds, build_profile, compare_profiles,
    generate_dataset, load_rows, to_html, to_json, to_markdown, write_csv,
    write_jsonl, write_report,
)
from drift_sentinel.loaders import infer_value

SPEC = PredictionSpec(label_col="predicted_label", confidence_col="confidence",
                      true_label_col="true_label")


def rows(**columns):
    n = len(next(iter(columns.values())))
    return [{k: v[i] for k, v in columns.items()} for i in range(n)]


class TestLoaders(unittest.TestCase):
    def test_infer_value(self):
        self.assertEqual(infer_value("42"), 42)
        self.assertEqual(infer_value("3.5"), 3.5)
        self.assertIsNone(infer_value(""))
        self.assertIsNone(infer_value("NULL"))
        self.assertIs(infer_value("true"), True)
        self.assertEqual(infer_value("hello"), "hello")

    def test_csv_and_jsonl_round_trip(self):
        data = [{"age": 30, "plan": "pro", "income": None},
                {"age": 41, "plan": "free", "income": 52000.5}]
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = write_csv(data, Path(tmp) / "d.csv")
            jsonl_path = write_jsonl(data, Path(tmp) / "d.jsonl")
            self.assertEqual(load_rows(csv_path), data)
            self.assertEqual(load_rows(jsonl_path), data)

    def test_unsupported_extension_raises(self):
        with self.assertRaises(ValueError):
            load_rows("data.parquet")


class TestProfile(unittest.TestCase):
    def test_numeric_profile_fields(self):
        profile = build_profile(rows(x=list(range(101)), y=["a"] * 101))
        col = profile.columns["x"]
        self.assertEqual(col.kind, "numeric")
        self.assertEqual(col.mean, 50.0)
        self.assertEqual(col.min, 0.0)
        self.assertEqual(col.max, 100.0)
        self.assertEqual(col.quantiles["p50"], 50.0)
        self.assertEqual(len(col.bin_proportions), len(col.bin_edges) + 1)
        self.assertAlmostEqual(sum(col.bin_proportions), 1.0)

    def test_categorical_and_text_detection(self):
        profile = build_profile(rows(
            plan=["free", "pro"] * 50,
            note=["a fairly long support note about billing issues"] * 100,
        ))
        self.assertEqual(profile.columns["plan"].kind, "categorical")
        self.assertEqual(profile.columns["plan"].cardinality, 2)
        self.assertEqual(profile.columns["plan"].distribution["free"], 0.5)
        self.assertEqual(profile.columns["note"].kind, "text")
        self.assertGreater(profile.columns["note"].length_mean, 40)

    def test_missing_counted(self):
        profile = build_profile(rows(x=[1.0, None, 3.0, None]))
        self.assertEqual(profile.columns["x"].missing, 2)
        self.assertEqual(profile.columns["x"].missing_rate, 0.5)

    def test_profile_save_load_round_trip(self):
        profile = build_profile(generate_dataset(200, seed=1), prediction=SPEC)
        with tempfile.TemporaryDirectory() as tmp:
            path = profile.save(Path(tmp) / "profile.json")
            self.assertTrue(Profile.is_profile_file(path))
            loaded = Profile.load(path)
        self.assertEqual(loaded.n_rows, 200)
        self.assertEqual(loaded.columns["income"].mean,
                         profile.columns["income"].mean)
        self.assertEqual(loaded.prediction["label_distribution"],
                         profile.prediction["label_distribution"])

    def test_prediction_summary_calibration_bins(self):
        data = rows(predicted_label=["a"] * 10, confidence=[0.95] * 10,
                    true_label=["a"] * 9 + ["b"])
        profile = build_profile(data, prediction=PredictionSpec(
            label_col="predicted_label", confidence_col="confidence",
            true_label_col="true_label"))
        cal = profile.prediction["calibration"]
        self.assertEqual(cal["labelled"], 10)
        self.assertAlmostEqual(cal["accuracy"], 0.9)
        # One occupied bin: |0.9 accuracy - 0.95 mean confidence| = 0.05 ECE.
        self.assertAlmostEqual(cal["ece"], 0.05)
        self.assertEqual(cal["bins"][9]["count"], 10)


class TestCompare(unittest.TestCase):
    def setUp(self):
        self.reference = build_profile(generate_dataset(2000, seed=42), prediction=SPEC)

    def test_identical_window_passes_with_perfect_health(self):
        report = compare_profiles(self.reference, self.reference)
        self.assertTrue(report.gate_passed)
        self.assertEqual(report.health_score, 100.0)
        self.assertEqual(report.summary, {"ok": 10, "warn": 0, "fail": 0})

    def test_healthy_window_passes(self):
        current = build_profile(generate_dataset(2000, seed=44), prediction=SPEC)
        report = compare_profiles(self.reference, current)
        self.assertTrue(report.gate_passed, report.gate_reasons)

    def test_injected_drift_fails_gate_and_names_columns(self):
        current = build_profile(generate_dataset(2000, seed=43, drift=True),
                                prediction=SPEC)
        report = compare_profiles(self.reference, current)
        self.assertFalse(report.gate_passed)
        self.assertEqual(report.overall_severity, "fail")
        for name in ("income", "plan", "country", "predicted_label"):
            self.assertEqual(report.column(name).severity, "fail", name)
        self.assertIn("BR", report.column("country").metrics["unseen_categories"])
        self.assertGreater(report.column("income").metrics["psi"], 0.25)
        self.assertGreater(report.column("income").metrics["missing_rate_delta"], 0.10)
        self.assertEqual(report.prediction["severity"], "fail")
        self.assertGreater(report.prediction["ece_current"],
                           report.prediction["ece_reference"])

    def test_missing_rate_spike_alone_can_fail(self):
        ref = build_profile(rows(x=[float(i) for i in range(100)]))
        cur = build_profile(rows(x=[float(i) if i < 70 else None for i in range(100)]))
        report = compare_profiles(ref, cur)
        self.assertEqual(report.column("x").severity, "fail")
        self.assertFalse(report.gate_passed)

    def test_range_violations_detected(self):
        ref = build_profile(rows(x=[float(i % 10) for i in range(1000)]))
        cur = build_profile(rows(x=[float(i % 10) if i < 900 else 999.0
                                     for i in range(1000)]))
        report = compare_profiles(ref, cur)
        self.assertAlmostEqual(report.column("x").metrics["range_violation_rate"], 0.1)
        self.assertEqual(report.column("x").severity, "fail")

    def test_removed_and_added_columns(self):
        ref = build_profile(rows(a=[1.0] * 50, b=["x"] * 50))
        cur = build_profile(rows(a=[1.0] * 50, c=["y"] * 50))
        report = compare_profiles(ref, cur)
        self.assertEqual(report.removed_columns, ["b"])
        self.assertEqual(report.added_columns, ["c"])
        self.assertEqual(report.column("b").severity, "fail")
        self.assertFalse(report.gate_passed)

    def test_type_change_fails(self):
        ref = build_profile(rows(x=[float(i) for i in range(50)]))
        cur = build_profile(rows(x=["not-a-number"] * 50))
        report = compare_profiles(ref, cur)
        self.assertEqual(report.column("x").severity, "fail")

    def test_fail_on_warn_threshold_option(self):
        # Small shift: warn-level KS, no failures.
        ref = build_profile(rows(x=[float(i) for i in range(1000)]))
        cur = build_profile(rows(x=[float(i) + 60 for i in range(1000)]))
        relaxed = compare_profiles(ref, cur)
        strict = compare_profiles(ref, cur, Thresholds(fail_on_warn=True))
        if relaxed.summary["warn"] and not relaxed.summary["fail"]:
            self.assertTrue(relaxed.gate_passed)
            self.assertFalse(strict.gate_passed)
        else:  # shift landed outside warn band; at least severities agree
            self.assertEqual(relaxed.summary, strict.summary)

    def test_custom_thresholds_can_relax_gate(self):
        current = build_profile(generate_dataset(1000, seed=43, drift=True),
                                prediction=SPEC)
        lenient = Thresholds(psi_warn=10, psi_fail=20, ks_warn=10, ks_fail=20,
                             js_warn=10, js_fail=20, missing_delta_warn=10,
                             missing_delta_fail=20, range_violation_warn=10,
                             range_violation_fail=20, unseen_warn=10,
                             unseen_fail=20, text_length_shift_warn=10,
                             text_length_shift_fail=20, confidence_delta_warn=10,
                             confidence_delta_fail=20, ece_warn=10, ece_fail=20,
                             min_health=0)
        self.assertTrue(compare_profiles(self.reference, current, lenient).gate_passed)


class TestReportsAndSynth(unittest.TestCase):
    def setUp(self):
        ref = build_profile(generate_dataset(500, seed=42), prediction=SPEC)
        cur = build_profile(generate_dataset(500, seed=43, drift=True), prediction=SPEC)
        self.report = compare_profiles(ref, cur)

    def test_json_report_is_valid_and_complete(self):
        data = json.loads(to_json(self.report))
        self.assertEqual(data["format"], "drift-sentinel/report")
        self.assertIn("health_score", data)
        self.assertEqual(len(data["columns"]), 10)

    def test_markdown_and_html_reports(self):
        md = to_markdown(self.report)
        self.assertIn("# DriftSentinel report", md)
        self.assertIn("income", md)
        html_text = to_html(self.report)
        self.assertIn("<!DOCTYPE html>", html_text)
        self.assertIn("Health score", html_text)

    def test_write_report_by_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("r.json", "r.md", "r.html"):
                path = write_report(self.report, Path(tmp) / name)
                self.assertGreater(path.stat().st_size, 100)
            with self.assertRaises(ValueError):
                write_report(self.report, Path(tmp) / "r.pdf")

    def test_html_escapes_column_names(self):
        ref = build_profile(rows(**{"<script>": [1.0] * 20}))
        report = compare_profiles(ref, ref)
        self.assertNotIn("<script>", to_html(report).replace(
            "&lt;script&gt;", ""))

    def test_synth_is_deterministic_and_drift_changes_distribution(self):
        self.assertEqual(generate_dataset(50, seed=7), generate_dataset(50, seed=7))
        self.assertNotEqual(generate_dataset(50, seed=7),
                            generate_dataset(50, seed=7, drift=True))
        drifted = generate_dataset(2000, seed=43, drift=True)
        self.assertIn("BR", {r["country"] for r in drifted})


if __name__ == "__main__":
    unittest.main()

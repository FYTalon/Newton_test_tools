"""Keep excluded physical measurements visible in comparison reports."""

from __future__ import annotations

import copy
import unittest

from newton_test_tools.runner import _markdown, _performance_markdown


def conservation_report() -> dict:
    return {
        "protocol": {"accuracy": {"num_frames": 500, "repetitions": 3}},
        "cases": [
            {
                "case": "basic_shapes_100k",
                "accuracy": {
                    "metric": "conservation",
                    "candidate": {"mean_penetration_over_length": 0.0008, "negative_normal_peak_over_force": 0.0},
                    "reference": {"mean_penetration_over_length": 0.0007, "negative_normal_peak_over_force": 0.0},
                    "trial_means": {
                        "candidate": {"mean_penetration_over_length": 0.0002, "negative_normal_peak_over_force": 0.0},
                        "reference": {"mean_penetration_over_length": 0.0003, "negative_normal_peak_over_force": 0.0},
                    },
                    "ratios": {"mean_penetration_over_length": None, "negative_normal_peak_over_force": None},
                    "newton_denominator_floor": 0.001,
                    "reference_scales": {"L": 2.0, "F_ref": 100.0},
                },
            }
        ],
    }


class TestPerformanceReport(unittest.TestCase):
    def test_pooled_fps_and_mean_timed_peak(self):
        trials = [
            {
                "case": "sample",
                "metrics": {"timed_frames": 100, "elapsed_seconds": seconds, "fps": 100 / seconds},
                "gpu_memory": {"scope": "timed", "peak_bytes": peak * 1024**2},
            }
            for seconds, peak in [(1, 20), (2, 40), (4, 60)]
        ]
        self.assertIn("| 汇总 | 300 | 7.000000 | 42.86 | 40.00 |", _performance_markdown(trials))
        for scope in ("process", "unavailable"):
            with self.subTest(scope=scope):
                trials[1]["gpu_memory"]["scope"] = scope
                text = _performance_markdown(trials)
                self.assertIn("| 2 | 100 | 2.000000 | 50.00 | — |", text)
                self.assertIn("| 汇总 | 300 | 7.000000 | 42.86 | — |", text)


class TestConservationReport(unittest.TestCase):
    def test_excluded_metrics_show_measured_values_and_trial_means(self):
        report = conservation_report()
        before = copy.deepcopy(report)
        text = _markdown(report)
        rows = [line for line in text.splitlines() if line.startswith("| basic_shapes_100k | ")]
        penetration = next(line for line in rows if "mean_penetration_over_length" in line)
        force = next(line for line in rows if "negative_normal_peak_over_force" in line)
        self.assertIn("0.0002（0.0004 m）", penetration)
        self.assertIn("0.0003（0.0006 m）", penetration)
        self.assertNotIn("0.0008", penetration)
        self.assertIn("0（0 N） | 0（0 N） | —", force)
        self.assertIn("排除：Newton ≤ 0.001", penetration)
        self.assertIn("排除：Newton ≤ 0.001", force)
        self.assertNotIn("NA", penetration + force)
        self.assertEqual(report, before)

    def test_included_metric_keeps_the_recorded_ratio(self):
        report = conservation_report()
        result = report["cases"][0]["accuracy"]
        result["ratios"] = {"R_P_max": 1.02}
        result["trial_means"] = {"candidate": {"R_P_max": 2.04}, "reference": {"R_P_max": 2.0}}
        self.assertIn("| R_P_max | 2.04 | 2 | 1.02 | 参与计分 |", _markdown(report))

    def test_single_trial_and_missing_measurement_remain_distinct(self):
        report = conservation_report()
        result = report["cases"][0]["accuracy"]
        result.pop("trial_means")
        text = _markdown(report)
        self.assertIn("0.0008（0.0016 m）", text)
        result["ratios"] = {"R_E_max": None}
        result["candidate"]["R_E_max"] = None
        result["reference"]["R_E_max"] = 1.0
        self.assertIn("| R_E_max | NA | 1 | — | 数据缺失或无有效采样阶段 |", _markdown(report))


if __name__ == "__main__":
    unittest.main()

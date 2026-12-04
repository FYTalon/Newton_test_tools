"""Exercise the official collection, comparison and verification entry points without a GPU."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from newton_test_tools.cli import main
from newton_test_tools.protocol import RESULT_FORMAT, read_json, write_json


def performance_worker(command, request, directory, timeout):
    case, protocol = request["case"], request["protocol"]
    counts = dict.fromkeys(
        ("body_count", "joint_count", "joint_dof_count", "particle_count", "collidable_shape_count"), 0
    )
    runtime = {key: case[key] for key in ("frame_dt_seconds", "world_count", "substeps", "solver", "collision")}
    runtime.update(
        graph=protocol["graph"],
        deterministic=protocol["deterministic"],
        device_uuid="test-device",
        model_counts={**counts, "world_count": case["world_count"]},
    )
    directory.mkdir(parents=True)
    write_json(directory / "request.json", request)
    write_json(
        directory / "report.json",
        {
            "format": RESULT_FORMAT,
            "mode": "performance",
            "case": case["id"],
            "engine": "fixture",
            "runtime": runtime,
            "metrics": {"timed_frames": protocol["num_frames"], "elapsed_seconds": 1.0},
        },
    )
    write_json(
        directory / "gpu-memory.json",
        {
            "device_uuid": "test-device",
            "driver_version": "test",
            "scope": "timed",
            "peak_bytes": 100,
            "sample_count": 1,
            "sample_interval_ms": protocol["memory_sample_interval_ms"],
        },
    )


class TaskLayoutTests(unittest.TestCase):
    def command(self, *args):
        with redirect_stdout(StringIO()):
            self.assertEqual(main([str(arg) for arg in args]), 0, args)

    def collect(self, engine, output, *options):
        self.command(
            "run",
            "--engine",
            engine,
            "--output",
            output,
            "--mode",
            "performance",
            "--performance-frames",
            "5",
            "--performance-repetitions",
            "1",
            *options,
        )

    @patch("newton_test_tools.runner._run_adapter", performance_worker)
    def test_performance_summary_sits_above_trials_and_is_sealed(self):
        with TemporaryDirectory() as tmp:
            for role, count in (("reference", 1), ("candidate", 3)):
                capture = Path(tmp) / role
                self.command(
                    "run",
                    f"--{role}",
                    "fixture",
                    "--suite",
                    "cases/regular6.json",
                    "--case",
                    "basic_shapes",
                    "--output",
                    capture,
                    "--mode",
                    "performance",
                    "--performance-repetitions",
                    str(count),
                )
                side = capture / "cases" / "basic_shapes" / "performance" / role
                report = side / "report.md"
                self.assertIn(f"| 汇总 | {500 * count} | {count:.6f} | 500.00 |", report.read_text())
                raw = side if count == 1 else side / "run-3"
                self.assertTrue((raw / "gpu-memory.json").is_file())
                self.assertIn(report.relative_to(capture).as_posix(), read_json(capture / "hashes.json"))
                self.command("verify", capture)

    @patch("newton_test_tools.runner._run_adapter", performance_worker)
    def test_default_layout_and_verified_comparison(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference, candidate = root / "newton", root / "candidate"
            self.collect("newton", reference)
            self.collect("novaphy", candidate, "--reference-data", reference)
            self.assertEqual({p.name for p in candidate.iterdir()}, {"task1", "task2", "task3"})
            expected = (
                {
                    "basic_shapes",
                    "basic_conveyor",
                    "nut_bolt_hydro",
                    "basic_pendulum",
                    "robot_g1",
                    "robot_anymal_c_walk",
                },
                {"basic_shapes_100k", "anymal_c_walk_100k"},
                {
                    "implicit_mpm_dam_break",
                    "implicit_mpm_water_dam_single_box",
                    "fluid_grid_mpm_single_box",
                    "fluid_grid_taylor_green",
                },
            )
            for task, cases in enumerate(expected, start=1):
                directory = candidate / f"task{task}"
                self.assertEqual({p.name for p in directory.iterdir() if p.is_dir()}, cases)
                self.assertEqual({row["case"] for row in read_json(directory / "report.json")["cases"]}, cases)
            self.command("verify", candidate)
            self.command(
                "compare-runs", "--reference", reference, "--candidate", candidate, "--output", root / "report"
            )
            self.command("verify", root / "report")
            self.command("score-reports", "--team", "fixture", root / "report", "--output", root / "scores.json")

    @patch("newton_test_tools.runner._run_adapter", performance_worker)
    def test_spectral_reference_does_not_create_an_empty_newton_task(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.collect("newton", root, "--case", "basic_shapes_100k", "--case", "fluid_grid_taylor_green")
            self.assertEqual([p.name for p in root.iterdir()], ["task2"])
            self.command("verify", root)

    @patch("newton_test_tools.runner._run_adapter", performance_worker)
    def test_legacy_extended_and_task_captures_compare_in_both_directions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            options = ("--case", "basic_shapes_100k", "--case", "implicit_mpm_dam_break")
            for engine in ("newton", "wanphys"):
                self.collect(engine, root / engine, *options)
                self.collect(engine, root / f"old-{engine}" / "extended", "--suite", "cases/extended.json", *options)
                self.assertFalse((root / engine / "task1").exists())
                self.assertTrue((root / f"old-{engine}" / "extended/cases/basic_shapes_100k").is_dir())
            for reference, candidate in (("newton", "old-wanphys"), ("old-newton", "wanphys")):
                report = root / f"report-{candidate}"
                self.command(
                    "compare-runs", "--reference", root / reference, "--candidate", root / candidate, "--output", report
                )
                self.command("verify", report)
                self.assertEqual(
                    {p.name for p in report.iterdir()},
                    {"extended"} if candidate.startswith("old") else {"task2", "task3"},
                )

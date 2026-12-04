"""Command line entry points for running or reviewing a benchmark."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

from .protocol import capture_directories, case_protocol, load_suite, metric_kind, positive_int, positive_number, read_json, write_json
from .runner import _capture_trials, compare_trajectories, run, verify
from .score_reports import CASE_SCENES, read_team_reports
from .scoring import score
from .worker import run_worker


def _add_case_arguments(parser: argparse.ArgumentParser, *, repeatable: bool = False) -> None:
    parser.add_argument("--suite", type=Path, required=not repeatable, help="Path to a versioned suite JSON.")
    parser.add_argument("--case", action="append" if repeatable else "store", required=not repeatable)
    parser.add_argument("--frames", type=int, help="Override the accuracy frame count for a diagnostic run.")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="newton-test", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run", help="Collect raw trials from one engine.")
    _add_case_arguments(execute, repeatable=True)
    execute.add_argument("--mode", choices=("all", "accuracy", "performance"), default="all")
    engine = execute.add_mutually_exclusive_group(required=True)
    engine.add_argument("--engine", choices=("newton", "novaphy", "wanphys"), help="Use the repository adapter and suites.")
    engine.add_argument("--reference", help="Collect only the Newton reference adapter.")
    engine.add_argument("--candidate", help="Collect only the participant adapter.")
    execute.add_argument(
        "--reference-data",
        type=Path,
        help="Saved Newton capture directory; compute comparison reports after candidate collection.",
    )
    execute.add_argument("--gpu", default="0", help="NVML device index or UUID used by the engine.")
    performance_length = execute.add_mutually_exclusive_group()
    performance_length.add_argument("--duration", type=float, help="Set the wall-clock duration per performance trial.")
    performance_length.add_argument(
        "--performance-frames", type=int, help="Time exactly this many frames per performance trial, after warmup."
    )
    execute.add_argument("--repetitions", type=int, help="Override the number of accuracy runs per engine.")
    execute.add_argument(
        "--performance-repetitions", type=int, help="Override the number of performance trials per engine."
    )
    execute.add_argument(
        "--timeout", type=float, default=1800, help="Process timeout per adapter invocation, in seconds."
    )
    execute.add_argument("--output", type=Path, help="New run directory (default with --engine: runs/ENGINE).")

    worker = commands.add_parser("worker", help="Run one trial from an engine adapter module or file.")
    worker.add_argument("--adapter", required=True, help="Importable module or Python file exporting prepare_trial().")
    worker.add_argument("--request", type=Path, required=True)
    worker.add_argument("--output", type=Path, required=True)

    compare = commands.add_parser("compare", help="Compare two previously exported trajectories.")
    _add_case_arguments(compare)
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--output", type=Path, help="Optional new JSON file for the full accuracy report.")

    saved = commands.add_parser("compare-runs", help="Compare two completed captures without running either engine.")
    saved.add_argument("--reference", type=Path, required=True)
    saved.add_argument("--candidate", type=Path, required=True)
    saved.add_argument("--output", type=Path, required=True, help="New directory for reports and input references.")

    report = commands.add_parser("report", help="View a report from a paired comparison archive.")
    report.add_argument("directory", type=Path)
    report.add_argument("--json", action="store_true")
    check = commands.add_parser("verify", help="Verify a raw capture or recompute an archived comparison.")
    check.add_argument("directory", type=Path)
    scoring = commands.add_parser("score", help="Calculate observation, task and total scores.")
    scoring.add_argument("--input", type=Path, required=True)
    scoring.add_argument("--rules", type=Path, default=Path("cases/scoring.json"))
    scoring.add_argument("--output", type=Path, required=True)
    score_reports = commands.add_parser("score-reports", help="Calculate scores from benchmark report directories.")
    score_reports.add_argument("--team", action="append", nargs=2, metavar=("ID", "RUN_DIR"), required=True)
    score_reports.add_argument("--rules", type=Path, default=Path("cases/scoring.json"))
    score_reports.add_argument("--output", type=Path, required=True)
    return parser


def _collect(args: argparse.Namespace) -> None:
    if args.engine:
        role = "reference" if args.engine == "newton" else "candidate"
        adapter = (Path("adapters") / args.engine / "adapter.py").resolve()
        command = [sys.executable, "-m", "newton_test_tools", "worker", "--adapter", str(adapter)]
        launcher = Path(os.environ.get("NEWTON_TEST_TOOLS_ROOT", Path.cwd())) / "run.py"
        if launcher.is_file():
            command = [sys.executable, "-I", str(launcher), "worker", "--adapter", str(adapter)]
        output = args.output or Path("runs") / args.engine
    else:
        if args.suite is None or args.output is None:
            raise ValueError("--reference and --candidate require --suite and --output")
        role = "reference" if args.reference is not None else "candidate"
        command = shlex.split(getattr(args, role))
        if not command:
            raise ValueError("adapter command must not be empty")
        output = args.output

    if args.reference_data is not None and role != "candidate":
        raise ValueError("--reference-data is only used when collecting a candidate engine")

    if args.suite is not None:
        suites = [(args.suite, output, load_suite(args.suite))]
    else:
        rules = read_json(Path("cases/scoring.json"))
        task_for_scene = {scene: task["id"] for task in rules["tasks"] for scene in task["scenes"]}
        extended = "novaphy_extended.json" if args.engine == "novaphy" else "extended.json"
        suites = []
        for path in (Path("cases/regular6.json"), Path("cases") / extended):
            suite = load_suite(path)
            by_task = {}
            for case in suite["cases"]:
                task = task_for_scene[CASE_SCENES[case["id"]]]
                by_task.setdefault(task, []).append(case)
            for task, cases in by_task.items():
                suites.append((path, output / f"task{task}", {**suite, "cases": cases, "scene_layout": "direct"}))
        if any((output / name).exists() for name in ("run.json", "regular", "regular6", "extended")):
            raise ValueError(f"select a new output root outside existing captures: {output}")

    overrides: dict = {"accuracy": {}, "performance": {}}
    if args.frames is not None:
        overrides["accuracy"]["num_frames"] = positive_int(args.frames, "--frames")
    performance = overrides["performance"]
    if args.duration is not None:
        performance["duration_seconds"] = positive_number(args.duration, "--duration")
    elif args.performance_frames is not None:
        performance["num_frames"] = positive_int(args.performance_frames, "--performance-frames")
    if args.repetitions is not None:
        overrides["accuracy"]["repetitions"] = positive_int(args.repetitions, "--repetitions")
    if args.performance_repetitions is not None:
        performance["repetitions"] = positive_int(args.performance_repetitions, "--performance-repetitions")
    modes = ["accuracy", "performance"] if args.mode == "all" else [args.mode]
    requested = args.case or []
    if len(requested) != len(set(requested)):
        raise ValueError("each --case can appear only once")
    pending = set(requested)
    captures = []
    for path, destination, suite in suites:
        by_id = {case["id"]: case for case in suite["cases"]}
        selected = [by_id[key] for key in requested if key in by_id] if requested else suite["cases"]
        pending.difference_update(by_id)
        plan = {**suite, "modes": modes, "cases": selected, "overrides": overrides}
        if not any(_capture_trials(plan, role)):
            continue
        if destination.exists():
            raise FileExistsError(f"output directory already exists: {destination}")
        captures.append((destination, plan, path.resolve().parent.parent / "examples/newton-scenes.zip"))
    if pending:
        raise ValueError(f"unknown case: {', '.join(sorted(pending))}")
    if not captures:
        raise ValueError(f"the selected cases have no {role} trials")
    if args.reference_data is not None:
        from .comparison import reference_data

        for destination, plan, _ in captures:
            plan["comparison_reference"] = reference_data(args.reference_data, plan, destination)
    for destination, plan, archive in captures:
        run(destination, plan, role, command, args.gpu, positive_number(args.timeout, "--timeout"), scene_archive=archive)
        print(f"Capture: {destination.resolve()}")
        if "comparison_reference" in plan:
            print(f"Report: {destination.resolve() / 'report.md'}")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    arguments = list(sys.argv[1:] if argv is None else argv)
    # Older environment launchers forward every command through `run`.
    # Accept their `run verify DIR` without entering the simulation parser.
    if arguments[:2] == ["run", "verify"]:
        arguments.pop(0)
    args = parser.parse_args(arguments)
    try:
        if args.command == "compare-runs":
            from .comparison import compare_saved_runs

            for directory in compare_saved_runs(args.reference, args.candidate, args.output):
                print(f"Report: {directory / 'report.md'}")
            return 0
        if args.command in ("score", "score-reports"):
            if args.command == "score":
                data = read_json(args.input)
            else:
                teams: dict[str, list[Path]] = {}
                for team_id, directory in args.team:
                    path = Path(directory).expanduser()
                    reports = [path] if (path / "report.json").is_file() else capture_directories(path)
                    teams.setdefault(team_id, []).extend(reports)
                if len(teams) == 1:
                    placeholder = "pending"
                    while placeholder in teams:
                        placeholder += "_"
                    data = {
                        "teams": [read_team_reports(team_id, directories) for team_id, directories in teams.items()]
                    }
                    scene_ids = {scene for task in read_json(args.rules)["tasks"] for scene in task["scenes"]}
                    data["teams"].append(
                        {
                            "id": placeholder,
                            "scenes": {
                                scene_id: {
                                    "awaiting_results": True,
                                    "pending_observations": ["performance", "accuracy", "memory"],
                                }
                                for scene_id in scene_ids
                            },
                        }
                    )
                else:
                    data = {
                        "teams": [read_team_reports(team_id, directories) for team_id, directories in teams.items()]
                    }
            result = score(data, read_json(args.rules))
            if args.command == "score-reports":
                result["sources"] = {team["id"]: team.get("sources", []) for team in data["teams"]}
                by_id = {team["id"]: team for team in data["teams"]}
                for team in result["teams"]:
                    for scene in team["scenes"]:
                        scene["evidence"] = (
                            by_id[team["id"]].get("scenes", {}).get(scene["scene"], {}).get("source_cases", {})
                        )
            write_json(args.output, result)
            for team in result["teams"]:
                points = team["total_points"]
                display = f"{points:.2f}" if points is not None else "pending"
                print(f"{team['id']}: {display} / {result['maximum_points']}")
            return 0
        if args.command == "worker":
            run_worker(args.adapter, args.request, args.output)
            return 0
        if args.command == "verify":
            for capture in capture_directories(args.directory):
                verify(capture)
            print("Artifacts verified.")
            return 0
        if args.command == "report":
            path = args.directory / ("report.json" if args.json else "report.md")
            print(path.read_text(encoding="utf-8"), end="")
            return 0

        if args.command == "run":
            _collect(args)
            return 0

        suite = load_suite(args.suite)
        cases = {case["id"]: case for case in suite["cases"]}
        overrides = {"accuracy": {}, "performance": {}}
        if args.frames is not None:
            overrides["accuracy"]["num_frames"] = positive_int(args.frames, "--frames")
        case = cases[args.case]
        if metric_kind(case) != "rigid":
            raise ValueError("use verify to recompute an extended-case run")
        frames = case_protocol({**suite, "overrides": overrides}, case, "accuracy")["num_frames"]
        report = compare_trajectories(case, frames, read_json(args.candidate), read_json(args.reference))
        if args.output is not None:
            write_json(args.output, report)
        fields = ("x_C", "x_D", "x_K", "x", "orientation_relative_max")
        print(json.dumps({key: report[key] for key in fields if key in report}, allow_nan=False, indent=2))
        return 0
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        print(f"newton-test: {error}", file=sys.stderr)
        return 1

"""Compare a candidate capture against previously collected Newton data."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from .protocol import capture_directories, load_suite, metric_kind, read_json, scene_root, write_json
from .runner import (
    _capture_trials,
    _file_hashes,
    _markdown,
    _mode_directory,
    _read_comparison,
    _sha256,
    _trial_directory,
    verify,
)


def _reference_trials(plan: dict) -> dict:
    return {
        (case["id"], mode, number): (case, protocol)
        for case, mode, number, protocol in _capture_trials(plan, "reference")
    }


def _reference_scenes(directories: list[Path], plan: dict, *, check_files: bool) -> dict[str, Path]:
    """Match each reference scene, including aliases shared by the two fluid implementations."""
    required = {}
    for key, trial in _reference_trials(plan).items():
        required.setdefault(key[0], {})[key] = trial
    scenes = {}
    for directory in directories:
        reference = load_suite(directory / "run.json")
        if reference.get("capture_role") != "reference":
            raise ValueError(f"expected a Newton reference capture: {directory}")
        available = _reference_trials(reference)
        matches = [case for case, trials in required.items()
                   if all(available.get(key) == trial for key, trial in trials.items())]
        for case in matches:
            if case in scenes:
                raise ValueError(f"ambiguous Newton reference capture for {case}")
            scenes[case] = directory
        if matches and check_files:
            verify(directory)
    missing = required.keys() - scenes.keys()
    if missing:
        raise ValueError(f"Newton case configuration or protocol differs, or is missing: {', '.join(sorted(missing))}")
    return scenes


def reference_data(directory: Path, plan: dict, output: Path) -> dict[str, Any]:
    """Seal the reference manifests used by this plan before candidate simulation."""
    if not _reference_trials(plan):
        return {"directory": None, "hashes_sha256": None}
    directory = directory.expanduser().resolve()
    output = output.expanduser().resolve()
    if output.is_relative_to(directory):
        raise ValueError("write candidate results outside the Newton reference directory")
    matches = _reference_scenes(capture_directories(directory), plan, check_files=True)
    sources = [
        {"directory": os.path.relpath(path, output), "hashes_sha256": _sha256(path / "hashes.json")}
        for path in sorted(set(matches.values()))
    ]
    return sources[0] if len(sources) == 1 else {"captures": sources}


def compare_capture(output: Path, plan: dict, *, check_reference: bool) -> dict:
    output = output.expanduser().resolve()
    candidate = output
    original = plan
    if candidate_source := plan.get("comparison_candidate"):
        candidate = (output / candidate_source["directory"]).resolve()
        if candidate == output or _sha256(candidate / "hashes.json") != candidate_source["hashes_sha256"]:
            raise ValueError("the saved candidate capture or its manifest changed")
        original = load_suite(candidate / "run.json")
        if original.get("capture_role") != "candidate" or "comparison_candidate" in original:
            raise ValueError("comparison input must be an original candidate capture")
        if list(_capture_trials(original, "candidate")) != list(_capture_trials(plan, "candidate")):
            raise ValueError("candidate case configuration or protocol differs from the saved comparison")
        if check_reference:
            verify(candidate)
    source = plan["comparison_reference"]
    references = []
    reference_roots = {}
    for item in source.get("captures", [source]):
        if item["directory"] is None:
            continue
        path = (output / item["directory"]).resolve()
        if _sha256(path / "hashes.json") != item["hashes_sha256"]:
            raise ValueError("the Newton reference manifest changed after the candidate run was configured")
        references.append(path)
        reference_roots[path] = scene_root(path, load_suite(path / "run.json"))
    reference_for_case = _reference_scenes(references, plan, check_files=check_reference)
    candidate_scenes = scene_root(candidate, original)
    compared = {**plan, "comparison_version": 4}
    with tempfile.TemporaryDirectory(prefix="newton-test-comparison-") as temporary:
        view = Path(temporary)
        for role in ("candidate", "reference"):
            for case, mode, number, protocol in _capture_trials(plan, role):
                relative = _trial_directory(Path(), case, mode, role, number, protocol.get("repetitions", 1))
                destination = view / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                origin = candidate_scenes if role == "candidate" else reference_roots[reference_for_case[case["id"]]]
                destination.symlink_to(origin / relative, target_is_directory=True)
        for case in plan["cases"]:
            if metric_kind(case) == "tgv" and "accuracy" in plan["modes"]:
                relative = _mode_directory(Path(), case, "accuracy") / "spectrum.gdiag"
                destination = view / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.symlink_to(candidate_scenes / relative)
        # Reuse the existing calculators. Only temporary links are created; neither input is copied or changed.
        return _read_comparison(view, compared)


def write_comparison(output: Path, plan: dict) -> None:
    report = compare_capture(output, plan, check_reference=False)
    write_json(output / "report.json", report)
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write(_markdown(report))


def verify_comparison(output: Path, plan: dict) -> None:
    if compare_capture(output, plan, check_reference=True) != read_json(output / "report.json"):
        raise ValueError("recomputed comparison differs from the saved report")


def compare_saved_runs(reference: Path, candidate: Path, output: Path) -> list[Path]:
    """Write new reports while leaving both completed input captures unchanged."""
    reference, candidate, output = (path.expanduser().resolve() for path in (reference, candidate, output))
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    if output.is_relative_to(reference) or output.is_relative_to(candidate):
        raise ValueError("write comparison reports outside both input directories")
    pending = []
    for group in capture_directories(candidate):
        plan = load_suite(group / "run.json")
        if plan.get("capture_role") != "candidate" or "comparison_candidate" in plan:
            raise ValueError(f"--candidate must contain an original candidate capture: {group}")
        verify(group)
        destination = output if group == candidate else output / group.name
        plan = {**plan, "comparison_candidate": {
            "directory": os.path.relpath(group, destination),
            "hashes_sha256": _sha256(group / "hashes.json"),
        }}
        plan["comparison_reference"] = reference_data(reference, plan, destination)
        pending.append((destination, plan))
    for destination, plan in pending:
        destination.mkdir(parents=True)
        write_json(destination / "run.json", plan)
        write_comparison(destination, plan)
        write_json(destination / "hashes.json", _file_hashes(destination))
    return [directory for directory, _ in pending]

"""Compare a candidate capture against previously collected Newton data."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from .protocol import load_suite, metric_kind, read_json, write_json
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


def _validate_reference(directory: Path, plan: dict, *, check_files: bool) -> dict:
    reference = load_suite(directory / "run.json")
    if reference.get("capture_role") != "reference":
        raise ValueError(f"--reference-data must contain a Newton reference capture: {directory}")
    available = _reference_trials(reference)
    for key, trial in _reference_trials(plan).items():
        if available.get(key) != trial:
            raise ValueError(f"Newton case configuration or protocol differs, or is missing: {key}")
    if check_files:
        verify(directory)
    return reference


def reference_data(directory: Path, suite: Path, plan: dict, output: Path) -> dict[str, Any]:
    """Validate the saved reference before starting candidate simulation."""
    if not _reference_trials(plan):
        return {"directory": None, "hashes_sha256": None}
    directory = directory.expanduser().resolve()
    if not (directory / "run.json").is_file():
        groups = ("regular", "regular6") if suite.stem == "regular6" else ("extended",)
        matches = [directory / name for name in groups if (directory / name / "run.json").is_file()]
        if len(matches) != 1:
            raise ValueError(f"select a Newton capture directory or a root with an unambiguous suite: {directory}")
        directory = matches[0]
    if output.expanduser().resolve().is_relative_to(directory):
        raise ValueError("write candidate results outside the Newton reference directory")
    _validate_reference(directory, plan, check_files=True)
    return {
        "directory": os.path.relpath(directory, output.expanduser().resolve()),
        "hashes_sha256": _sha256(directory / "hashes.json"),
    }


def compare_capture(output: Path, plan: dict, *, check_reference: bool) -> dict:
    output = output.expanduser().resolve()
    candidate = output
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
    reference = None if source["directory"] is None else (output / source["directory"]).resolve()
    if _reference_trials(plan):
        if reference is None:
            raise ValueError("the saved Newton reference directory is missing")
        if _sha256(reference / "hashes.json") != source["hashes_sha256"]:
            raise ValueError("the Newton reference manifest changed after the candidate run was configured")
        _validate_reference(reference, plan, check_files=check_reference)
    compared = {**plan, "comparison_version": 4}
    with tempfile.TemporaryDirectory(prefix="newton-test-comparison-") as temporary:
        view = Path(temporary)
        for role, origin in (("candidate", candidate), ("reference", reference)):
            for case, mode, number, protocol in _capture_trials(plan, role):
                relative = _trial_directory(Path(), case, mode, role, number, protocol.get("repetitions", 1))
                destination = view / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.symlink_to(origin / relative, target_is_directory=True)
        for case in plan["cases"]:
            if metric_kind(case) == "tgv" and "accuracy" in plan["modes"]:
                relative = _mode_directory(Path(), case, "accuracy") / "spectrum.gdiag"
                destination = view / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.symlink_to(candidate / relative)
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


def _saved_reference(directory: Path, plan: dict) -> Path:
    if not _reference_trials(plan) or (directory / "run.json").is_file():
        return directory
    matches = []
    for group in ("regular", "regular6", "extended"):
        root = directory / group
        if not (root / "run.json").is_file():
            continue
        try:
            _validate_reference(root, plan, check_files=False)
        except ValueError:
            continue
        matches.append(root)
    if len(matches) != 1:
        raise ValueError(f"select a unique Newton capture matching the candidate configuration and protocol: {directory}")
    return matches[0]


def compare_saved_runs(reference: Path, candidate: Path, output: Path) -> list[Path]:
    """Write new reports while leaving both completed input captures unchanged."""
    reference, candidate, output = (path.expanduser().resolve() for path in (reference, candidate, output))
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    if output.is_relative_to(reference) or output.is_relative_to(candidate):
        raise ValueError("write comparison reports outside both input directories")
    groups = [candidate] if (candidate / "run.json").is_file() else [
        candidate / name for name in ("regular", "regular6", "extended")
        if (candidate / name / "run.json").is_file()
    ]
    if not groups:
        raise ValueError(f"select a candidate capture or a root with regular/extended captures: {candidate}")
    if {"regular", "regular6"}.issubset({group.name for group in groups}):
        raise ValueError("candidate root has both regular and regular6; select the intended capture directly")
    pending = []
    for group in groups:
        plan = load_suite(group / "run.json")
        if plan.get("capture_role") != "candidate" or "comparison_candidate" in plan:
            raise ValueError(f"--candidate must contain an original candidate capture: {group}")
        verify(group)
        destination = output if group == candidate else output / group.name
        source = _saved_reference(reference, plan)
        plan = {**plan, "comparison_candidate": {
            "directory": os.path.relpath(group, destination),
            "hashes_sha256": _sha256(group / "hashes.json"),
        }}
        plan["comparison_reference"] = {"directory": None, "hashes_sha256": None}
        if _reference_trials(plan):
            _validate_reference(source, plan, check_files=True)
            plan["comparison_reference"] = {
                "directory": os.path.relpath(source, destination),
                "hashes_sha256": _sha256(source / "hashes.json"),
            }
        pending.append((destination, plan))
    for destination, plan in pending:
        destination.mkdir(parents=True)
        write_json(destination / "run.json", plan)
        write_comparison(destination, plan)
        write_json(destination / "hashes.json", _file_hashes(destination))
    return [directory for directory, _ in pending]

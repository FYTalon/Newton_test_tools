"""Record only WanPhys deployment inputs, once per capture and outside timing."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

_ENVIRONMENT_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_DYNAMIC", "OMP_THREAD_LIMIT",
    "CUDA_VISIBLE_DEVICES", "CUDA_HOME", "CUDA_MODULE_LOADING", "CUDA_CACHE_DISABLE",
    "LD_LIBRARY_PATH", "XDG_CACHE_HOME", "WARP_CACHE_PATH", "WANPHYS_ASSET_PATH",
)


def _hash(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def capture_deployment(output: Path) -> dict[str, str]:
    """Keep a bounded environment snapshot and existing native-build records.

    No variables are assigned and no native libraries are copied here. The
    caller invokes this before preparing a trial, never inside a timed step.
    Standalone installations remain supported without the deployment manager.
    """
    prefix = Path(sys.prefix)
    snapshot: dict[str, Any] = {
        "format": "wanphys-deployment-record-v1",
        "python": sys.version,
        "environment": {key: os.environ.get(key) for key in _ENVIRONMENT_KEYS},
        "managed_environment": False,
    }
    state_file = prefix / "evaluation-environment.json"
    logs: list[Path] = []
    if state_file.is_file():
        state = json.loads(state_file.read_text())
        snapshot.update(managed_environment=True, configuration=state)
        source = (prefix / state["submission_manifest"]).resolve().parent
        version_file = source / "source-version.json"
        if version_file.is_file():
            snapshot["source_version"] = json.loads(version_file.read_text())
        native_path = prefix / state["native_manifest"]
        native = json.loads(native_path.read_text())
        snapshot["native_runtime"] = native
        snapshot["native_runtime_sha256"] = _hash(native_path)
        snapshot["environment"].update({key: os.environ.get(key) for key in native.get("libraries", {})})
        for name in ("build-request.json", "commands.json"):
            path = prefix / "build" / name
            if path.is_file():
                snapshot[name] = json.loads(path.read_text())
        environment_check = prefix / "environment-check.json"
        if environment_check.is_file():
            snapshot["dependency_versions"] = json.loads(environment_check.read_text())["versions"]
        for command in native.get("commands", []):
            path = prefix / "build" / Path(command["log"]).name
            if path.is_file():
                logs.append(path)
        snapshot["build_logs"] = {path.name: _hash(path) for path in logs}
    root = next((path for path in output.parents if (path / "run.json").is_file()), output)
    directory = root / "deployment"
    directory.mkdir(exist_ok=True)
    destination = directory / "wanphys.json"
    content = json.dumps(snapshot, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    if destination.exists():
        if destination.read_text() != content:
            raise ValueError("WanPhys deployment configuration changed within this capture")
    else:
        with destination.open("x") as stream:
            stream.write(content)
        if logs:
            log_directory = directory / "build-logs"
            log_directory.mkdir()
            for path in logs:
                shutil.copy2(path, log_directory / path.name)
    return {"record": os.path.relpath(destination, output), "sha256": _hash(destination)}

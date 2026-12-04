"""Prepare a runtime environment online; configure and compile engine sources onsite."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

SCRIPT: Path = Path(__file__).resolve()
FORMAT: str = "wanphys-eval-environment-v2"
PAYLOAD_FORMAT: str = "sim-bench-engine-source-v1"
EXCLUDED: set[str] = {".git", ".venv", "__pycache__", ".ruff_cache", "downloads", "runs", "outputs"}
NATIVE_FORMAT: str = "sim-bench-native-runtime-v2"


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            value.update(block)
    return value.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def child(root: Path, relative: str) -> Path:
    if Path(relative).is_absolute():
        raise ValueError(f"Expected a relative path: {relative}")
    result = root / relative
    if not result.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path leaves its package: {relative}")
    return result


def extract(source: Path, root: Path) -> None:
    """Extract regular files and bounded links, without restoring archive owners."""
    root.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            for item in archive.infolist():
                target = child(root, item.filename)
                if (item.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Submission ZIP symlinks are unsupported")
                if item.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(item) as src, target.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
        return
    links = []
    with tarfile.open(source) as archive:
        for item in archive:
            target = child(root, item.name)
            if item.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif item.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(item) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                target.chmod(item.mode & 0o777)
            elif item.issym() or item.islnk():
                links.append((item, target))
            else:
                raise ValueError(f"Unsupported archive member: {item.name}")
        for item, target in links:
            linked = (
                child(root, str((target.parent / item.linkname).relative_to(root)))
                if item.issym()
                else child(root, item.linkname)
            )
            if not linked.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Link leaves its package: {item.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if item.issym():
                target.symlink_to(os.path.relpath(linked, target.parent))
            else:
                os.link(linked, target)


def load_inputs(manifest: Path) -> list[dict]:
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    names = set()
    for row in rows:
        name = row["filename"]
        if Path(name).name != name or name in names or not re.fullmatch(r"[a-f0-9]{64}", row["sha256"]):
            raise ValueError(f"Invalid or duplicate dependency: {name}")
        names.add(name)
    return rows


def fetch(row: dict, directory: Path, offline: bool) -> None:
    path = directory / row["filename"]
    if path.is_file() and sha256(path) == row["sha256"]:
        print(f"Verified {path.name}", flush=True)
        return
    if offline or not row["url"]:
        raise ValueError(f"Missing verified local input: {path}")
    for attempt in range(3):
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
            candidate = Path(stream.name)
        try:
            with urlopen(row["url"], timeout=90) as source, candidate.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            if sha256(candidate) != row["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {row['filename']}")
            candidate.replace(path)
            print(f"Downloaded {path.name}", flush=True)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
        finally:
            candidate.unlink(missing_ok=True)


def submission_manifest(root: Path) -> Path:
    if (root / "runtime.json").is_file():
        return root / "runtime.json"
    candidates = list(root.glob("*/runtime.json"))
    if len(candidates) != 1:
        raise ValueError("The engine submission must contain one runtime.json; obtain it from the engine provider")
    return candidates[0]


def _install_cli(prefix: Path) -> None:
    """Forward the short command to the configured checkout's existing entry point."""
    command = prefix / "bin/newton-test"
    command.parent.mkdir(parents=True, exist_ok=True)
    command.write_text(
        '#!/bin/sh\n'
        '\'\'\'exec\' "$(dirname -- "$0")/python" -I "$0" "$@"\n'
        "' '''\n"
        "import runpy\n"
        "import sys\n"
        "from _wanphys_eval_environment import bootstrap\n\n"
        "configured = bootstrap()\n"
        "if configured is None:\n"
        '    raise SystemExit("Run onsite configure before using newton-test.")\n'
        'entry = (configured[1] / "run.py").resolve()\n'
        'sys.argv[0] = str(entry)\n'
        'runpy.run_path(str(entry), run_name="__main__")\n',
        encoding="utf-8",
    )
    command.chmod(0o755)


def repair_launchers(prefix: Path) -> None:
    base = prefix / ".python/bin/python3.11"
    for name in ("python", "python3", "python3.11"):
        target = prefix / "bin" / name
        target.unlink(missing_ok=True)
        target.symlink_to(os.path.relpath(base, target.parent))
    (prefix / "pyvenv.cfg").write_text("include-system-site-packages = false\nversion = 3.11\n")
    activate = prefix / "bin/activate"
    text, count = re.subn(
        r"^VIRTUAL_ENV=.*$",
        lambda _: 'VIRTUAL_ENV="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"',
        activate.read_text(),
        flags=re.MULTILINE,
    )
    if count != 1:
        raise ValueError("Unrecognized Bash activation script")
    activate.write_text(text)
    launcher = b"#!/bin/sh\n'''exec' \"$(dirname -- \"$0\")/python\" \"$0\" \"$@\"\n' '''\n"
    for path in (prefix / "bin").iterdir():
        if not path.is_file() or path.is_symlink():
            continue
        with path.open("rb") as stream:
            first = stream.readline(512)
            if first.startswith(b"#!") and b"/python" in first:
                body = stream.read()
            elif first == b"#!/bin/sh\n":
                second = stream.readline()
                if not second.startswith(b"'''exec' ") or b"/python" not in second:
                    continue
                if stream.readline().strip() != b"' '''":
                    raise ValueError(f"Unrecognized console script: {path}")
                body = stream.read()
            else:
                continue
        path.write_bytes(launcher + body)
    _install_cli(prefix)


def bootstrap(prefix: Path | None = None) -> tuple[Path, Path, dict] | None:
    """Run on every interpreter startup; no login-shell exports are required."""
    prefix = prefix or Path(sys.prefix)
    state_file = prefix / "evaluation-environment.json"
    if not state_file.is_file():
        return None
    state = read_json(state_file)
    if state["format"] != FORMAT:
        raise ValueError("Unsupported environment format")
    if not state.get("configured"):
        return None
    manifest = (prefix / state["submission_manifest"]).resolve()
    root, config = manifest.parent, read_json(manifest)
    native_manifest = child(prefix, state["native_manifest"])
    native = read_json(native_manifest)
    if native.get("format") != NATIVE_FORMAT:
        raise ValueError("Run configure from the current tool checkout with system Python to update this environment")
    _verify_native(prefix, root, native)
    tools = Path(state["tools_root"])
    tools = tools if tools.is_absolute() else prefix / tools
    if not (tools / "src/newton_test_tools/cli.py").is_file():
        raise ValueError("Tool directory moved; run the environment's run.py bind --tools-root NEW_PATH")
    paths = [str(tools / "src"), str(tools), str(prefix / "bindings")]
    sys.path[:0] = [path for path in paths if path not in sys.path]
    os.environ.update(
        NEWTON_TEST_TOOLS_ROOT=str(tools),
        PYTHONPATH=os.pathsep.join(paths),
        WANPHYS_ASSET_PATH=str(child(root, config["asset_path"])),
        XDG_CACHE_HOME=str(prefix / "cache"),
    )
    for key, value in native.get("libraries", {}).items():
        os.environ[key] = str(_native_path(prefix, root, value))
    return prefix, tools, config


def _native_path(prefix: Path, root: Path, value: str) -> Path:
    for token, directory in (("${SUBMISSION}", root), ("${BUILD}", prefix / "build"), ("${CACHE}", prefix / "cache")):
        value = value.replace(token, str(directory))
    path = Path(value)
    if not path.is_absolute() or "${" in value:
        raise ValueError("Native library records require resolved absolute paths")
    return path.resolve()


def _portable_native_path(prefix: Path, root: Path, path: Path) -> str:
    path = path.resolve()
    for token, directory in (("${BUILD}", prefix / "build"), ("${CACHE}", prefix / "cache"), ("${SUBMISSION}", root)):
        if path.is_relative_to(directory.resolve()):
            return token + "/" + path.relative_to(directory.resolve()).as_posix()
    raise ValueError("Native files must belong to this source package, build or cache directory")


def _verify_native(prefix: Path, root: Path, native: dict) -> None:
    artifacts = {}
    for item in [*native["artifacts"], *native.get("installed_files", [])]:
        path = _native_path(prefix, root, item["path"])
        if not path.is_file() or sha256(path) != item["sha256"]:
            raise ValueError(f"Native file changed or is missing; rerun onsite configure: {path}")
        artifacts[path] = item["sha256"]
    for key, value in native.get("libraries", {}).items():
        path = _native_path(prefix, root, value)
        if re.fullmatch(r"[A-Z][A-Z0-9_]*_LIBRARY", key) is None or path.suffix != ".so" or path not in artifacts:
            raise ValueError("Only declared and hashed native shared-library locations may be configured")
    if native.get("environment") or native.get("cache_files"):
        raise ValueError("Generic environment injection and startup cache copying are unsupported")


def _install_native(prefix: Path, root: Path, native: dict) -> dict:
    libraries = {}
    artifacts = []
    for item in native["artifacts"]:
        path = Path(item["path"]).resolve()
        if sha256(path) != item["sha256"]:
            raise ValueError("An onsite native artifact differs from its build record")
        artifacts.append({**item, "path": _portable_native_path(prefix, root, path)})
    declared = {_native_path(prefix, root, item["path"]) for item in artifacts}
    for key, value in native.get("environment", {}).items():
        path = _native_path(prefix, root, str(value))
        if re.fullmatch(r"[A-Z][A-Z0-9_]*_LIBRARY", key) is None or path.suffix != ".so" or path not in declared:
            raise ValueError(
                "Build scripts may declare native shared-library locations, not arbitrary environment keys"
            )
        libraries[key] = _portable_native_path(prefix, root, path)
    installed = []
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    for item in native.get("cache_files", []):
        if item.get("python_tag", tag) != tag:
            raise ValueError("The native extension requires a matching Python ABI")
        source = child(prefix / "build", item["source"])
        if source.resolve() not in declared or sha256(source) != item["sha256"]:
            raise ValueError("Only artifacts compiled by this onsite build may be installed")
        destination = child(prefix / "cache", item["destination"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        installed.append({"path": _portable_native_path(prefix, root, destination), "sha256": item["sha256"]})
    result = {
        key: value for key, value in native.items()
        if key not in ("format", "environment", "cache_files", "artifacts")
    }
    result.update(format=NATIVE_FORMAT, libraries=libraries, artifacts=artifacts, installed_files=installed)
    _verify_native(prefix, root, result)
    return result


def _install_manager(prefix: Path) -> None:
    state_file = prefix / "evaluation-environment.json"
    state = read_json(state_file)
    state["configured"] = False
    manifest = prefix / "dependencies.tsv"
    rows = load_inputs(manifest)
    if any(row["name"].lower() == "newton" for row in rows):
        rows = [row for row in rows if row["name"].lower() != "newton"]
        with manifest.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        lock = prefix / "requirements.lock"
        if lock.is_file():
            lock.write_text("\n".join(
                f"{row['name']}=={row['version']} --hash=sha256:{row['sha256']}"
                for row in rows if row["filename"].endswith(".whl")
            ) + "\n")
        state["dependency_manifest_sha256"] = sha256(manifest)
    write_json(state_file, state)
    for target in (prefix / "run.py", prefix / "lib/python3.11/site-packages/_wanphys_eval_environment.py"):
        if target.resolve() != SCRIPT:
            shutil.copy2(SCRIPT, target)
    _install_cli(prefix)


def check(prefix: Path, gpu: bool) -> dict:
    configured = bootstrap(prefix)
    tools = configured[1] if configured is not None else None
    if importlib.util.find_spec("newton") is not None:
        raise ValueError("This headless WanPhys environment must not contain the Newton engine package")
    versions = {}
    rows = load_inputs(prefix / "dependencies.tsv")
    unified_metrics = any(row["name"].lower().replace("_", "-") == "open3d-cpu" for row in rows)
    for row in rows:
        if not row["filename"].endswith(".whl"):
            continue
        actual = importlib.metadata.version(row["name"])
        if actual != row["version"]:
            raise ValueError(f"{row['name']}: expected {row['version']}, observed {actual}")
        versions[row["name"]] = actual
    modules = {}
    names = ("warp", "warp_nn", "mujoco", "mujoco_warp", "pxr.Usd", "onnx", "pybind11", "cmake", "ninja")
    if unified_metrics:
        names += ("numpy", "scipy", "trimesh", "PIL", "networkx", "open3d", "psutil", "pynvml")
    if configured is not None:
        names += ("wanphys", "wanphys.examples", "wanphys.viewer", "newton_test_tools")
    for name in names:
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as error:
            if error.name == "newton" or str(error.name).startswith("newton."):
                raise ValueError(
                    "Deploy Newton-free headless WanPhys source before configuring this environment"
                ) from error
            raise
        modules[name] = str(module.__file__)
    if configured is not None:
        viewer = importlib.import_module("wanphys.viewer")
        if not viewer.ViewerNull.__module__.startswith("wanphys."):
            raise ValueError("Deploy WanPhys source with its native headless viewer before using this environment")
    if tools is not None and not Path(modules["newton_test_tools"]).resolve().is_relative_to(tools.resolve()):
        raise ValueError("An older installed evaluator shadowed the selected checkout")
    import warp as wp

    devices = []
    if gpu:
        wp.init()
        devices = [{"alias": str(device), "name": device.name} for device in wp.get_devices()]
        if not any(device.is_cuda for device in wp.get_devices()):
            raise ValueError("No usable CUDA device")
        import pynvml

        pynvml.nvmlInit()
        pynvml.nvmlShutdown()
    result = {
        "environment_profile": "wanphys-task123456" if unified_metrics else "wanphys-task123-legacy",
        "python": sys.version,
        "executable": sys.executable,
        "prefix": str(prefix),
        "configured": configured is not None,
        "tools_root": str(tools) if tools is not None else None,
        "modules": modules,
        "versions": versions,
        "devices": devices,
    }
    write_json(prefix / "environment-check.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def build(args: argparse.Namespace) -> None:
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise ValueError("Build on Linux x86_64, matching the offline test machine")
    prefix = args.prefix.expanduser().absolute()
    if prefix.exists() or prefix.is_symlink():
        raise FileExistsError(f"Refusing to overwrite an existing environment: {prefix}")
    rows = load_inputs(args.manifest)
    args.downloads.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda row: fetch(row, args.downloads, args.offline), rows))
    python_row = next(row for row in rows if row["name"].lower().startswith("cpython"))
    if not python_row["version"].startswith("3.11."):
        raise ValueError("This environment profile requires CPython 3.11")
    prefix.mkdir(parents=True)
    try:
        with tempfile.TemporaryDirectory(dir=prefix) as temporary:
            unpack = Path(temporary)
            extract(args.downloads / python_row["filename"], unpack)
            (unpack / "python").rename(prefix / ".python")
        clean = dict(os.environ)
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "NEWTON_TEST_TOOLS_ROOT"):
            clean.pop(key, None)
        subprocess.run([str(prefix / ".python/bin/python3.11"), "-I", "-m", "venv", str(prefix)], env=clean, check=True)
        python = prefix / "bin/python"
        requirements = prefix / "requirements.lock"
        requirements.write_text(
            "\n".join(
                f"{row['name']}=={row['version']} --hash=sha256:{row['sha256']}"
                for row in rows
                if row["filename"].endswith(".whl")
            )
            + "\n"
        )
        subprocess.run(
            [
                str(python),
                "-I",
                "-m",
                "pip",
                "--isolated",
                "install",
                "--no-index",
                "--no-cache-dir",
                "--only-binary=:all:",
                "--find-links",
                str(args.downloads.resolve()),
                "--require-hashes",
                "-r",
                str(requirements),
            ],
            env=clean,
            check=True,
        )
        shutil.copy2(args.manifest, prefix / "dependencies.tsv")
        site = prefix / "lib/python3.11/site-packages"
        shutil.copy2(SCRIPT, site / "_wanphys_eval_environment.py")
        shutil.copy2(SCRIPT, prefix / "run.py")
        (site / "wanphys_eval_environment.pth").write_text(
            "import _wanphys_eval_environment; _wanphys_eval_environment.bootstrap()\n"
        )
        write_json(
            prefix / "evaluation-environment.json",
            {
                "format": FORMAT,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "configured": False,
                "dependency_manifest_sha256": sha256(args.manifest),
            },
        )
        repair_launchers(prefix)
        subprocess.run([str(python), "-I", "-m", "pip", "check"], env=clean, check=True)
        subprocess.run([str(python), "-I", str(prefix / "run.py"), "check"], env=clean, check=True)
    except BaseException:
        shutil.rmtree(prefix)
        raise
    print(f"Built runtime-only environment (engine compilation is deferred): {prefix}", flush=True)
    if args.pack:
        pack(prefix, args.pack)


def configure(prefix: Path, args: argparse.Namespace) -> None:
    """Bind and build the separately delivered engine sources on the offline machine."""
    tools = args.tools_root.expanduser().resolve()
    if not (tools / "run.py").is_file() or not (tools / "src/newton_test_tools/cli.py").is_file():
        raise ValueError("Select the current onsite Newton_test_tools checkout")
    source = args.submission.expanduser().resolve()
    if source.is_dir():
        manifest = submission_manifest(source)
    else:
        destination = prefix / "submission"
        if destination.exists():
            raise FileExistsError("Submission already unpacked; pass its extracted directory for a rebuild")
        extract(source, destination)
        manifest = submission_manifest(destination)
    config = read_json(manifest)
    if config.get("format") != PAYLOAD_FORMAT:
        raise ValueError("Use a source-only submission; old precompiled runtime packages are not accepted")
    root = manifest.parent
    package = child(root, config["python_path"]) / "wanphys"
    if not (package / "__init__.py").is_file() or not child(root, config["asset_path"]).is_dir():
        raise ValueError("The submission is missing engine source or assets")
    script = child(root, config["build_script"])
    cuda = args.cuda_home.expanduser().resolve()
    if not (cuda / "bin/nvcc").is_file():
        raise ValueError("Onsite compilation requires a CUDA Toolkit directory containing bin/nvcc")
    state = read_json(prefix / "evaluation-environment.json")
    if state["format"] != FORMAT:
        raise ValueError("Rebuild the runtime-only v2 environment before configuring sources")
    state["configured"] = False
    write_json(prefix / "evaluation-environment.json", state)
    build = prefix / "build"
    build.mkdir(exist_ok=True)
    native_manifest = build / "native-runtime.json"
    native_manifest.unlink(missing_ok=True)
    command = [
        str(prefix / "bin/python"),
        "-I",
        str(script),
        "--source",
        str(root),
        "--environment",
        str(prefix),
        "--build",
        str(build),
        "--cuda-home",
        str(cuda),
        "--architectures",
        args.architectures,
        "--jobs",
        str(args.jobs),
        "--output-manifest",
        str(native_manifest),
    ]
    write_json(
        build / "build-request.json", {"command": command, "started_utc": datetime.now(timezone.utc).isoformat()}
    )
    subprocess.run(command, check=True)
    native = read_json(native_manifest)
    if native.get("format") != "sim-bench-native-runtime-v1" or not native.get("artifacts"):
        raise ValueError("The onsite build did not report its native artifacts")
    native = _install_native(prefix, root, native)
    write_json(native_manifest, native)
    bindings = prefix / "bindings"
    bindings.mkdir(exist_ok=True)
    link = bindings / "wanphys"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(os.path.relpath(package, bindings), target_is_directory=True)
    state.update(
        configured=True,
        submission_manifest=os.path.relpath(manifest, prefix),
        submission_manifest_sha256=sha256(manifest),
        tools_root=os.path.relpath(tools, prefix),
        native_manifest=str(native_manifest.relative_to(prefix)),
        configured_utc=datetime.now(timezone.utc).isoformat(),
    )
    write_json(prefix / "evaluation-environment.json", state)
    subprocess.run([str(prefix / "bin/python"), "-I", str(prefix / "run.py"), "check", "--gpu"], check=True)
    print(f"Onsite source build and configuration completed: {prefix}", flush=True)


def pack(prefix: Path, destination: Path) -> None:
    if read_json(prefix / "evaluation-environment.json").get("configured") or any(
        (prefix / name).exists() for name in ("submission", "build", "bindings")
    ):
        raise ValueError("Pack the runtime environment before onsite configuration and engine compilation")
    destination = destination.expanduser().resolve()
    if destination.is_relative_to(prefix.resolve()):
        raise ValueError("Write the archive outside the environment directory")
    with tarfile.open(destination, "x:gz", compresslevel=1) as archive:
        archive.add(
            prefix,
            arcname=prefix.name,
            filter=lambda member: None if Path(member.name).parts[1:2] == ("cache",) else member,
        )
    destination.with_suffix(destination.suffix + ".sha256").write_text(
        sha256(destination) + "  " + destination.name + "\n"
    )
    print(f"Portable archive: {destination}", flush=True)


def execute(prefix: Path, action: str, rest: list[str], gpu: bool) -> None:
    python = prefix / "bin/python"
    command = [str(python), "-I", str(prefix / "run.py"), "_execute", str(prefix), action]
    if action == "check" and gpu:
        command.append("--gpu")
    command.extend(rest)
    raise SystemExit(subprocess.call(command))


def _configure_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--submission", type=Path, required=True, help="Separately delivered source-only engine package"
    )
    parser.add_argument("--tools-root", type=Path, required=True)
    parser.add_argument("--cuda-home", type=Path, required=True)
    parser.add_argument("--architectures", default="native")
    parser.add_argument("--jobs", type=int, default=2)


def _configure_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compile and bind engine source on the offline machine")
    _configure_arguments(parser)
    return parser


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "_execute":
        prefix, action, *rest = sys.argv[2:]
        prefix = Path(prefix)
        if Path(sys.prefix).resolve() != prefix.resolve():
            raise ValueError("The relocated interpreter did not enter the expected environment")
        if action == "check":
            check(prefix, "--gpu" in rest)
            return
        if action == "configure":
            configure(prefix, _configure_parser().parse_args(rest))
            return
        configured = bootstrap(prefix)
        if configured is None:
            raise ValueError("Run onsite configure with the source submission before evaluating the engine")
        _, tools, _ = configured
        os.chdir(tools)
        from newton_test_tools.cli import main as cli

        if action == "worker":
            rest = ["--adapter", str(tools / "adapters/wanphys/adapter.py"), *rest]
        raise SystemExit(cli([action, *rest]))
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("build", help="Build on the online machine; only a new prefix is permitted")
    create.add_argument("--prefix", type=Path, required=True)
    create.add_argument("--manifest", type=Path, default=SCRIPT.with_name("dependencies.tsv"))
    create.add_argument("--downloads", type=Path, default=SCRIPT.with_name("downloads"))
    create.add_argument("--offline", action="store_true", help="Use verified local dependency inputs only")
    create.add_argument("--pack", type=Path)
    for name in ("check", "run", "worker", "bind", "pack", "configure"):
        sub = commands.add_parser(name)
        sub.add_argument("--env", type=Path, default=SCRIPT.parent)
        if name == "check":
            sub.add_argument("--gpu", action="store_true")
        elif name == "bind":
            sub.add_argument("--tools-root", type=Path, required=True)
        elif name == "pack":
            sub.add_argument("--output", type=Path, required=True)
        elif name == "configure":
            _configure_arguments(sub)
    args, rest = parser.parse_known_args()
    if rest and args.command not in {"run", "worker"}:
        parser.error("unrecognized arguments: " + " ".join(rest))
    if args.command == "build":
        build(args)
    else:
        prefix = args.env.expanduser().resolve()
        if args.command == "bind":
            tools = args.tools_root.resolve()
            if not (tools / "run.py").is_file() or not (tools / "src/newton_test_tools/cli.py").is_file():
                raise ValueError("Select the current offline evaluator checkout")
            state = read_json(prefix / "evaluation-environment.json")
            state["tools_root"] = os.path.relpath(tools, prefix)
            write_json(prefix / "evaluation-environment.json", state)
            print(f"Bound evaluator: {tools}")
        elif args.command == "pack":
            pack(prefix, args.output)
        elif args.command == "configure":
            _install_manager(prefix)
            execute(
                prefix,
                "configure",
                [
                    "--submission",
                    str(args.submission),
                    "--tools-root",
                    str(args.tools_root),
                    "--cuda-home",
                    str(args.cuda_home),
                    "--architectures",
                    args.architectures,
                    "--jobs",
                    str(args.jobs),
                ],
                False,
            )
        else:
            execute(prefix, args.command, rest[1:] if rest[:1] == ["--"] else rest, getattr(args, "gpu", False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"environment setup: {error}") from error

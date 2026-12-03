"""Build, relocate and operate a self-contained WanPhys evaluation environment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.metadata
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
FORMAT: str = "wanphys-eval-environment-v1"
PAYLOAD_FORMAT: str = "sim-bench-engine-runtime-v1"
EXCLUDED: set[str] = {".git", ".venv", "__pycache__", ".ruff_cache", "downloads", "runs", "outputs"}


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


def copy_tools(source: Path, destination: Path) -> None:
    if not (source / "run.py").is_file() or not (source / "src/newton_test_tools/cli.py").is_file():
        raise ValueError(f"Not a current Newton_test_tools checkout: {source}")
    destination.mkdir()
    for name in (
        "src",
        "adapters",
        "cases",
        "docs",
        "examples",
        "offline_deps",
        "README.md",
        "LICENSE",
        "pyproject.toml",
        "run.py",
    ):
        path = source / name
        if path.is_dir():
            shutil.copytree(path, destination / name, ignore=shutil.ignore_patterns(*EXCLUDED, "*.tar", "*.tar.gz"))
        elif path.is_file():
            shutil.copy2(path, destination / name)


def submission_manifest(root: Path) -> Path:
    if (root / "runtime.json").is_file():
        return root / "runtime.json"
    candidates = list(root.glob("*/runtime.json"))
    if len(candidates) != 1:
        raise ValueError("The engine submission must contain one runtime.json; obtain it from the engine provider")
    return candidates[0]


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


def bootstrap(prefix: Path | None = None) -> tuple[Path, Path, dict] | None:
    """Run on every interpreter startup; no login-shell exports are required."""
    prefix = prefix or Path(sys.prefix)
    state_file = prefix / "evaluation-environment.json"
    if not state_file.is_file():
        return None
    state = read_json(state_file)
    if state["format"] != FORMAT:
        raise ValueError("Unsupported environment format")
    manifest = child(prefix, state["submission_manifest"])
    root, config = manifest.parent, read_json(manifest)
    tools = Path(state.get("tools_root", "tools"))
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
        WARP_CACHE_PATH=str(prefix / "cache/warp"),
        CUDA_CACHE_PATH=str(prefix / "cache/cuda"),
        MPLCONFIGDIR=str(prefix / "cache/matplotlib"),
        MPLBACKEND="Agg",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    os.environ["PATH"] = str(prefix / "bin") + os.pathsep + os.environ.get("PATH", "/usr/bin:/bin")
    for key, value in config.get("environment", {}).items():
        if key in {"PATH", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "NEWTON_TEST_TOOLS_ROOT"}:
            raise ValueError(f"Reserved runtime environment key: {key}")
        os.environ[key] = str(value).replace("${SUBMISSION}", str(root)).replace("${CACHE}", str(prefix / "cache"))
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    for item in config.get("cache_files", []):
        if item.get("python_tag", tag) != tag:
            raise ValueError("The engine's native extension needs a matching Python ABI")
        source = child(root, item["source"])
        destination = child(prefix / "cache", item["destination"])
        if not destination.exists():
            if sha256(source) != item["sha256"]:
                raise ValueError(f"Native input checksum mismatch: {source.name}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    return prefix, tools, config


def check(prefix: Path, gpu: bool) -> dict:
    _, tools, _ = bootstrap(prefix)
    versions = {}
    for row in load_inputs(prefix / "dependencies.tsv"):
        if not row["filename"].endswith(".whl"):
            continue
        actual = importlib.metadata.version(row["name"])
        if actual != row["version"]:
            raise ValueError(f"{row['name']}: expected {row['version']}, observed {actual}")
        versions[row["name"]] = actual
    modules = {}
    for name in ("wanphys", "newton_test_tools", "warp", "warp_nn", "mujoco", "mujoco_warp", "pxr.Usd", "onnx"):
        module = importlib.import_module(name)
        modules[name] = str(module.__file__)
    if not Path(modules["newton_test_tools"]).resolve().is_relative_to(tools.resolve()):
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
        "python": sys.version,
        "executable": sys.executable,
        "prefix": str(prefix),
        "tools_root": str(tools),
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
        copy_tools(args.tools_root.resolve(), prefix / "tools")
        if args.submission.is_dir():
            shutil.copytree(
                args.submission, prefix / "submission", ignore=shutil.ignore_patterns(*EXCLUDED, "env", "var")
            )
        else:
            extract(args.submission, prefix / "submission")
        manifest = submission_manifest(prefix / "submission")
        config = read_json(manifest)
        if config["format"] != PAYLOAD_FORMAT:
            raise ValueError("Unsupported submission runtime.json format")
        package = child(manifest.parent, config["python_path"]) / "wanphys"
        if not (package / "__init__.py").is_file() or not child(manifest.parent, config["asset_path"]).is_dir():
            raise ValueError("The submission is missing its WanPhys source or assets")
        (prefix / "bindings").mkdir()
        (prefix / "bindings/wanphys").symlink_to(
            os.path.relpath(package, prefix / "bindings"), target_is_directory=True
        )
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
                "submission_manifest": str(manifest.relative_to(prefix)),
                "tools_root": "tools",
                "submission_manifest_sha256": sha256(manifest),
                "dependency_manifest_sha256": sha256(args.manifest),
            },
        )
        repair_launchers(prefix)
        subprocess.run([str(python), "-I", "-m", "pip", "check"], env=clean, check=True)
        subprocess.run([str(python), "-I", str(prefix / "run.py"), "check"], env=clean, check=True)
    except BaseException:
        shutil.rmtree(prefix)
        raise
    print(f"Built portable environment: {prefix}", flush=True)
    if args.pack:
        pack(prefix, args.pack)


def pack(prefix: Path, destination: Path) -> None:
    destination = destination.expanduser().resolve()
    if destination.is_relative_to(prefix.resolve()):
        raise ValueError("Write the archive outside the environment directory")
    with tarfile.open(destination, "x:gz", compresslevel=1) as archive:
        archive.add(prefix, arcname=prefix.name)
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


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "_execute":
        prefix, action, *rest = sys.argv[2:]
        prefix = Path(prefix)
        if Path(sys.prefix).resolve() != prefix.resolve():
            raise ValueError("The relocated interpreter did not enter the expected environment")
        _, tools, _ = bootstrap(prefix)
        if action == "check":
            check(prefix, "--gpu" in rest)
            return
        os.chdir(tools)
        from newton_test_tools.cli import main as cli

        if action == "worker":
            rest = ["--adapter", str(tools / "adapters/wanphys/adapter.py"), *rest]
        raise SystemExit(cli([action, *rest]))
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("build", help="Build on the online machine; only a new prefix is permitted")
    create.add_argument("--prefix", type=Path, required=True)
    create.add_argument("--submission", type=Path, required=True, help="Private engine package or extracted directory")
    create.add_argument("--tools-root", type=Path, default=SCRIPT.parents[2])
    create.add_argument("--manifest", type=Path, default=SCRIPT.with_name("dependencies.tsv"))
    create.add_argument("--downloads", type=Path, default=SCRIPT.with_name("downloads"))
    create.add_argument("--offline", action="store_true", help="Use verified local dependency inputs only")
    create.add_argument("--pack", type=Path)
    for name in ("check", "run", "worker", "bind", "pack"):
        sub = commands.add_parser(name)
        sub.add_argument("--env", type=Path, default=SCRIPT.parent)
        if name == "check":
            sub.add_argument("--gpu", action="store_true")
        elif name == "bind":
            sub.add_argument("--tools-root", type=Path, required=True)
        elif name == "pack":
            sub.add_argument("--output", type=Path, required=True)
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
        else:
            execute(prefix, args.command, rest[1:] if rest[:1] == ["--"] else rest, getattr(args, "gpu", False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"environment setup: {error}") from error

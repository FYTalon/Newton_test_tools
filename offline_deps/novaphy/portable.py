"""Make a prepared CPython 3.11 venv usable at a new Linux filesystem path."""

from pathlib import Path
import os
import re
import shlex
import subprocess
import sys
import tempfile


def relative_console_scripts(env):
    # pip uses either a Python shebang or a shell trampoline for long paths.
    launcher = b"""#!/bin/sh
'''exec' "$(dirname -- "$0")/python" "$0" "$@"
' '''
"""
    for path in (env / "bin").iterdir():
        if path.is_symlink() or not path.is_file():
            continue
        with path.open("rb") as stream:
            first = stream.readline(512)
            if first.startswith(b"#!") and os.fsencode(env / "bin/python") in first:
                body = stream.read()
            elif first == b"#!/bin/sh\n":
                second = stream.readline()
                if (
                    not second.startswith(b"'''exec' ")
                    or os.fsencode(env / "bin/python") not in second
                ):
                    continue
                if stream.readline().strip() != b"' '''":
                    raise ValueError(f"Unrecognized interpreter launcher: {path.name}")
                body = stream.read()
            else:
                continue
        path.write_bytes(launcher + body)


def prepare(env, archive, cuda):
    runtime = env / ".beihang-python"
    if not runtime.exists():
        with tempfile.TemporaryDirectory(dir=env) as tmp:
            subprocess.run(["tar", "-xf", archive, "-C", tmp], check=True)
            (Path(tmp) / "python").rename(runtime)
    python = runtime / "bin/python3.11"
    subprocess.run(
        [python, "-I", "-c", "import sys; assert sys.version_info[:3] == (3, 11, 14)"],
        check=True,
    )
    for name in ("python", "python3", "python3.11"):
        link = env / "bin" / name
        with tempfile.TemporaryDirectory(dir=env / "bin") as tmp:
            new = Path(tmp) / name
            new.symlink_to(os.path.relpath(python, link.parent))
            new.replace(link)
    # CPython follows the interpreter symlink to discover its bundled base.
    (env / "pyvenv.cfg").write_text(
        "include-system-site-packages = false\nversion = 3.11.14\n"
    )
    activate = env / "bin/activate"
    activation = (
        'VIRTUAL_ENV="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"'
    )
    text, count = re.subn(
        r"^VIRTUAL_ENV=.*$", lambda _: activation, activate.read_text(), flags=re.M
    )
    if count != 1:
        raise ValueError("Unrecognized Bash venv activation script")
    activate.write_text(text)
    relative_console_scripts(env)

    sdk = env / "sdk"
    for pc in [
        *(sdk / "lib/pkgconfig").glob("*.pc"),
        sdk / "usr/share/pkgconfig/eigen3.pc",
    ]:
        pc.write_text(
            re.sub(
                r"^prefix=.*$", "prefix=${pcfiledir}/../..", pc.read_text(), flags=re.M
            )
        )
    cuda_default = "/usr/local/cuda-12.8"
    if cuda.is_relative_to(env):
        cuda_default = '"$VIRTUAL_ENV"/' + shlex.quote(str(cuda.relative_to(env)))
    script = """source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/bin/activate"
"""
    script += f"export CUDA_HOME=${{CUDA_HOME:-{cuda_default}}}\n"
    script += """export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$PATH"
export CMAKE_PREFIX_PATH="$VIRTUAL_ENV/sdk:$VIRTUAL_ENV/sdk/usr:$VIRTUAL_ENV/sdk/nvidia-mathdx-25.12.1-cuda12/nvidia/mathdx/25.12${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export PKG_CONFIG_PATH="$VIRTUAL_ENV/sdk/lib/pkgconfig:$VIRTUAL_ENV/sdk/usr/share/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export LD_LIBRARY_PATH="$VIRTUAL_ENV/sdk/lib:$CUDA_HOME/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"""
    (env / "build-env.sh").write_text(script)
    subprocess.run(
        [
            env / "bin/python",
            "-I",
            "-c",
            "import sys,sysconfig; from pathlib import Path; "
            "assert Path(sys.base_prefix).resolve() == Path(sys.argv[1]); "
            "assert (Path(sysconfig.get_path('include')) / 'Python.h').is_file()",
            runtime,
        ],
        check=True,
    )


if __name__ == "__main__":
    prepare(*(Path(arg).resolve() for arg in sys.argv[1:]))

#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")" && pwd -P)
active=false
if [[ ${1:-} == --active ]]; then
    (( $# <= 2 )) || { echo "Usage: bash install.sh --active [DOWNLOAD_DIR]" >&2; exit 2; }
    active=true
    env_dir=$(realpath -e -- "${VIRTUAL_ENV:?Activate the clean Python 3.11.14 venv first}")
    files=$(realpath -m -- "${2:-$root/downloads}")
    python="$env_dir/bin/python"
else
    (( $# == 1 || $# == 2 )) || { echo "Usage: bash install.sh DOWNLOAD_DIR [NEW_VENV_DIR]" >&2; exit 2; }
    files=$(realpath -e -- "$1")
    env_dir=$(realpath -m -- "${2:-$HOME/beihang}")
fi
cuda=${CUDA_HOME:-/usr/local/cuda-12.8}
if [[ -z ${CUDA_HOME:-} ]] && command -v nvcc >/dev/null; then
    cuda=$(dirname "$(dirname "$(realpath -e -- "$(command -v nvcc)")")")
fi
unset PYTHONHOME PYTHONPATH CMAKE_TOOLCHAIN_FILE CMAKE_PREFIX_PATH
for tool in gcc g++ dpkg-deb; do
    command -v "$tool" >/dev/null || { echo "Missing system tool: $tool" >&2; exit 1; }
done
nvcc_version=$("$cuda/bin/nvcc" --version)
printf '%s\n' "$nvcc_version"
if [[ $nvcc_version != *"release 12.8,"* ]]; then
    echo "CUDA Toolkit 12.8 required" >&2
    exit 1
fi
work=$(mktemp -d)
created_env=
cleanup() {
    rm -rf -- "$work"
    if [[ -n $created_env ]]; then rm -rf -- "$created_env"; fi
}
trap cleanup EXIT
if [[ $active == false ]]; then
    (cd -- "$files" && awk -F '\t' 'NR > 1 { print $4 "  " $3 }' "$root/dependencies.tsv" |
        sha256sum --check --quiet --strict -)
    mkdir -p -- "$(dirname "$env_dir")"
    mkdir -- "$env_dir"
    created_env=$env_dir
    runtime="$env_dir/.beihang-python"
    mkdir -- "$runtime"
    tar -xzf "$files/cpython-3.11.14-linux-x86_64.tar.gz" -C "$runtime" --strip-components=1
    python=${PYTHON311:-"$runtime/bin/python3.11"}
fi
"$python" - "$active" "$env_dir" <<'PY_CHECK'
import platform, sys
from pathlib import Path
if sys.implementation.name != "cpython" or sys.version_info[:3] != (3, 11, 14):
    raise SystemExit("CPython 3.11.14 required")
if sys.platform != "linux" or platform.machine() != "x86_64":
    raise SystemExit("Linux x86_64 required")
if sys.argv[1] == "true" and (sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != Path(sys.argv[2])):
    raise SystemExit("Activate a Python venv before using --active")
PY_CHECK
if [[ $active == true ]]; then
    "$python" "$root/download.py" "$files"
else
    "$python" -m venv "$env_dir"
fi
python="$env_dir/bin/python"
export PATH="$env_dir/bin:$cuda/bin:$PATH"
export PIP_CONFIG_FILE=/dev/null PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONNOUSERSITE=1
awk -F '\t' '$3 ~ /\.whl$/ && $1 != "newton" { print $1 "==" $2 " --hash=sha256:" $4 }' \
    "$root/dependencies.tsv" > "$work/requirements.txt"
"$python" -m pip install --no-index --no-cache-dir --find-links "$files" \
    --require-hashes --force-reinstall -r "$work/requirements.txt"

sdk="$env_dir/sdk"
mkdir -p "$sdk"
dpkg-deb -x "$files/libeigen3-dev_3.4.0-4build0.1_all.deb" "$sdk"
tar -xf "$files/nvidia-mathdx-25.12.1-cuda12.tar.gz" -C "$sdk"
tar -xf "$files/tinyxml2-11.0.0.tar.gz" -C "$work"
tar -xf "$files/qhull-d1c2fc0.tar.gz" -C "$work"
export CC=gcc CXX=g++ CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-3}"
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_INSTALL_PREFIX=$sdk" -DCMAKE_INSTALL_LIBDIR=lib)
cmake -S "$work/tinyxml2-11.0.0" -B "$work/xml-build" "${common[@]}" -DBUILD_SHARED_LIBS=ON -Dtinyxml2_BUILD_TESTING=OFF
cmake --build "$work/xml-build"
cmake --install "$work/xml-build"
cmake -S "$work/qhull-d1c2fc0caa5f644f3a0f220290d4a868c68ed4f6" -B "$work/hull-build" "${common[@]}" \
    -DBUILD_APPLICATIONS=OFF -DQHULL_ENABLE_TESTING=OFF -DBUILD_SHARED_LIBS=ON -DBUILD_STATIC_LIBS=ON
cmake --build "$work/hull-build"
cmake --install "$work/hull-build"

"$python" "$root/portable.py" "$env_dir" "$files/cpython-3.11.14-linux-x86_64.tar.gz" "$cuda"
"$python" -m pip check
"$python" -c 'import numpy, scipy, trimesh, pxr.Usd, collada, PIL, onnx, matplotlib, pynvml, psutil, open3d, networkx; print("Python imports OK")'
created_env=
printf 'Activate for building: source %q\n' "$env_dir/build-env.sh"

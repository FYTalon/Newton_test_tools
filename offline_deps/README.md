# Linux CUDA 离线构建环境

WanPhys 候选环境请使用[单脚本构建、打包及迁移流程](wanphys/README.md)；该流程将代码、资产和运行依赖封装在独立环境内。以下保留原有通用构建依赖流程，两套环境分别创建，不混装。

在联网设备上下载原始依赖文件，在离线 Ubuntu 上用安装脚本创建 `beihang`。联网设备只需 Python 3.11 或更高版本，可以使用 Windows、Linux 或 macOS。

## 1. 下载并打包依赖

在本仓库目录打开终端。Linux 和 macOS 执行下面的命令。

```bash
python3 download.py downloads --pack linux-cuda-build-env-offline.tar
```

Windows 执行下面的命令。

```powershell
py -3 download.py downloads --pack linux-cuda-build-env-offline.tar
```

脚本按清单下载依赖，校验各文件的 SHA-256，然后将原件、清单和安装脚本写入 `linux-cuda-build-env-offline.tar`，并打印整包的 SHA-256。将这个 tar 拷到离线机的本地磁盘。

## 2. 离线创建环境

目标平台为 Ubuntu 24.04 LTS x86_64。机器上需要 Bash、GNU tar、coreutils、awk、dpkg-deb、GCC/G++ 和 CUDA Toolkit 12.8。GCC 13 已验证。运行 GPU 程序还需可用的 NVIDIA 驱动。安装脚本使用包内的 CPython 3.11.14。

在存放 tar 的本地目录打开 Bash，执行下面两行。`./beihang` 由安装脚本新建，须使用尚不存在的目录名。

```bash
tar -xf linux-cuda-build-env-offline.tar
bash ./linux-cuda-build-env/install.sh ./linux-cuda-build-env/downloads ./beihang
```

安装脚本校验本地清单，创建虚拟环境，从本地 wheel 安装 Python 包，在 `beihang/sdk/` 部署 Eigen 和 MathDx，并从随包源码编译 TinyXML2 和 Qhull。工具链默认使用本机的 `/usr/local/cuda-12.8`，也可通过当前 PATH 中的 nvcc 识别。其他安装位置可在运行安装脚本和激活环境前设置 `CUDA_HOME`。

## 3. 激活并检查

在同一目录执行以下命令，再进入项目源码目录编译。

```bash
source ./beihang/build-env.sh
python -c 'import sys; print(sys.executable, sys.version.split()[0], sep="\n")'
python -m pip check
cmake --version
nvcc --version
```

## 依赖清单

[dependencies.tsv](dependencies.tsv) 列出每个原件的版本、下载地址和 SHA-256。清单包含 CPython 3.11.14、Eigen 3.4.0、TinyXML2 11.0.0、Qhull 固定版本、NVIDIA MathDx 25.12.1 CUDA 12 及 Python wheel。Python 构建工具包括 pybind11 3.0.2、CMake 3.28.3、Ninja 1.13.0 和 scikit-build-core 1.1.2。[CPython 运行时发布页](https://github.com/astral-sh/python-build-standalone/releases/tag/20251209) · [NVIDIA MathDx 下载与许可](https://developer.nvidia.com/cusolverdx-downloads)

通用运行依赖包括 NumPy 2.4.6、SciPy 1.17.1、trimesh 4.12.2、Pillow、psutil、nvidia-ml-py、NetworkX 和 Open3D。Pillow 的导入名是 `PIL`，nvidia-ml-py 是 `pynvml`。

已有干净的 CPython 3.11.14 虚拟环境时，也可在联网 Ubuntu 上激活它，执行 `bash install.sh --active`。复制整个准备好的环境时，保留隐藏文件、符号链接和执行权限，再从新目录执行 `source ./beihang/build-env.sh`。

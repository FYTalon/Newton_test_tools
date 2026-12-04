# WanPhys：联网准备环境，断网机器现场编译

流程分为两段：**联网机器只创建依赖环境；源码和资产单独交付，到断网机器后再编译、配置和运行。** 环境脚本不在联网阶段导入或编译 WanPhys，不将本引擎的预编译库、代码或运行缓存装入迁移包。

机构的 Newton 参考环境保持独立；本目录只负责 WanPhys 候选环境。NovaPhy 的环境流程见 [novaphy](../novaphy/README.md)。

**默认只构建一份 `wanphys-env`，供任务 1、2、3、4、5、6 共用。** 统一清单已经包含 GAUGE 指标需要的 Open3D CPU 0.19.0、NumPy、SciPy、trimesh、Pillow、NetworkX、USD、psutil 和 NVML 及依赖，无需另建 task456 环境或再运行补装脚本。Open3D CPU 供原版几何指标使用，仿真仍使用所选 GPU。引擎方另行交付现场场景、原版评测脚本和固定版本 SiMonitor 源码；这些源码不放入纯依赖环境。

## 1. 联网机器：只创建并打包依赖环境

在 Linux x86_64 上操作，系统与断网机器相容。准备机需要 Python 3.10 以上、网络和磁盘空间，不需要 GPU、uv 或 CUDA 编译器。

Windows x86_64 笔记本可通过 WSL2 Ubuntu 创建同样的 Linux 环境包，不需要另找 Linux 电脑。在管理员 PowerShell 中安装：

```powershell
wsl --install --web-download -d Ubuntu-22.04
```

按提示重启；首次进入 Ubuntu 后设置 Linux 用户名和密码。后续命令在 Ubuntu 窗口执行。先安装准备阶段所需系统包：

```bash
sudo apt-get update
sudo apt-get install -y python3 ca-certificates libgomp1 libgl1 libegl1
```

将公共工具源码放在 Ubuntu 的 home 目录，再执行下面的 `build`。生成环境与 `.tar.gz` 后，将压缩包和 `.sha256` 原文件复制到 Windows 文件夹或移动磁盘；无需复制整个 WSL。不要用原生 Windows Python 创建环境或解压、重打包其中的 Linux 文件。安装与文件操作见 [Microsoft WSL 说明](https://learn.microsoft.com/en-us/windows/wsl/install)和[文件系统说明](https://learn.microsoft.com/en-us/windows/wsl/filesystems)。

克隆公共工具并进入仓库根目录，执行：

```bash
python3 offline_deps/wanphys/setup.py build \
  --prefix ../wanphys-env \
  --pack ../wanphys-runtime.tar.gz
```

脚本按 `dependencies.tsv` 下载并校验输入，创建包含 CPython 3.11.14 的独立环境，安装固定版本的运行依赖、CMake、pybind11、Ninja 和构建所需头文件，修正迁移后的解释器和命令入口，生成压缩包及 `.sha256` 文件。安装使用已校验的 wheel，不编译本引擎代码，也不覆盖系统 Python。

环境目录必须尚不存在。下载中断后可重试，正确的下载文件会复用。使用已准备的依赖时，可追加 `--manifest 清单.tsv --downloads 本地文件目录 --offline`。

检查依赖环境：

```bash
../wanphys-env/bin/python -I ../wanphys-env/run.py check
```

此时输出 `configured: false` 是正常结果；WanPhys 尚未部署。新环境的 `environment_profile` 为 `wanphys-task123456`，检查同时导入任务 4、5、6 的指标依赖。运行环境包含 Warp 1.17.0、warp-nn 0.3.1、MuJoCo / MuJoCo-Warp 3.12.0、Open3D CPU 0.19.0 等，完整版本和原件哈希见依赖清单。候选环境不安装 Newton 引擎；`newton-usd-schemas` 是独立的 USD 资产 schema 包，继续保留。源码须提供 WanPhys 自有的 `ViewerNull`，图形查看器不属于此无界面环境。机构参考端保持独立。

## 2. 复制到断网机器的材料

- `wanphys-runtime.tar.gz` 和对应 `.sha256`。
- 引擎方单独提供的**源码与资产包**，包含 `runtime.json` 和现场构建脚本，不包含本引擎的预编译库。
- 双方约定的同版 `Newton_test_tools` 源码，包含 `examples/newton-scenes.zip`。

不要只复制 `bin/` 或 `site-packages/`。环境包须保留隐藏文件、符号链接和执行权限。环境配置并编译过引擎后，`pack` 会拒绝将它当成纯依赖环境再次打包。

断网机器需要 NVIDIA 驱动、GCC/G++ 和完整 CUDA Toolkit。与现场统一时使用 CUDA Toolkit 12.8，确认其目录下有 `bin/nvcc`；仅有驱动不能替代编译器。CMake、pybind11 和 Ninja 已在虚拟环境中，无需现场联网安装。

## 3. 断网机器：解压、现场编译并配置

下面以 `/data/wanphys_eval` 为部署目录。把环境包、源码包和公共工具放到本地磁盘，先核对各自校验文件，再解压。替换为实际文件名：

```bash
mkdir -p /data/wanphys_eval
tar --no-same-owner -xzf wanphys-runtime.tar.gz -C /data/wanphys_eval
python3 -m zipfile -e WanPhys_source.zip /data/wanphys_eval
```

公共工具若以 `Newton_test_tools.tar.gz` 交付，解压到同一个部署目录；包内顶层目录应为 `Newton_test_tools/`：

```bash
tar --no-same-owner -xzf Newton_test_tools.tar.gz -C /data/wanphys_eval
```

假设解压后的源码包目录为 `/data/wanphys_eval/WanPhys_source`，公共工具在 `/data/wanphys_eval/Newton_test_tools`，执行一条现场配置命令：

```bash
/data/wanphys_eval/wanphys-env/bin/python -I \
  /data/wanphys_eval/wanphys-env/run.py configure \
  --submission /data/wanphys_eval/WanPhys_source \
  --tools-root /data/wanphys_eval/Newton_test_tools \
  --cuda-home /usr/local/cuda-12.8 \
  --jobs 2
```

也可将 `--submission` 指向尚未解压的源码 ZIP；脚本会解压到环境的 `submission/`。旧的预编译运行包不能作为此处的源码包。

该命令使用环境内的 Python、CMake、pybind11 和 Ninja，以及现场 GCC/G++、CUDA Toolkit，调用源码包自带的构建脚本，编译所需原生组件。成功后记录产物、SHA-256、构建命令及日志，绑定源码、资产、现场生成的库和公共工具，最后检查导入及 GPU。代码需要对其现场生成目录有写权限。

默认按当前 GPU 选择编译架构；如机构事先约定了固定架构，可以追加 `--architectures 89` 等明确数值。不要用更换架构绕过未经确认的工具链问题。

日志在环境的 `build/` 下：`build-request.json` 记录启动命令，`commands.json` 和各组件日志由源码构建脚本生成，`native-runtime.json` 记录实际编译产物及运行绑定。编译失败时查看对应日志，补齐现场工具链后，使用已解压的同一源码目录重新执行 `configure`。

运行时继承机器或第三方提供的线程设置，脚本不设置 `OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS` 等线程数；未设置时保持未设置。只绑定代码、资产、工具、原生扩展缓存和已校验的共享库位置，不设置额外的 CUDA、Warp 或绘图调优变量。

独立复查：

```bash
/data/wanphys_eval/wanphys-env/bin/python -I \
  /data/wanphys_eval/wanphys-env/run.py check --gpu
```

成功时为 `configured: true`，并打印实际模块路径、依赖版本及 GPU，保存 `environment-check.json`。首次仿真所需的 Warp 内核也在现场由 Warp 编译，原生组件和 GPU 运行缓存均不从联网机器携带。

### 同一环境运行任务 4、5、6

完成上述一次配置后，直接使用同一 `wanphys-env/bin/python` 执行引擎方源码包提供的任务 4、5、6 入口。现场 `demo.zip`、持久缓存、场景和输出目录按引擎方正式手册指定；不要安装其参考引擎的整个 `requirements.txt`。本环境只准备通用指标依赖，不修改组织方的公式、场景或仿真流程。

已配置好的旧 `wanphys-task123-legacy` 环境仍可用于原来的任务 1、2、3；它不代表已具备任务 4、5、6 的依赖。从零部署正式测试时，统一使用本清单重新构建的一份环境或本次对应备份，不叠加旧的 task456 补装包。

## 4. 机构 Bash 的启动入口

### 激活环境后用短命令

配置完成后，在 Bash 终端激活一次，后续直接使用 `python` 和 `newton-test`：

```bash
source /data/wanphys_eval/wanphys-env/bin/activate
python -c 'import sys; print(sys.executable)'
newton-test --help
```

`python` 应指向本环境的 `bin/python`。`activate` 按当前位置找到环境，整体移动部署目录后仍可使用；激活不设置线程数或计算参数。`newton-test` 使用本环境的 Python、`-I` 和已经绑定的公共工具 `run.py`，参数直接交给同一个工具入口；不会额外插入 `run`，也不使用 pip 里可能安装的旧版工具。相对路径与原来的公共 `run.py` 一致，以绑定的工具仓库为基准。

先做短测，再校验同一输出目录：

```bash
newton-test run --engine wanphys \
  --suite cases/regular6.json --case basic_shapes \
  --frames 3 --repetitions 1 \
  --performance-frames 50 --performance-repetitions 1 \
  --output /data/wanphys_eval/outputs/basic_shapes_smoke_1

newton-test verify /data/wanphys_eval/outputs/basic_shapes_smoke_1
```

校验成功显示 `Artifacts verified.`。`verify` 只校验已经完成的采集，不要求 `--engine`，也不重新仿真。正式采集不带短测覆盖参数：

```bash
newton-test run --engine wanphys --output /data/results/wanphys-run1
```

如果两边数据都已经采集完，直接生成比较报告：

```bash
newton-test compare-runs \
  --reference /data/results/newton \
  --candidate /data/results/wanphys-run1 \
  --output /data/results/comparison-run1
```

该命令只读取已有精度和性能数据，不启动引擎或重新计时，输出精度指标、FPS 比值和显存比值。完整采集根目录的报告沿用参评端分组目录名，例如 `task1/`、`task2/` 和 `task3/`；单个采集目录则直接写入指定输出目录。具体说明见[两边都采完后再比较](../../README.md#两边都采完后再比较)。

退出当前环境：

```bash
deactivate
```

`newton-test` 短入口由新版 `build` 或 `configure` 自动生成。旧交付包已有 `activate`；尚无短入口时，激活后可先使用原有入口：

```bash
cd /data/wanphys_eval/Newton_test_tools
python -I run.py verify /data/wanphys_eval/outputs/basic_shapes_smoke_1
```

### 无需激活的绝对路径入口

机构 Bash 也可继续明确使用实际环境和公共工具的绝对路径：

```bash
/data/wanphys_eval/wanphys-env/bin/python -I \
  /data/wanphys_eval/Newton_test_tools/run.py run \
  --engine wanphys --output /data/results/wanphys-run1
```

若需要直接与已采集的 Newton 数据比较，增加可选参数：

```bash
/data/wanphys_eval/wanphys-env/bin/python -I \
  /data/wanphys_eval/Newton_test_tools/run.py run \
  --engine wanphys \
  --reference-data /data/results/newton \
  --output /data/results/wanphys-run1
```

不传 `--reference-data` 仍只采集本方数据。只测六例可加 `--suite cases/regular6.json`；单例再加 `--case basic_shapes`。正式帧数、轮次、确定性和 graph 由既有清单决定。每次使用新的输出目录。

如果机构主程序只配置候选 worker，其命令为：

```text
/data/wanphys_eval/wanphys-env/bin/python -I /data/wanphys_eval/wanphys-env/run.py worker
```

主程序追加标准 `--request` 和 `--output`。Python 每次启动自动读取现场配置，不依赖登录终端中的 export；无需向系统 Python 安装 WanPhys 或依赖 pip 中碰巧存在的工具版本。

每个采集目录只保存一份 `deployment/wanphys.json`，记录相关环境变量的最终值（未设置记为 null）、现有构建记录、实际库路径及 SHA-256。构建日志只复制一次到 `deployment/build-logs/`；每轮报告记录这份配置的相对路径和哈希。不导出整个环境变量表、虚拟环境或完整运行缓存，不在性能计时段做记录和文件哈希。

这份部署记录供检测方核验和归档，公开报告可引用其哈希；它不要求把源码包内的具体构建配方发布到公共仓库。

## 5. 源码包提供方的接口

公共仓库只放部署脚本与依赖清单，不放引擎源码、资产、库或具体实现的构建配方。源码包由引擎方单独交付，`runtime.json` 位于包根目录或唯一一层顶级目录，例如：

```json
{
  "format": "sim-bench-engine-source-v1",
  "python_path": "code/WanPhys",
  "asset_path": "assets",
  "build_script": "deploy/build_native.py"
}
```

`python_path` 下有 `wanphys/__init__.py`；资产包含真实文件，不使用未解析的 Git LFS 指针。`build_script` 接收 `--source`、`--environment`、`--build`、`--cuda-home`、`--architectures`、`--jobs`、`--output-manifest`，只用已交付源码、依赖和现场编译器构建，不联网、不调用 uv。

构建脚本输出 `sim-bench-native-runtime-v1` JSON，包含 `artifacts`（每项 `path` 与 `sha256`）。兼容的 `environment` 字段仅能声明以 `_LIBRARY` 结尾的共享库定位变量，值必须指向本次已登记且哈希一致的 `.so`；普通环境变量一律拒绝。路径支持 `${SUBMISSION}`、`${BUILD}`、`${CACHE}`。`cache_files` 只允许安装这次构建登记的产物，在 `configure` 时处理一次。

配置后写出 `sim-bench-native-runtime-v2`，以 `libraries` 和 `installed_files` 记录实际库及安装结果，删除通用环境注入和启动复制指令。Python 启动时核对这些文件的哈希，不再自动修复或复制丢失的缓存文件；缺失或被改动时需重新 `configure`。具体实现和编译配方保留在源码提交包内。

## 6. 更新已经创建的候选环境

这部分仅用于采用新版无界面源码的后续部署，不应用到当天冻结的旧测试环境。已有依赖可复用，但只拉取工具不会更新虚拟环境内的启动模块。

如果旧候选环境仍安装了 Newton，先用该候选 Python 移除它：

```bash
/data/wanphys_eval/wanphys-env/bin/python -I -m pip uninstall -y newton
```

然后用**系统 Python**执行新版工具的配置脚本。它先同步环境内的管理脚本，再现场构建和配置；使用系统 Python 避免旧 `.pth` 在迁移前覆盖第三方线程设置。

```bash
python3 /data/wanphys_eval/Newton_test_tools/offline_deps/wanphys/setup.py configure \
  --env /data/wanphys_eval/wanphys-env \
  --submission /data/wanphys_eval/WanPhys_source \
  --tools-root /data/wanphys_eval/Newton_test_tools \
  --cuda-home /usr/local/cuda-12.8 \
  --jobs 2
```

升级时仅从原依赖记录中去掉 Newton 引擎一项，其他原件的版本和哈希保留。更新后的检查会拒绝含 Newton 引擎包或仍依赖其查看器的候选环境。此操作只用于 WanPhys 候选环境。

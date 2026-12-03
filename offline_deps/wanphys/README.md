# WanPhys：联网构建、迁移到断网机器、由测试 Bash 运行

本目录只有环境脚本和公开依赖清单。WanPhys 代码、资产和原生库由引擎方单独提供，不提交到本工具仓库。机构的 Newton 参考环境仍由机构提供和维护。

目标平台为 Linux x86_64，已在 Ubuntu 22.04 上验证。联网构建机应与断网机器使用相容的系统、架构。构建机需要 Python 3.10 以上和联网能力，不需要 uv；GPU 实跑需要目标机有可用的 NVIDIA 驱动。默认依赖清单使用随包 CPython 3.11.14，原生扩展使用引擎提交包提供的匹配版本。

## 1. 联网机器：一条命令建立并打包环境

克隆本仓库后进入仓库根目录。先向引擎方取得包含 `runtime.json` 的 WanPhys 提交包；以下以 `WanPhys_submission.zip` 为例：

```bash
python3 offline_deps/wanphys/setup.py build \
  --prefix ../wanphys-env \
  --submission /绝对路径/WanPhys_submission.zip \
  --pack ../wanphys-env.tar.gz
```

脚本依次完成：

1. 按 `dependencies.tsv` 下载并校验 Python、运行依赖和构建工具；已有且哈希正确的文件直接复用。
2. 在新目录创建独立虚拟环境，离线安装已校验的 wheel，不覆盖系统或其他虚拟环境。
3. 将引擎提交包及本版公共工具复制到环境内，只注册提交包的 `wanphys` Python 包。
4. 绑定本地资产、库和缓存，修正 Bash 激活脚本、Python 符号链接和命令行脚本中的固定路径。
5. 检查实际模块及依赖版本，生成迁移用的 `wanphys-env.tar.gz` 和 SHA-256 文件。

环境目录必须不存在；失败只清理此次新建目录。运行依赖包含 Warp 1.17.0、warp-nn 0.3.1、MuJoCo/MuJoCo-Warp 3.12.0、USD、NumPy、SciPy；构建依赖包括 CMake、pybind11、Ninja 和 CUDA Driver API 头文件。完整版本及原件 URL、SHA-256 见清单。参考环境使用的 Newton 不会被此脚本修改；候选环境中的官方 Newton wheel 用于现有查看器导入依赖。

引擎方已有封存的依赖原件时，可以额外指定 `--manifest 清单.tsv --downloads 原件目录 --offline`，完全使用本地校验后的输入。未提供匹配的库时，应由引擎方处理，测试人员无需编辑引擎代码或临时下载编译包。

## 2. 断网机器：解包、绑定机构工具目录、检查

复制整个 `wanphys-env.tar.gz`、其 SHA-256 文件，以及本版公共工具。不要逐个复制 `bin/` 或 `site-packages/`；解包须保留符号链接和执行权限。

下面假设环境放在 `/data/eval-envs/`，机构工具放在 `/data/Newton_test_tools/`，请按实际目录替换：

```bash
sha256sum -c wanphys-env.tar.gz.sha256
mkdir -p /data/eval-envs
tar --no-same-owner -xzf wanphys-env.tar.gz -C /data/eval-envs
python3 /data/eval-envs/wanphys-env/run.py bind --tools-root /data/Newton_test_tools
python3 /data/eval-envs/wanphys-env/run.py check --gpu
```

`bind` 将实际公共工具目录写入环境配置，后续无须在终端 export。省略绑定时使用环境内随迁移包封存的 `tools/`；机构正式测试应绑定其约定版本。`check` 打印实际 Python、引擎及工具模块路径、依赖版本和可见 GPU，并保存 `environment-check.json`。

也可以用文件管理器解包，再执行绑定和检查。先确认解包工具保留了符号链接、文件权限，且目标目录位于可执行的本地磁盘。

## 3. 测试 Bash：使用绝对解释器和工具入口

推荐测试 Bash 内明确写以下两条绝对路径，不依赖启动终端的激活状态或 export：

```bash
/data/eval-envs/wanphys-env/bin/python -I /data/Newton_test_tools/run.py \
  run --engine wanphys --output /data/results/wanphys-run1
```

这与工具原有 `run` 工作流一致，按正式清单采集 11 例、12 组。只跑常规六例可加 `--suite cases/regular6.json`；只检查接口可加 `--case basic_shapes --frames 5 --repetitions 1 --performance-frames 50 --performance-repetitions 1`。输出目录应尚不存在。

原 Bash 如果使用激活环境的写法，也支持迁移后的路径：

```bash
source /data/eval-envs/wanphys-env/bin/activate
python -I /data/Newton_test_tools/run.py run --engine wanphys --output /data/results/wanphys-run2
```

如果主评测进程使用另一解释器，其候选 worker 命令可设为：

```text
/data/eval-envs/wanphys-env/bin/python -I /data/eval-envs/wanphys-env/run.py worker
```

评测器会追加标准 `--request` 和 `--output`。这一入口先固定候选解释器、公共工具和引擎路径，再进入公共 `worker`，不会调用登录终端中碰巧找到的旧工具。

Newton 端继续用机构自己的解释器及官方 Newton，公共入口同样无需 export：

```bash
/data/reference-env/bin/python -I /data/Newton_test_tools/run.py \
  run --engine newton --output /data/results/newton-run1
```

普通 Bash 会继承已导出的变量；是否丢失通常取决于包装脚本是否清理环境、重新激活解释器或改变目录。本方案不依赖这些外部变量：候选 Python 每次启动时由 `.pth` 引导器读取环境内配置；公共 `run.py` 固定工具源码路径，worker 子进程继续使用同一解释器和绝对入口。确定性、graph、求解参数及评分公式仍由原清单、适配器和评测器决定，环境脚本不修改它们。

## 4. 引擎方提供的提交包格式

测试人员无需自己写配置，以下由引擎方随提交包提供。`runtime.json` 位于包根目录，或唯一一层顶级目录中，例如：

```json
{
  "format": "sim-bench-engine-runtime-v1",
  "python_path": "code/WanPhys",
  "asset_path": "assets",
  "environment": {},
  "cache_files": []
}
```

`python_path` 下应有 `wanphys/__init__.py`；`asset_path` 是完整的本地资产目录。运行时额外的环境键、原生库及缓存项由引擎方写在此私有提交包内，公共工具不记录具体求解实现。

`environment` 的值可用 `${SUBMISSION}`、`${CACHE}` 表示迁移后的提交包根目录及环境缓存目录；不能覆盖解释器、Python 搜索路径或工具根目录。`cache_files` 每项提供 `source`、`destination`、`sha256`，可提供 `python_tag`（如 `cp311`）：源路径相对提交包，目标路径相对环境的 `cache/`。原生库应与 Python ABI 和目标硬件匹配。提交包应包含实际库文件及资产，不应只有 Git LFS 指针。

公开脚本不会对外发布引擎代码、资产或库。生成的环境、提交包和测试输出也不应提交到本仓库。

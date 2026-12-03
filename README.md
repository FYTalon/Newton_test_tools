# Newton_test_tools

## 1. 工具说明

`newton-test run` 每次采集一个引擎。Newton 和各参评引擎分别在自己的环境运行，分别交付轨迹、计时、显存采样和运行配置。比赛方取得各端数据后可以独立核对和评分。

任务 1—3 覆盖 11 个物理场景；流固耦合的两个版本分别运行，共 12 组。下表列出[常规清单](cases/regular6.json)和[扩展清单](cases/extended.json)中的运行参数：

| 文档场景 | 场景 ID | 求解器 | world 数 | 每帧子步数 |
| --- | --- | --- | ---: | ---: |
| 1-1 基本形状 | `basic_shapes` | XPBD | 1 | 5 |
| 1-2 传送带 | `basic_conveyor` | XPBD | 1 | 10 |
| 1-3 螺母与螺栓 | `nut_bolt_hydro` | XPBD | 20 | 4 |
| 1-4 十万自由度刚体 | `basic_shapes_100k` | XPBD | 49 | 5 |
| 1-5 摆 | `basic_pendulum` | XPBD | 1 | 10 |
| 1-6 人形机器人 | `robot_g1` | MuJoCo 外部碰撞 | 4 | 6 |
| 1-7 机器狗行走 | `robot_anymal_c_walk` | MuJoCo 外部碰撞 | 1 | 4 |
| 1-8 十万自由度机器狗群组 | `anymal_c_walk_100k` | MuJoCo 外部碰撞 | 556 | 4 |
| 1-9 流体溃坝 | `implicit_mpm_dam_break` | 隐式 MPM | 1 | 2 |
| 1-10 流固耦合 V1 | `implicit_mpm_water_dam_single_box` | 隐式 MPM | 1 | 1 |
| 1-10 流固耦合 V2 | `fluid_grid_mpm_single_box` | MLS-MPM | 1 | 1 |
| 1-11 TG 涡 | `fluid_grid_taylor_green` | 自选 | 1 | 6 |

求解器实现名称、边界类型和每帧子步数以各引擎实际运行的场景清单为准。

| 场景 | 模式 | 确定性 | 场景级 graph | 每例每端默认运行 |
| --- | --- | --- | --- | --- |
| 常规六例 | 精度 | 开 | 关 | 500 帧，1 次 |
| 常规六例 | 性能 | 关 | 开 | 预热 5 帧后计时 500 帧，3 次 |
| 十万自由度刚体 | 精度 | 关 | 关 | 500 帧，3 次，各端指标取均值 |
| 十万自由度机器狗群组 | 精度 | 关 | 关 | 500 帧，3 次，各端指标取均值 |
| 两个十万自由度场景 | 性能 | 关 | 开 | 预热 5 帧后计时 500 帧，3 次 |
| 纯溃坝 | 精度 / 性能 | 关 | 关 | 精度 600 帧，1 次；性能预热 5 帧后计时 600 帧，3 次 |
| 流固耦合 V1、V2 | 精度 | 开 | 关 | 各 600 帧，1 次 |
| 流固耦合 V1、V2 | 性能 | 关 | 关 | 各预热 5 帧后计时 600 帧，3 次 |
| TG 涡 | 精度 / 性能 | 关 | 关 | 精度运行 1 次；性能预热 5 帧后计时，独立运行 3 次；帧数见场景清单 |

精度按完整轨迹计算碰撞形状对误差 `x_C`、动力学响应误差 `x_D` 和运动学误差 `x_K`，总误差 `x` 取三项的最大值。`x_K` 包含质心位置、姿态测地角、质心线速度和角速度。位置及速度使用清单的 `kinematic_scales`，姿态使用测地角除以 π。可用 `--repetitions` 单独诊断重复性。[计算口径](docs/adapter.md#精度数据)

性能在同一张 GPU 上顺序运行，每 5 帧同步一次。运行器用 NVML 每 10 ms 采样进程显存，汇总正式计时窗口内的驻留显存。FPS 为三轮总帧数除以总耗时，进程显存取三轮峰值的算术平均。两个比值分别用参评端结果除以参考端结果。

[扩展清单](cases/extended.json)含两个十万自由度场景、纯溃坝、流固耦合及 TG 涡。流固耦合的两种实现各跑一组，共用 Newton 隐式 MPM 的参考轨迹与性能记录。常规和扩展合计 11 个场景、12 组测试。

[任务 1—3 评分标准](docs/scoring.md)给出指标、计算公式与分值。Newton 场景脚本及资产位于 [场景包](examples/newton-scenes.zip)，解压后可查看和运行。

## 2. 在 Newton 环境采集参考数据

进入本版本的工具根目录，在已装好 Newton 1.6.0、封存场景和评测器依赖的环境中逐行执行。以下命令使用当前环境的 Python，直接加载本目录下的评测器源码。Newton 环境和场景的准备见[参考适配器说明](adapters/newton/README.md)。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m newton_test_tools run --suite cases/regular6.json \
  --reference "python -m newton_test_tools worker --adapter adapters/newton/adapter.py" \
  --output runs/newton/regular
python -m newton_test_tools verify runs/newton/regular

python -m newton_test_tools run --suite cases/extended.json \
  --reference "python -m newton_test_tools worker --adapter adapters/newton/adapter.py" \
  --output runs/newton/extended
python -m newton_test_tools verify runs/newton/extended

tar -czf newton-data.tar.gz -C runs newton
```

Newton 的扩展清单采集两项十万自由度、溃坝和流固耦合。流固耦合 V1 和 V2 共用一次参考场景配置，运行次数遵循清单。TG 涡采用随工具分发的公开谱参考。

## 3. 写适配器（adapter）

参评双方都应公开实际用于测试的适配器源码、场景运行参数和标识映射，便于按同一套实现复验。每个引擎的适配器放在 `adapters/<引擎名>/`。现有入口：[Newton](adapters/newton/adapter.py) · [WanPhys](adapters/wanphys/adapter.py) · [NovaPhy](adapters/novaphy/adapter.py)。

Python 适配器实现 `prepare_trial(request, *, output)`，进入上下文时初始化场景并交出一个 `Trial`，退出时释放资源。可复制模板并接入自己的场景工厂。工具的 `worker` 读取请求、导入适配器并运行 `Trial`。[Python 适配器模板](adapters/example/adapter.py)

用请求里的 `case.id` 选择已有 example，按 `case` 读取求解器和物理配置。在构造场景前应用 `protocol.deterministic` 和 `protocol.graph`，并按 `gpu_devices` 选择设备。精度模式下，适配器根据自身场景和公开的名称映射生成稳定的 `(world, name)` 标识。

| `Trial` 字段 | 提供的能力 |
| --- | --- |
| `engine`、`runtime` | 引擎显示名，以及实际帧间隔、设备 UUID、求解器、场景规模和两个开关。 |
| `step()` | 推进完整一帧及全部物理子步。 |
| `synchronize()` | 等待 GPU 完成仿真。 |
| `read_initial()` | 精度模式下提供模型、形状表、第 0 帧状态和速度约定。 |
| `observe()` | 精度模式下返回帧末的 `(bodies, contact_pairs)`。 |

精度由工具记录第 0 帧，再逐帧采集刚体状态和有效形状对。性能由工具预热、计时和生成报告，计时段调用步进和同步。其他语言可提供自己的可执行入口，接收 `--request` 和 `--output`，按协议写 `report.json` 和精度模式的 `trajectory.json`。模型、接触、计时及输出字段见[适配器协议](docs/adapter.md)。

## 4. 接入自己的引擎测试

在另一台机器或另一个终端进入同一版本的工具根目录，激活已经能运行本方引擎的环境。以下是 NovaPhy 的完整采集命令，所有输入来自本方环境和随工具发布的场景文件。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m newton_test_tools run --suite cases/regular6.json \
  --candidate "python -m newton_test_tools worker --adapter adapters/novaphy/adapter.py" \
  --output runs/novaphy/regular
python -m newton_test_tools verify runs/novaphy/regular

python -m newton_test_tools run --suite cases/novaphy_extended.json \
  --candidate "python -m newton_test_tools worker --adapter adapters/novaphy/adapter.py" \
  --output runs/novaphy/extended
python -m newton_test_tools verify runs/novaphy/extended

tar -czf novaphy-data.tar.gz -C runs novaphy
```

### WanPhys 独立采集

在 WanPhys 环境中进入本工具根目录，运行常规和扩展清单。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m newton_test_tools run --suite cases/regular6.json \
  --candidate "python -m newton_test_tools worker --adapter adapters/wanphys/adapter.py" \
  --output runs/wanphys/regular
python -m newton_test_tools verify runs/wanphys/regular

python -m newton_test_tools run --suite cases/extended.json \
  --candidate "python -m newton_test_tools worker --adapter adapters/wanphys/adapter.py" \
  --output runs/wanphys/extended
python -m newton_test_tools verify runs/wanphys/extended

tar -czf wanphys-data.tar.gz -C runs wanphys
```

正式运行使用清单规定的步长、帧数和轮次。单独运行某项时加 `--case 场景ID` 并指定一个新输出目录。只检查接入时可附加 `--frames 5 --repetitions 1 --performance-frames 150 --performance-repetitions 1`。多卡机器可将 `CUDA_VISIBLE_DEVICES` 设为目标 GPU 的 UUID，并在 `run` 命令中传 `--gpu "$CUDA_VISIBLE_DEVICES"`。各端应使用约定的同型号设备和设置。

### 交付哪些文件

每端可直接交付上面对应的压缩包。每个采集目录内的文件如下。

| 文件 | 内容 |
| --- | --- |
| `run.json` | 引擎角色、启动命令、GPU、场景清单、实际使用的模式和覆盖参数 |
| `hashes.json` | 成功完成采集后生成的逐文件 SHA-256 清单。解包后可再次运行 `verify` |
| `cases/<场景>/<模式>/<角色>/` | 各轮的 `request.json`、`worker.log` 和 `report.json`。精度轮或多轮性能使用 `run-N/` 子目录 |
| `trajectory.json` | 常规刚体模型、形状标识、初态、逐帧轨迹和接触对 |
| `model.npz`、`samples/*.npz` | 扩展场景模型及按清单采集的帧或物理子步。TG 涡精度目录另含固定谱文件 |
| `gpu-memory.json` | 每轮性能的 NVML 进程显存采样、计时窗口及峰值。计时帧数和实际耗时在同轮的 `report.json` |

`run` 在终端显示进度和目录。每一端完成后即可独立校验和打包。比赛方取得两份数据后，可用 `compare` 对常规刚体的两份 `trajectory.json` 作离线比较。

### 扩展场景采样与指标口径

| 场景 ID | 正式精度采集 | 比赛方可核算的指标 |
| --- | --- | --- |
| `basic_shapes_100k` | 500 帧 × 5 子步，3 次 | 全程最大归一化总线动量变化和机械能偏差、实际穿透点平均深度、负法向力峰值及自由度；各端三次指标取均值后计算比值 |
| `anymal_c_walk_100k` | 500 帧 × 4 子步，3 次 | 同样四项全程指标，各端三次指标取均值后计算比值 |
| `implicit_mpm_dam_break` | 初态及 600 帧，1 次 | `x_F` 取逐粒子、逐帧的位置与线速度归一化 L2 误差最大值 |
| `implicit_mpm_water_dam_single_box` | 600 帧，1 次 | 共同有效格的底面平均压强累计归一化误差，以及立方体质心有效帧平均相对误差 |
| `fluid_grid_mpm_single_box` | 600 帧，1 次 | 相对初始 CIC 有效体积的逐帧有符号损失均值 |
| `fluid_grid_taylor_green` | 推进至规定终点，按无量纲间隔 0.01 选择最近帧采样，1 次 | 动能和耗散率相对 L2 误差，再对两者等权平均 |

扩展套件默认每组性能测三次，十万自由度场景每次计时 500 帧，溃坝和流固耦合计时 600 帧，TG 涡按场景清单计时。性能采用同步墙钟计时。十万自由度场景关闭确定性，精度关闭 graph，性能开启 graph。

两个十万自由度场景精度运行三次，各端指标取均值后计算比值；其余场景精度运行一次。纯溃坝和 TG 涡关闭确定性；流固耦合开启确定性。性能关闭确定性，从初态启动三次独立计时试次；逐帧读取和落盘在精度试次内完成。流固耦合两种实现共用 Newton 参考，各版本分别汇总三次 FPS 和三次峰值显存，再对两个版本的汇总值取算术平均，与 Newton 比较。TG 涡可单独运行，FPS 比与显存比分母分别为 30 FPS 和 6144 MiB。

在 `cases/extended.json` 的纯溃坝条目中，可分别设置 `particle_error_scales.position_m` 和 `particle_error_scales.linear_velocity_mps`。省略时，两项分别按 m 和 m/s 取场景最短边对应的数值，当前为 1。每个引擎的采集目录保留完整精度轨迹和每次性能测量。粒子有显式 ID 时按 ID 对齐。两端均无 ID 时，仅在案例显式配置 implicit_particle_row_ids 后按行比较。扩展精度数据格式见[适配器协议](docs/adapter.md#扩展场景采集)。

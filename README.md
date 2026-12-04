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
| 1-11 TG 涡 | `fluid_grid_taylor_green` | 自选 | 1 | 3 |

上表采用常规清单与 WanPhys 的扩展清单。NovaPhy 的扩展参数单独保存在 [novaphy_extended.json](cases/novaphy_extended.json)。求解器实现名称、边界类型和每帧子步数以各引擎实际运行的场景清单为准。

WanPhys 的 TG 涡每帧推进 `0.005`（`1/200`），每帧 3 子步，单子步仍为 `1/600`；精度与性能各运行 4000 帧，覆盖无量纲时间 `0..20`。精度采样间隔固定为 `0.01`，与仿真帧间隔分开配置。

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
| WanPhys TG 涡 | 精度 / 性能 | 关 | 关 | 精度 4000 帧、1 次；性能预热 5 帧后计时 4000 帧、3 次 |

精度按完整轨迹计算碰撞形状对误差 `x_C`、动力学响应误差 `x_D` 和运动学误差 `x_K`，总误差 `x` 取三项的最大值。`x_K` 包含质心位置、姿态测地角、质心线速度和角速度。位置及速度使用清单的 `kinematic_scales`，姿态使用测地角除以 π。可用 `--repetitions` 单独诊断重复性。[计算口径](docs/adapter.md#精度数据)

性能在同一张 GPU 上顺序运行，每 5 帧同步一次。运行器用 NVML 每 10 ms 采样进程显存，汇总正式计时窗口内的驻留显存。FPS 为三轮总帧数除以总耗时，进程显存取三轮峰值的算术平均。两个比值分别用参评端结果除以参考端结果。

[扩展清单](cases/extended.json)含两个十万自由度场景、纯溃坝、流固耦合及 TG 涡。流固耦合的两种实现各跑一组，共用 Newton 隐式 MPM 的参考轨迹与性能记录。常规和扩展合计 11 个场景、12 组测试。

[任务 1—3 评分标准](docs/scoring.md)给出指标、计算公式与分值。Newton 场景脚本及资产位于 [场景包](examples/newton-scenes.zip)，解压后可查看和运行。

两方的离线环境分别放在 `offline_deps/novaphy/` 和 `offline_deps/wanphys/`，从对应操作说明开始准备。[离线环境准备](offline_deps/README.md)

WanPhys 候选端使用[环境迁移、现场编译及测试 Bash 接入说明](offline_deps/wanphys/README.md)。联网阶段只准备可迁移的依赖环境；源码和资产单独交付，到断网机器后运行配置脚本现场编译并绑定路径，不依赖登录终端的 export。

该目录默认构建一份任务 1–6 共用的 WanPhys 环境，已包含 GAUGE 指标依赖；不另建 task456 环境。场景、原版指标脚本和监测源码由引擎方单独交付，机构 Newton 参考环境保持独立。

WanPhys 的新版离线环境配置后，可以激活一次，再用短命令运行和校验：

```bash
source /data/wanphys_eval/wanphys-env/bin/activate
newton-test run --engine wanphys --output /data/results/wanphys-run1
newton-test verify /data/results/wanphys-run1
deactivate
```

`newton-test` 使用该环境和配置时绑定的本仓库入口，执行流程与 `python run.py` 相同。单清单短测及旧环境用法见[激活环境说明](offline_deps/wanphys/README.md#激活环境后用短命令)。

本仓库也提供绝对路径入口 `python /工具路径/run.py ...`，支持 `-I`，固定当前工具源码和子进程入口，避免调用到 pip 中的旧版。先激活正确的引擎环境，或直接指定该环境的 Python 绝对路径。

## 2. 在 Newton 环境采集参考数据

激活现场 Newton 1.6.0 环境，进入评测器仓库根目录，执行：

```bash
python run.py run --engine newton
```

同一条命令依次采集三个任务，原始数据位于 `runs/newton/task1/`、`task2/` 和 `task3/`。参考适配器在每轮初始化时自动展开随仓库发布的场景脚本、资产和辅助模块。1-3 精度轮的 Newton 核心配置见[参考适配器说明](adapters/newton/README.md#20-world-hydro-的确定性参考)。

新版 Newton adapter 会在 nut_bolt_hydro 的确定性试验进程内配置参考体素容量和配套排序键，支持只读的官方 Newton 安装；无需手改 Newton 源文件。实际配置与是否发生运行时替换写入该轮报告。旧版适配器报容量与排序键检查错误时的临时处理也见上述说明。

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

进入同一版评测器仓库根目录，在 NovaPhy 环境运行：

```bash
python run.py run --engine novaphy
```

### WanPhys 独立采集

在 WanPhys 环境从评测器仓库根目录运行：

```bash
python run.py run --engine wanphys
```

每端的默认结果根目录是 `runs/<引擎名>/`，可用 `--output` 指定本次结果的位置。打开任务文件夹即可看到各场景，例如结果根目录下的 `task1/basic_shapes/accuracy/`。完整提交时保留整个结果根目录，各任务的 `run.json` 和 `hashes.json` 可用于复核。

| 任务目录 | 大纲场景 | 对应内容 |
| --- | --- | --- |
| `task1/` | 1-1、1-2、1-3、1-5、1-6、1-7 | 基本形状、传送带、螺母与螺栓、摆、人形机器人、机器狗 |
| `task2/` | 1-4、1-8 | 十万自由度刚体与机器狗群组 |
| `task3/` | 1-9、1-10、1-11 | 溃坝、流固耦合、TG 涡。参评端的 1-10 有两个实现场景目录 |

`verify` 接受本批次的结果根目录，也可指定其中的一个任务目录，如 `task2/`。`--case` 只生成所选场景所属的任务。显式传入 `--suite` 时仍然生成单个采集目录，场景在其 `cases/` 下。自定义 worker 可用 `--reference` 或 `--candidate` 搭配 `--suite` 和 `--output`。

### 查看本方引擎的 FPS 和显存

每个场景完成最后一轮性能测试时，工具会在 `performance/candidate/report.md` 写入该场景的单端汇总。文件与 `run-1/`、`run-2/`、`run-3/` 同级，只执行一轮时也会生成。参考端的对应位置为 `performance/reference/report.md`。如采集命令使用 `--output runs/candidate`，可在仓库根目录查看基本形状场景的报告。

```bash
cat runs/candidate/task1/basic_shapes/performance/candidate/report.md
```

汇总 FPS 为各轮总计时帧数除以总耗时。平均峰值显存取各轮正式计时窗口的进程显存峰值均值，单位为 MiB。若任一轮缺少窗口内的显存采样，该轮及汇总行的显存列显示 `—`。这些数值可从本端独立读取。

### 使用已采集的 Newton 数据直接生成比较报告

正式流程为：先独立采集 Newton，交第三方封存；两家分别采集本方引擎，并共用这份 Newton 数据；最后由第三方统一算分。

如需采集结束后直接生成比较报告，可增加可选参数 `--reference-data`，指定 Newton 数据根目录：

```bash
python run.py run --engine wanphys --reference-data /data/reference/newton --output runs/wanphys
```

另一方同样在自己的环境运行，例如：

```bash
python run.py run --engine novaphy --reference-data /data/reference/newton --output runs/novaphy
```

参考数据可以是任务根目录、旧版的 `regular/`（或 `regular6/`）与 `extended/` 根目录，或一个含 `run.json` 的采集目录。以下命令只测基本形状。

```bash
python run.py run --engine wanphys \
  --suite cases/regular6.json --case basic_shapes \
  --reference-data /data/reference/newton/task1 \
  --output runs/wanphys-basic-shapes
```

工具先校验参考数据、场景和测试协议，再运行本方引擎。采集结束后复用既有计算函数，生成含精度、FPS 比和显存比的 `report.json`、`report.md`，可直接交给现有评分器读取。计算过程不启动 Newton，也不复制或修改其原始数据。TG 涡继续使用自身的谱参考和固定性能基准。

不加 `--reference-data` 时，保持原有的单端采集行为。该参数仅用于参赛引擎；只测精度或性能时，参考数据必须包含对应模式，帧数、轮次、确定性和 graph 等协议必须匹配。短测须两端使用相同的短测参数。

`verify` 同时支持复验原始采样和重新计算上述比较报告；重新计算需要 Newton 原数据仍可访问。报告记录参考目录相对本方采集目录的位置及其文件清单哈希，整体迁移时保留目录间的相对关系。封存操作由第三方负责。

### 两边都采完后再比较

Newton 与参评引擎都已独立采集完时，用 `compare-runs` 读取两份数据，不需要重新启动任一引擎。已激活新版离线环境时可直接运行：

```bash
newton-test compare-runs \
  --reference /data/results/newton \
  --candidate /data/results/wanphys \
  --output /data/results/comparison-run1
```

也可从工具仓库根目录使用 `python -I run.py compare-runs`，参数完全相同。输入支持任务根目录、旧版采集根目录和含 `run.json` 的单个采集目录。工具按参评端实际保存的清单匹配参考配置、帧数、轮次和采样模式，并校验两端文件哈希。

输出沿用既有计算方法：常规场景的 `x_C`、`x_D`、`x_K`，扩展场景对应的精度指标，FPS、FPS 比值、显存峰值及显存比值。TGV 仍使用谱参考。输出为新的 `report.json`、`report.md`、`run.json` 和 `hashes.json`。比较整个根目录时，报告使用参评端已有的分组名，如 `task1/`、`task2/`、`task3/`。两份原始数据不复制、不修改。

可复验生成的比较报告，例如：

```bash
newton-test verify /data/results/comparison-run1
```

单个采集目录的比较则直接对指定输出目录执行 `verify`。比较报告通过相对路径引用两份输入，复验时需要保留原始数据及目录间的相对关系。只有精度或性能的数据也可比较对应项目；参考数据必须包含参评端所需的全部场景和模式。输出目录必须是新目录，并位于两份输入之外。

`verify DIR` 不需要 `--engine`、`--reference` 或 `--candidate`。兼容旧环境转发入口误加的 `run verify DIR`，效果与直接 `verify DIR` 相同，不进入仿真运行模式。

十万自由度物理指标的报告同时列出参评端与 Newton 的实际值、多次试验均值及计分状态。Newton 分量不大于 `0.001` 时按现有规则排除，比值列显示 `—`，实际穿透深度和负法向力仍显示测得值；真实零值与数据缺失分别标注。旧采集数据可用上述 `compare-runs` 生成新的报告，无需重新仿真。

正式运行使用清单规定的步长、帧数和轮次。单独运行某项时加 `--case 场景ID` 并指定一个新输出目录。只检查接入时可附加 `--frames 5 --repetitions 1 --performance-frames 150 --performance-repetitions 1`。多卡机器可将 `CUDA_VISIBLE_DEVICES` 设为目标 GPU 的 UUID，并在 `run` 命令中传 `--gpu "$CUDA_VISIBLE_DEVICES"`。各端应使用约定的同型号设备和设置。

### 交付哪些文件

每端交付本方结果目录。每个采集目录内的文件如下。

| 文件 | 内容 |
| --- | --- |
| `run.json` | 引擎角色、启动命令、GPU、场景清单、实际使用的模式和覆盖参数 |
| `hashes.json` | 成功完成采集后生成的逐文件 SHA-256 清单。解包后可再次运行 `verify` |
| `report.json`、`report.md` | 指定 `--reference-data` 时生成的双方比较指标及可读汇总，供第三方评分器使用 |
| `<场景>/<模式>/<角色>/`（显式单清单为 `cases/<场景>/<模式>/<角色>/`） | 各轮的 `request.json`、`worker.log` 和 `report.json`。精度轮或多轮性能使用 `run-N/` 子目录 |
| `trajectory.json` | 常规刚体模型、形状标识、初态、逐帧轨迹和接触对 |
| `model.npz`、`samples/*.npz` | 扩展场景模型及按清单采集的帧或物理子步。TG 涡精度目录另含固定谱文件 |
| `gpu-memory.json` | 每轮性能的 NVML 进程显存采样、计时窗口及峰值。计时帧数和实际耗时在同轮的 `report.json` |

`run` 在终端显示进度和目录。每一端完成后即可独立校验和打包。比赛方取得两份数据后，用 `compare-runs` 汇总精度、FPS 和显存比值；原有 `compare` 仍用于常规刚体两份 `trajectory.json` 的单独精度比较。

### 扩展场景采样与指标口径

| 场景 ID | 正式精度采集 | 比赛方可核算的指标 |
| --- | --- | --- |
| `basic_shapes_100k` | 500 帧 × 5 子步，3 次 | 全程最大归一化总线动量变化和机械能偏差、实际穿透点平均深度、负法向力峰值及自由度；各端三次指标取均值后计算比值 |
| `anymal_c_walk_100k` | 500 帧 × 4 子步，3 次 | 同样四项全程指标，各端三次指标取均值后计算比值 |
| `implicit_mpm_dam_break` | 初态及 600 帧，1 次 | `x_F` 取逐粒子、逐帧的位置与线速度归一化 L2 误差最大值 |
| `implicit_mpm_water_dam_single_box` | 600 帧，1 次 | 共同有效格的底面平均压强累计归一化误差，以及立方体质心有效帧平均相对误差 |
| `fluid_grid_mpm_single_box` | 600 帧，1 次 | 相对初始 CIC 有效体积的逐帧有符号损失均值 |
| `fluid_grid_taylor_green` | WanPhys 运行 4000 帧至 t*=20，每帧 0.005、3 子步；按无量纲间隔 0.01 采样，1 次 | 动能和耗散率相对 L2 误差，再对两者等权平均 |

扩展套件默认每组性能测三次，十万自由度场景每次计时 500 帧，溃坝和流固耦合计时 600 帧，TG 涡按场景清单计时。性能采用同步墙钟计时。十万自由度场景关闭确定性，精度关闭 graph，性能开启 graph。

两个十万自由度场景精度运行三次，各端指标取均值后计算比值；其余场景精度运行一次。纯溃坝和 TG 涡关闭确定性；流固耦合开启确定性。性能关闭确定性，从初态启动三次独立计时试次；逐帧读取和落盘在精度试次内完成。流固耦合两种实现共用 Newton 参考，各版本分别汇总三次 FPS 和三次峰值显存，再对两个版本的汇总值取算术平均，与 Newton 比较。TG 涡可单独运行，FPS 比与显存比分母分别为 30 FPS 和 6144 MiB。

在 `cases/extended.json` 的纯溃坝条目中，可分别设置 `particle_error_scales.position_m` 和 `particle_error_scales.linear_velocity_mps`。省略时，两项分别按 m 和 m/s 取场景最短边对应的数值，当前为 1。每个引擎的采集目录保留完整精度轨迹和每次性能测量。粒子有显式 ID 时按 ID 对齐。两端均无 ID 时，仅在案例显式配置 implicit_particle_row_ids 后按行比较。扩展精度数据格式见[适配器协议](docs/adapter.md#扩展场景采集)。

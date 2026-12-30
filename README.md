# H1 照护床掀被与回盖

**[新对话从交接说明开始](HANDOFF.md)**　[研究总计划](docs/h1/PLAN.md)　[Word 版](docs/h1/PLAN.docx)　[M9.4 执行提示词](docs/h1/M9.4_Codex.txt)

2026 年 12 月 30 日更新。[M9.3 双视角实验](m9_rgbd/RESULTS.md)已发布。旧版依靠顶点绑定，四组共 80 回合里没有完整通过掀盖任务。下一步 M9.4 用仿真真值验证无绑定摩擦夹持，首抓和重抓均要求实际夹入至少 10 mm。下方保留各阶段的历史记录。

---

# SILR × EnJade · M8 单帧 RGB 重建被面与 H1 动作误差

[**二次闭合示范**](./m8/evidence/media/demo.mp4)　·　[**盖回成功**](./m8/evidence/media/ab02-b.mp4)　·　[二次夹空](./m8/evidence/media/ab03-b.mp4)　·　[无可用被边](./m8/evidence/media/ab04-c.mp4)　·　[最差回合](./m8/evidence/media/ab02-a.mp4)

[**M8 完整报告**](./m8/README.md)　·　[12 次重抓放大图](./m8/evidence/figures/contacts.jpg)　·　[两处覆盖误判](./m8/evidence/figures/decisions.png)　·　[单图推理](./m8/INFERENCE.md)　·　[复跑与审核](./m8/REPRODUCE.md)

M8 用一帧 Kinect V2 顶视 RGB 恢复全部 1,891 个材料点。6 个仿真初态、18 个回合中，全被面平均误差从固定模板的 **55.23 mm** 降至 **5.84 mm**。二次闭合时，原动作瞄准的被边中点平均偏 **21.66 mm**。冻结 M7 网络，只更换被面输入，掀开与盖回的单步位移分别平均偏 **0.109 mm** 和 **0.734 mm**。这些是临时标定下的离线比较，视频保留原 M7 执行轨迹。

[![教师示范第二次闭合的同刻原图、网格对照、侧视和误差图](./m8/evidence/media/demo-4175.jpg)](./m8/README.md)

下载 [M8 离线审核包](https://github.com/perfect668/first-step/raw/refs/heads/main/M8_review.zip)，解压并打开 `m8/evidence/index.html`。可旋转网格、检查材料编号、逐步查看手的位移方向，并定位到视频对应时刻。解压根目录运行 `python -B m8/verify8.py` 可复算指标。

---

# SILR × EnJade · M7 H1 动作网络、MPPI 与双相机

[**双相机四格视频**](./m7/evidence/media/rgbd.mp4)　·　[**三组同步对照**](./m7/evidence/media/ab02.mp4)　·　[失败慢放](./m7/evidence/media/failures.mp4)　·　[全部 18 轮数据](./m7/evidence/results.csv)

[**M7 完整报告**](./m7/README.md)　·　[模型与在线纠偏](./m7/TRAINING.md)　·　[夹爪实际夹入深度](./m7/GRIP.md)　·　[双机数据与换标定](./m7/CAMERAS.md)　·　[复跑与独立核验](./m7/REPRODUCE.md)

6 个新初态全部可配对，原版规则通过 **1/6**，网络直跑 **2/6**，同一网络加入 MPPI 后 **1/6**。在线纠偏使验证通过数从 1/4 增至 3/4。去掉显式被面输入后为 2/4，样本不足以确认被面输入带来稳定收益。双机已采集 92,042 个控制时刻，四路无缺帧。相机没有参与控制，光学和安装参数待实测。

[![六组 H1 掀被与盖回对照](./m7/evidence/comparison.png)](./m7/README.md)

下载 [M7 离线审核包](https://github.com/perfect668/first-step/raw/refs/heads/main/M7_review.zip)，解压后打开 `m7/evidence/index.html`。在本地网页可按物理步定位画面，查看闭合剖面、碰撞时段和 24 Hz 控制回放。要复算数值，可另将[训练记录](https://github.com/perfect668/first-step/raw/refs/heads/main/M7_records.zip)与[正式轨迹摘要](https://github.com/perfect668/first-step/raw/refs/heads/main/M7_traces.zip)解压至同一目录，再运行 `python -B m7/verify7.py`。

---

# SILR × EnJade · M6 H1 掀被与盖回对照

[**标准场景同步视频**](./m6/evidence/media/standard.mp4)　·　[−10 mm 完整抓放](./m6/evidence/media/minus10.mp4)　·　[−20 mm](./m6/evidence/media/minus20.mp4)　·　[+10 mm](./m6/evidence/media/plus10.mp4)　·　[+20 mm 初态超时](./m6/evidence/media/plus20_timeout.png)

[**M6 报告和复跑命令**](./m6/README.md)　·　[配对结果](./m6/evidence/pairs.csv)　·　[松爪前分路](./m6/evidence/branches.csv)　·　[首轮复查记录](./m6/initial/README.md)　·　[下载 M6 审核包](https://github.com/perfect668/first-step/raw/refs/heads/main/M6_review.zip)

M6 比较原版 M5 与只修正抓持平移的规则引导 MPPI。4 对能启动的场景中，A 通过 3 对，B 通过 1 对。−10 mm 的右小腿掀开后覆盖率从 18.19% 降到 12.16%，右大腿误露从 5.90% 降到 4.81%，两组盖回后都是 100%。其余三对没有同时改善掀开和盖回。B 的决策中位数为 1,001.52 ms，超过每步 41.7 ms 的预算。

[![标准场景。M5 完成盖回，MPPI 二次夹空](./m6/evidence/media/standard_stages.png)](./m6/evidence/media/standard.mp4)

解压审核包，打开 `m6/evidence/index.html` 可离线逐帧核对夹爪、覆盖和误露，或在解压目录运行 `python -B m6/verify6.py` 检查数据。首轮发现副本复位不完整，用相同控制参数修复重跑。两轮结果和失败记录分开保留。

---

# SILR × EnJade · M5 珞石 H1 右臂掀被与盖回

**[完整连续视频 · 31.6 秒](./m5/evidence/media/main.mp4)**　·　[抓空](./m5/evidence/media/miss.mp4)　·　[短提放](./m5/evidence/media/short.mp4)　·　[三组结果](./m5/evidence/results.csv)　·　[实验说明和复跑命令](./m5/README.md)　·　[下载 M5 审核包](https://github.com/perfect668/first-step/raw/refs/heads/main/M5_review.zip)

[![右小腿的初始、掀开和盖回状态](./m5/evidence/media/compare.png)](./m5/evidence/media/main.mp4)

标准场景两次夹取均有效，松爪撤手后右小腿覆盖率从 100.00% 降至 9.03%，再恢复到 100.00%。最大非目标误露为右大腿 5.87%。第二次抓点来自掀开后实际外露的被边。−20 mm 开发检查通过，[+20 mm 初态超时](./m5/evidence/media/timeout.png)。仿真采用局部几何夹持，盖回后仍有局部架空。解压审核包后打开 `m5/evidence/index.html` 可离线定位视频事件和检查逐区数据。

---

# SILR × EnJade · M4 珞石 H1 床边铺被仿真

**[主场景同步视频](./m4/evidence/media/settle.mp4)**　·　**[假人碰撞开关对照](./m4/evidence/media/support.mp4)**　·　[灰白格病号服](./m4/evidence/media/gown.png)　·　[右臂预抓位](./m4/evidence/media/reach.png)　·　[结果和复跑命令](./m4/README.md)　·　[下载 M4 审核包](https://github.com/perfect668/first-step/raw/refs/heads/main/M4_review.zip)

[![1.80 米被子从空中落到颈部，床尾最低点低于垫面约 13.9 厘米](./m4/evidence/media/S0.png)](./m4/evidence/media/settle.mp4)

沿用 CareSpace 的 XYY.00 床、仰卧假人和 H1。被子在重力和接触下落稳，近侧小腿投影覆盖 100%，面部露出。三次独立重建得到相同的 S0。右臂在 7 个被边点上方通过静态预抓位检查。实际抓取留待 M5。

---

# SILR × EnJade · M3 规则引导的 MPPI 对角折叠

**[正常折叠同步视频](./m3/evidence/media/normal.mp4)**　·　**[推移 6 cm 同步视频](./m3/evidence/media/push.mp4)**　·　[结果、分析和复跑命令](./m3/README.md)　·　[20 回合明细](./m3/evidence/results.csv)　·　[下载 M3 审核包](https://github.com/perfect668/first-step/raw/refs/heads/main/M3_review.zip)

[![左侧为 M2，右侧为规则加 MPPI。四个红点受到横向推移](./m3/evidence/media/push_190.png)](./m3/evidence/media/push.mp4)

在五种开发摆法上，规则组正常和受扰各成功 5 次，加入 MPPI 后分别成功 4 次和 3 次。七对共同落稳的回合中，MPPI 的整布误差均更大，中位决策耗时增加约 172 至 174 ms。本轮只测 H1 右臂仿真。

---

# SILR × EnJade · M2 珞石 H1 单臂对角折叠

**[完整折叠视频](./m2/evidence/standard/fold.mp4)**　·　[五组回放、结果与复跑说明](./m2/README.md)　·　[整布错位图](./m2/evidence/alignment.png)　·　[下载 M2 审核包](https://github.com/perfect668/first-step/raw/refs/heads/main/M2_review.zip)

[![标准摆法松开并撤手后，两角相距 0.627 cm](./m2/evidence/standard/fold_795.png)](./m2/evidence/standard/fold.mp4)

H1 右臂使用相同规则在五种开发摆法下从空爪完成折叠。五组松爪落稳后的角距均小于 2 cm，布边仍有局部错位。规则直接读取仿真布点，尚未加入 MPPI 或视觉。

---

# SILR × EnJade · M1 珞石 H1 四路并行推演

**[先看四格同步视频](./m1/evidence/four_worlds.mp4)**　·　[H1 抓取全景](./m1/evidence/H1.mp4)　·　[结果、代码与复跑说明](./m1/README.md)　·　[下载 M1 审核包](https://github.com/perfect668/first-step/raw/refs/heads/main/M1_review.zip)

[![两路保持、持布左移和立即松开](./m1/evidence/low_25.png)](./m1/evidence/four_worlds.mp4)

H1 右臂将方巾一角抬高 5 cm 和 8 cm 后，分别将当时的布形同步给四个 EnJade 副本。两路保持的逐点偏差为零，左移带动 A 角移动 5 cm，松开后 A 角回到桌面附近。换位复测通过，推演前后原场景状态一致。仅验证仿真推演。

---

# SILR × EnJade · M0 官方 Franka 首折

**平台验收通过。** 在一张 NVIDIA L40 上，按 B=1、4、8 的顺序运行官方单臂首折，然后用新进程复跑 B=1。14 条轨迹均完成 600 步，通过官方搬运检查，全部数组有限。该实验使用固定初态和同一控制器，只检验官方基线能否运行、回放、复跑和并行。没有评估 SILR 折叠精度、MPPI、视觉策略或真机。

[下载 M0_review.zip](https://github.com/perfect668/first-step/raw/refs/heads/main/M0_review.zip) · [查看夹爪特写视频](./evidence/first_fold.mp4) · [原始汇总](./evidence/summary.json) · [环境](./evidence/environment.txt) · [复核记录](./evidence/verify.txt)

![从单环境实测轨迹回放的初始、夹紧、抬起、搬运、松爪及末帧](./evidence/first_fold.png)

## 实测结果

2026-12-25 UTC · EnJade [8d4b3c3](https://github.com/HaizhouZ/enjade/tree/8d4b3c334b4d2cdac0c2012a9de39143db673485) · 37 cm × 37 cm 方布 · 41 × 41 顶点 · 120 Hz · 每个环境 5 秒仿真。各行首列链接到上游原样写出的 `report.json`。

| 运行 | 退出码 | completed / error | 搬运通过 / B | 有限轨迹 | wall_s | 墙钟环境步/s | GPU 环境步/s | 整卡采样峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [B=1](./evidence/fold1/report.json) | 0 | 600 / 0 | 1 / 1 | 1 | 1.8126 | 331.02 | 431.41 | 1,377.94 |
| [B=4](./evidence/fold4/report.json) | 0 | 600 / 0 | 4 / 4 | 4 | 2.3514 | 1,020.68 | 1,371.65 | 1,893.94 |
| [B=8](./evidence/fold8/report.json) | 0 | 600 / 0 | 8 / 8 | 8 | 3.0404 | 1,578.74 | 2,144.46 | 2,597.94 |
| [B=1 复跑](./evidence/repeat1/report.json) | 0 | 600 / 0 | 1 / 1 | 1 | 1.7923 | 334.77 | 432.12 | 1,383.94 |

- **吞吐。** B=8 墙钟总吞吐为首轮 B=1 的 **4.77 倍**。这是本次单卡单次观测，B=4、8 各跑一次。没有测试更高档位或测量并发上限。B=8 每个环境完成 600 步需 3.04 秒，单条延迟高于 B=1。
- **计时。** 墙钟环境步/s = B × 600 / `wall_s`。上游 [计时窗口](https://github.com/HaizhouZ/enjade/blob/8d4b3c334b4d2cdac0c2012a9de39143db673485/experiments/contact/run_franka_gpu.py#L422-L501) 包含反馈、IK、发射和末端同步，排除进程启动、建场、捕获、保存及离线检查。GPU 列为上游 `world_steps_s`，由各段 CUDA 事件合计时间换算。四次子进程全程约为 3.64、4.21、5.41、3.25 秒。
- **显存。** 独立父进程在启动子进程前至退出后轮询 NVML v1 的整卡 used，目标间隔 20 ms，四次最大采样间隔分别为 52.23、49.51、52.95、44.80 ms。包含原生 CUDA 分配、驱动保留量和其他进程，没有扣基线。启动前读数分别为 828.63、768.63、790.63、834.63 MiB。采样可能漏掉短暂峰值。[事后对照](./evidence/postcheck.txt) 显示本卡 v1 读数比 v2 used 多约 610 MiB 保留量，不能将表中峰值直接当作进程独占显存。
- **复现性。** 逐个核对退出码、各环境状态和 `transport`，检查 `q`、`pose`、`commands`、`dt` 的形状、有限性和字节。14 个 NPZ 的 [SHA-256](./evidence/raw.sha256) 完全相同，含 601 个状态和 600 个控制步。复跑和并发副本相对首轮的布料顶点最大偏差为 0 mm。相同输入得到相同轨迹，不能据此判断不同动作下是否串扰，也不能按 14 次独立随机试验计成功率。

## 抓取、搬运与松开

[上游判据](https://github.com/HaizhouZ/enjade/blob/8d4b3c334b4d2cdac0c2012a9de39143db673485/experiments/robot/fold_transport.py) 在第 180–420 帧检查抓取区域相对手部的漂移和抬升。每个环境均有一条 `no_early_release=true`。抓取区域抬升 **188.89 mm**，最大相对漂移 **12.77 mm**（第 380 帧），低于该区域静态直径 **26.16 mm**。这只检验抬起后是否保持到计划张爪时刻。

第 420 帧开始张爪，拼图用第 444 帧展示张开过程。第 466–600 帧，两指网格最低点一直高于所有布料顶点。末帧高度差 **157.32 mm**，机械臂撤离，布面呈三角形，折边仍有卷曲。[逐帧高度](./evidence/height_B1.csv) 以世界系 z 计算，正差可确认竖向分离，负差只代表高度区间有重叠。这里没有做完整穿透检测，也没有测角点误差或整布重叠误差。

[回放脚本](./m0/replay.py) 从 `fold1/0/trajectory.npz` 读取布料顶点和仿射刚体姿态，用同目录的模型三角面离线绘制。蓝色和青色区分布料两面，浅色边、阴影及桌面网格用于观察。视频每 4 个物理步取一帧，包含第 0、600 帧，共 151 帧，30 fps，无时间插值或二次物理求解。

## 复跑

已配置的 GPU 服务器上执行这一条命令。每次自动生成新的 UTC 时间戳目录，依次预检、B=1、4、8、B=1 复跑。任何一档失败即保留输出并停止扩大。

```bash
cd /root/gpufree-data/silr-enjade && bash first-step/m0/run.sh
```

原始轨迹保存在服务器 `/root/gpufree-data/silr-enjade/enjade/results/m0_20261225T081056674040Z/<fold1|fold4|fold8|repeat1>/<从0开始的环境号>/trajectory.npz`。仓库只包含本轮新增脚本和轻量证据。

从新目录复建同款 Ubuntu 24.04 x86_64 工具链，需兼容驱动、单卡、Git、curl、Python 3.12 与 pip、dpkg-deb、g++、taskset。新机器的系统依赖和下载链路可能不同。脚本不安装系统驱动。

```bash
git clone https://github.com/perfect668/first-step.git
bash first-step/m0/setup.sh
bash first-step/m0/info.sh
bash first-step/m0/run.sh
```

如需回放和导出，令 `OUT` 为运行日志第一行 RESULTS 后的绝对路径。回放额外使用 DejaVu Sans 和 FFmpeg（含 libx264）。

```bash
source first-step/m0/env.sh
python first-step/m0/replay.py "$OUT" --video
python first-step/m0/export.py "$OUT" "$OUT/review"
```

## 审核路径

在仓库或解压目录内运行 `python m0/verify.py`，仅需 Python 3.10+ 标准库。它核对原始报告、分环境状态、计时、峰值、抓取、有限性记录和文件摘要。追加 `--raw /root/gpufree-data/silr-enjade/enjade/results/m0_20261225T081056674040Z` 可在原服务器复核 NPZ 和媒体文件哈希。重新运行的计时应单独分析。

| 审核内容 | 文件 |
|---|---|
| 版本、编译过程、捕获与实载库 | [环境](./evidence/environment.txt) · [构建日志](./evidence/build1.log) · [预检](./evidence/preflight.log) · [输入与原生库哈希](./evidence/inputs.json) |
| 各档命令、开始结束时间、退出码、显存采样 | [全程日志](./evidence/suite.log) · [B=8 进程记录](./evidence/fold8.json) · [显存 CSV](./evidence/fold8.csv) |
| 每档参数、数组检查、夹爪控制记录 | [run.json](./evidence/fold8/run.json) · [逐环境 audit.json](./evidence/fold8/audit.json) · [夹紧记录](./evidence/fold8/0/supported-grasp.json) |
| 脚本和差异范围 | [工具链版本与散列](./m0/toolchain.json) · [开发构建](./m0/build.sh) · [执行与验收](./m0/bench.py) · [离线复核](./m0/verify.py) |

**构建与排错记录。** 服务器启动时为 L40，计算能力 8.9，驱动 580.126.09。预检前显存 46,068 MiB，空闲 45,330 MiB。CPU 可见 128 个逻辑核，容器配额相当于 14 核，内存上限 120 GiB。系统 nvcc 12.8 低于上游要求，另在项目内解包 CUDA Toolkit 13.0.88、Clang 22.1.8，使用 GCC 13.3、CMake 4.3.4、Ninja 1.13.2、Python 3.13.18、CUTLASS DSL 4.6.1、SciPy 1.18.1。系统 CUDA、驱动和其他项目保持原样。

部分 LLVM、cuBLAS 和 Python 包由本机中转，校验后在服务器安装。新机器脚本默认直接下载同版本。构建中移开了几个争用 CPU 的编译进程，保持三路构建。日志保留 CuTe 动态块大小与 LLVM 数据布局警告，87 步构建均完成。首次离线绘图因列表相减失败，已改为数组运算并从同一轨迹重新导出。四次物理运行都没有失败或补跑替换。

上游 Git 工作区无改动。预检捕获 CUDA Graph，模拟步数为 0，映射了 38 个本地原生库。原始 `run.json` 沿用上游冻结输入中的历史路径和第二折说明，实际加载位置见预检与 `aot_manifests`。本次只执行首折，保留 Hybrid DAT、unit 坐标、FB、自碰撞、每指 2 N 预载、外 5 内 10 预算。未加入后续模块。

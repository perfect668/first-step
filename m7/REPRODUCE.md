# M7 复核与重现

[结果](./README.md) · [抓取深度](./GRIP.md) · [训练](./TRAINING.md) · [控制方法](./METHODS.md) · [相机与标定](./CAMERAS.md)

## 只看回放或核验已提交数据

在本地检出仓库后打开 `m7/evidence/index.html`。回放直接读取相对路径，支持本地视频、物理步跳转、逐帧、变速和失败定位。双相机页展示同一完整示范，动作对照页展示每个正式初态的 A、B、C，包含实际夹入深度、相交连杆与首步预测误差。夹持剖面页可以交互查看静态位姿检查。网页无需联网。播放器可单独放大任一相机画面或单组夹爪，保留当前时刻。点击闭合步号跳到夹爪特写，点击“看截面”可在高清近景与三处等比例剖面上查看余量。按左右键浏览截面，点击“定位视频”返回对应闭合帧。文件地址尾部加 `#abc`、`#ab01`、`#fail`、`#learn` 或 `#grip` 可以直接打开动作对照、指定初态、失败片段、训练结果或夹持剖面。在文件地址尾部加 `#ab03-a-2` 可直接定位 ab03 的 A 组第二次闭合图，其他闭合可按同一规则替换初态、组别和次数。加上 `-rgbd` 可直接打开同一物理步的两路彩色和两路深度局部，例如 `#ab02-b-2-rgbd`。GitHub 上的 HTML 源码预览无法直接运行脚本。

在仓库根目录执行以下命令。只需要 Python 3.11 或更新版本和 NumPy，不需要 GPU、仿真器或 PyTorch。请保留目录结构和数据原始字节，关闭 Python 优化模式，避免关闭断言。

```bash
python -B m7/verify7.py
python -B m7/verify_rgbd7.py
python -B m7/grip_audit7.py
python -B m7/forecast7.py
python -B m7/sections7.py
```

第一条命令包含后面四项。它校验 [M0–M6 的依赖清单](./base7.json)、场景与冻结记录、S0 查重、学习样本和标签、归一化、训练批次、推理结果、参考序列、候选打分和全局权重，独立重算覆盖、绑定、局部拉伸、实际动作、可配对分母和计时汇总。并复核媒体文件哈希、示范帧、相机几何和时间对齐。逐物理步的全几何碰撞复算需要原 CAD 和仿真工作区。轻量数据中保留实际审查的结果及事件索引。

### 核验服务器归档

服务器工作区是仓库的同步副本。运行时从 `silr-enjade` 根目录加载 M0 环境。脚本 `env7.sh` 补齐 M7 的导入路径、训练解释器和本轮检查库目录。

```bash
cd /root/gpufree-data/silr-enjade
export O="$PWD/results/m7_20261226T1444Z"
export RGBD="${O}_rgbd"
source first-step/m7/env7.sh
python -B "$M/verify7.py" --raw "$O"
python -B "$M/verify_rgbd7.py" --archive "$RGBD"
```

[运动归档清单](./evidence/raw_sha256.json)相对 `$O`，不计派生审核包和视频副本。[相机归档清单](./evidence/cameras/capture_sha256.json)按相对 `$RGBD` 的回合目录、回合内文件名分层，另含每个文件大小。核验时会实际读取并哈希各文件。备份请按[回合索引](./evidence/cameras/episodes.csv)的 `resolved` 列检查有无跨卷存放，保留所指文件。迁移后的读取程序可显式指定 `--source` 和 `--archive`。

只改标定时，直接读取上述已完成的数据，执行[批量重渲染命令](./CAMERAS.md)。相机不参与动作网络计算，无需重新训练、改变模型、重做抓取或生成候选。

## 从空目录重新实验

在已有 EnJade、CareSpace 及 H1 实体资产的同版本服务器上执行。项目代码从主线提交 [d2879f3](https://github.com/perfect668/first-step/commit/d2879f3e8750e3969747d5a4b840fb361785c171) 接续，保留 M0–M6 和当前版本的 m7。外部环境与版本摘要见[首次启动](./evidence/start.json)、[环境记录](./evidence/environment.txt)和[训练记录](./evidence/development/online/training.json)。仿真环境使用 Python 3.13.18、NumPy 2.5.5、SciPy 1.18.1、Pillow 13.0.0。训练在同一台 L40 上用独立的 Python 3.11.18、PyTorch 2.7.1+cu128 和 NumPy 1.26.4。两端只交换文件。还需现有 g++、Eigen、OpenMP、FFmpeg、ffprobe、zstd、libzstd 和 Noto CJK 字体。仓库不打包外部资产、二进制环境或驱动。

全量重跑需要为两组新归档留出足够的独立磁盘空间。已有结果只读。该脚本先校验已有代码和资源，再分阶段运行。新输出目录要选在有足够空间的可写卷。

```bash
cd /root/gpufree-data/silr-enjade
export O="$(mktemp -d "$PWD/results/m7_rerun_XXXXXXXX")"
export RGBD="${O}_rgbd"
export TRAIN_PY=/root/gpufree-data/HexaShell/.venvs/bench-robotwin/bin/python
export M7_CAMERA_WORKERS=6 M7_RENDER_WORKERS=5
bash first-step/m7/rerun7.sh all
```

也可将 `all` 换成以下单个阶段名，依次执行，沿用同一份 `O` 和 `RGBD`。

| 阶段 | 实际执行的工作 |
|---|---|
| `pilot` | 依赖锁、碰撞库、单一示范及闭环、纠偏自检、两组辅助机位 |
| `fit` | 教师和补样、行为克隆、在线查询与再训练、验证、去被面点模型、120 Hz 归档核验 |
| `compare` | 开发回合零扰动复现、带扰动换批检查、冻结、18 个正式回合、数据与抓取诊断、逐次闭合的近景和截面 |
| `sensors` | 先验收完整四流，再测试 30 Hz、换标定和双回合批处理，采集所有实际执行回合，顺序解码与随机读取对照，逐文件盘点 |
| `films` | 六组同步视频、关键帧和失败慢放 |
| `audit` | 汇集轻量数据、生成网页、核验服务器全部运动及相机文件 |

结果在 `$O/bundle/m7/evidence` 和 `$O/bundle/m7/models`。新实验不应和已发布文件混用。从新数据生成的各项指标以本次 CSV 与 JSON 为准。工作路径、计时和运行时间戳会不同。跨硬件或库版本也可能有数值差异。

### 已冻结的正式对照中断时

若 `$O/freeze.json` 已存在且仅有完整标志的回合，使用同一工作区、同一输出目录和同一代码继续。调度器会检查锁并跳过已完成回合，保留首次失败结果。遇到没有完成标志的目录会停止并提示保留现场，需要核对具体故障。不要把一次已完成的任务失败当作程序中断重抽初态。

```bash
source first-step/m7/env7.sh
python -Bu "$M/freeze7.py" compare
```

新采集默认保留每个物理步的物体状态。`recover7.py` 对已具备 120 Hz 的记录只读校验。本轮早期数据的特例见[相机说明](./CAMERAS.md)。单独重采时同版本同名的已完成回合会先核对配置和文件摘要，未通过检查的归档不会被覆盖。

### 再生成独立审核包

在完整 Git 检出目录中运行。打包使用暂存区字节，确保上游依赖与审核数据完全对应。第一步为 m7 代码、权重和审核材料建立相对 `m7/` 的校验表。ZIP 还包含独立验证所需的旧版文件。所有包解压至同一父目录后可运行完整检查。

```bash
git add -- m7
python -B m7/package7.py --manifest
git add -- m7/evidence/sha256.json
python -B m7/package7.py
python -B m7/package7.py --combined --output ../m7-local-review
```

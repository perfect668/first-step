# 如何复核和重跑

## 在本机复核历史记录

仓库根目录中执行下列命令。完整性检查、汇总与报告只用 Python 标准库。逐步复核使用 NumPy 和仓库内的 M7 小网络，不需要服务器、GPU、Torch、M8 权重或仿真库。验证时不要用 `python -O` 关闭断言。

```bash
python -B m9/integrity9.py
python -B m9/summary9.py
python -B m9/verify9.py
python -B m9/alignment9.py
python -B m9/contact9.py m9/evidence/contact
python -B m9/report9.py
python -B m9/review9.py
```

直接用浏览器打开 `m9/review.html`。要保留相对路径 `m9/evidence/media` 才能播放视频。逐回合时间轴和数据表内嵌在页面中，断网也可用。未导出连续视频的初态可以拖动曲线查看真实采样。点击已导出的初态时会同步切换原片。GitHub 源码页不执行 HTML。

- [summary9.py](summary9.py) 从 CSV 重算分组、配对、误判矩阵、动作、时延、下一步误差和受扰差值摘要，逐项与存档比较。加 `--json` 可输出全部数字。
- [verify9.py](verify9.py) 从 `witness.zip` 内各回合保存的原始完成收据、位掩码、61 步落稳统计量、抓放事件、碰撞与限位记录复核原评分。还重算 M7 前向输出、噪声、8 条候选的全局权重、回退与真正的下发指令，再检查提前松手、每步观测、视频来源和施扰时间序列。不同 NumPy 与 BLAS 允许很小的前向舍入误差。视觉图像和物理碰撞的完整重算需要服务器原始数据。
- [alignment9.py](alignment9.py) 在同一初态的甲乙和丙丁内分别核对两个首抓记录，重算最浅点、最深点、法向偏移和余量。只有重新出图时才需 Pillow 及中文字体。命令行加 `--build` 会将图和表写回指定目录。复画请指定证据目录的副本。
- [contact9.py](contact9.py) 给出目录时，按夹口坐标复求三角形相交线段，核对剖面与床坐标。无参数时在原服务器从 m9_10 乙组的逐步几何记录提取，再用 [section9.py](section9.py) 作图。
- [review9.py](review9.py) 从同一套数据生成本地页面。右小腿覆盖率来自 9,400 条投影射线，观测时刻以外不补估计。每相邻两帧为 5 个物理步，即 1/24 秒仿真时间。视频中状态角标表示**最近到达**的检查点，覆盖数字随执行轨迹变化。各组先结束的保持末帧。多组时长要按相同物理时钟比较。

## 一次性运行与服务器目录

本轮历史根目录为 `/root/gpufree-data/silr-enjade/results/m9_20261227T1439Z`。在已有的 silr-enjade 工作区操作，`first-step` 是对应 Git 工作树。原来的 EnJade、CareSpace 数据、M5 编译库、M7 动作网络和 M8 训练目录要保持可用。`env9.sh` 接续 M8、M7 和 M0 的环境，`python` 用 EnJade 解释器，`$TRAIN_PY` 用已有的 Torch 解释器。冻结记录列出完整源码清单、权重、标定、运行环境、预留铺放和噪声参数。

```bash
cd /root/gpufree-data/silr-enjade
source first-step/m9/env9.sh
python "$N/freeze9.py"
python "$N/queue9.py" status
python "$N/verify9.py" "$Z/evidence" --server
```

`--server` 还在原服务器逐个读取 `server_files.csv.gz` 的每个条目，核对大小与 SHA-256，另查 4 项外部输入。原始归档按以下路径组织，`T` 为 `normal` 或 `disturb`，`K` 为 `m9_00` 至 `m9_19`，`G` 为 `A/B/C/D`。

| 相对路径 | 含义 |
|---|---|
| `T/K/G/complete.json` | 完成标记。包含封存编号、结果、分项时长和轨迹文件哈希 |
| `T/K/G/{q120.zst,motion.npz,frames.npz}` | 120 Hz 位置、运动学与夹持，另存 24 Hz 控制时钟的网格和速度 |
| `T/K/G/{acquire.json,observer.json,estimate.npz}` | 在线图像摘要、控制器所见、原始重建和实际使用的网格 |
| `T/K/G/{network.npz,decisions.npz,planner.json}` | 到达动作网络时保存输入和下发。规划启动时再存独立副本记录、失败和回退 |
| `T/K/G/{events.json,audit.json,states.json,masks.npz,windows.npz}` | 执行世界发生的事件和独立评分证据 |
| `cameras/T/K/G/capture.json` | 对应 24 Hz 相机索引、标定、在线匹配数和各块标识 |
| `cameras/blocks/块标识` | 每块最多 96 帧，每台相机各 1 路 H.264 RGB 和 1 路无损 Zstandard 深度，另存 `poses.npz` 和 `proof.json` |
| `dev/first`、`dev/positive`、`dev/probes` | 冻结前的开发检查，与预留集分开 |
| `pairs/T/K.json`、`measures/T/K/G` | 四组的初始状态及首次网络调用前的轨迹摘要、复算数据 |
| `logs/T/K_G.log`、`queue/status` | 正式回合日志和本次有限队列的任务状态 |

可以从索引直接解码同一物理时刻的四路相机。另可直接打开 [1815 步的四路图](evidence/samples/1815/sensors.jpg) 和 [2510 步的四路图](evidence/samples/2510/sensors.jpg)。同目录里有原图、策略裁剪、毫米深度以及包含三个被面和材料索引的 `surface.npz`。这里以丙在第 1815 步为例。H.264 为诊断归档，送进 M8 的原图在编码前已经核对哈希。光轴深度沿用 M7 的存储单位和无效值。

```bash
python - <<'PY'
from common9 import Z,read
from streams7 import read_rgb,DepthReader
from optics7 import settings
import numpy as np
from pathlib import Path
p=Z/'cameras/normal/m9_00/C'
idx=(1815-1440)//5
b=next(a for a in read(p/'capture.json')['blocks'] if a['first']<=idx<=a['last'])
folder=Z/'cameras/blocks'/b['id']
local=idx-b['first']
assert read(folder/'proof.json')['ticks'][local]==1815
for dev in ['kinect_top','orbbec_head']:
    lens=settings()['devices'][dev]['rgb']
    rgb=read_rgb(folder/(dev+'_rgb.mp4'),24,local,(lens['height'],lens['width']))
    depth=DepthReader(folder/(dev+'_depth.zst')).at(local)
    print(dev,rgb.shape,depth.shape,depth.dtype)
PY
```

## 复现已冻结的对照

历史运行有绝对时间上限。`bash first-step/m9/resume9.sh` 在本次窗口内检查锁、推理服务、完成标记和归档，断点续跑只派发未完成项。队列 ID 为 `M9-20261227T1439Z`，最初控制进程和独立会话均为 1284，视觉服务初始进程为 781。超时试验见 [timeout.json](evidence/development/timeout.json)。北京时间 2026-12-28 07:50 禁止新仿真，07:57:30 前收拢本队列进程，08:00 后原入口只查状态。已评分的物理失败不重跑。

如以后需要**独立复现**，在原机器、相同依赖与编译器下手动执行以下命令。命名输出目录独立于正式结果，不会复活历史队列。已有历史任务运行时该命令拒绝同时占用显卡。`--check` 只核对依赖，`--first` 只跑第一个正常初态，`--all` 按原顺序补齐 160 回合。前台执行，退出时回收本次启动的推理服务。再次使用同一名称可跳过已完成回合。

```bash
cd /root/gpufree-data/silr-enjade
bash first-step/m9/reproduce9.sh example01 --check
bash first-step/m9/reproduce9.sh example01 --first
bash first-step/m9/reproduce9.sh example01 --all
```

输出在 `results/replay_m9_example01/`。入口复用仓库内已经通过开发检查的冻结记录，不再抽样。若需要审查原来冻结前的执行次序，可读 [prepare9.sh](prepare9.sh)、[audit_dev9.sh](audit_dev9.sh) 和 [freeze9.py](freeze9.py)。旧场景需要额外的 M7 RGBD 与 M8 比较文件。历史记录上不可重新执行封存。

## 重建展示材料

在服务器上从已经完成的实测轨迹离线渲染，以下命令不运行控制器。连续四组影片按原始时间轴，慢放从每个真实 120 Hz 物理步取一帧，视觉对照则将同一观测帧重复三次。输出在 `$Z/media/normal`。要查看闭合对比中两组的具体夹口坐标，可读 `m9_00_close.json`。

```bash
cd /root/gpufree-data/silr-enjade
source first-step/m9/env9.sh
python "$N/film9.py" normal/m9_00 --workers 4
python "$N/film9.py" normal/m9_03 --workers 4
python "$N/film9.py" normal/m9_10 --workers 4
python "$N/film9.py" normal/m9_17 --workers 4
python "$N/reclose9.py" --workers 2
python "$N/slow9.py" normal/m9_00 --groups AC --workers 4
python "$N/perception9.py" --workers 3
python "$N/film9.py" disturb/m9_00 --workers 4
python "$N/film9.py" disturb/m9_17 --workers 5
python "$N/pushview9.py" --workers 4
```

最后三条生成受扰影片，存放在 `$Z/media/disturb`。正式导出时为该目录的文件添加 `disturb_` 前缀。重抓慢放的第一次离线渲染触及时间上限，已校验前 198 帧并接续剩余 85 帧。两段按同一时钟无损拼接，逐帧核对时间戳与连续解码。这次中断只涉及影片编码，仿真和验收记录完整。独立重建时可以一次生成全部 283 帧。

服务器的 `bundle9.py --preview` 可从完成标记生成独立的 `$Z/preview`。无该参数时要求 160 个执行结果、80 个扰动配对和全部相机索引均已存在才可交付。正式目录封存后请在副本上重新打包。

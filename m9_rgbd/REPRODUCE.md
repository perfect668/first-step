# 复跑与复核

## 先核对版本

实验源文件在 [bf271bb](https://github.com/perfect668/first-step/commit/bf271bb1a3dce7844bc706847bb77e3c6f5b5159) 提交，[ac6749b](https://github.com/perfect668/first-step/commit/ac6749b3daca726ce3b86c88fa18148f26f0d6a7) 留下 [freeze.json](evidence/freeze.json)。首次正式运行在这两项之后。UTC 冻结时刻为 2026-12-29 10:02:31，第一回合于 10:09:52 开始。用于复跑的当前发布目录还包含冻结后的统计、画图和检查脚本。评分定义与控制逻辑均按冻结时的字节核对。

在已下载的 `first-step` 仓库根目录使用 Python 3.10 或更高版本。下面两条命令只依赖标准库。不要用 `python -O`，它会关闭检查断言。

```bash
python -B m9_rgbd/verify93.py
python -B m9_rgbd/build_review93.py
```

默认检查覆盖 30 个冻结文件和 23 份冻结前证据、152 条存档索引、四输入统计、诊断矩阵、80 条回合行、闭合记录、接管判定、所有配对编号、视频和叠图摘要。它能从发布的结果复算计数。逐步物理轨迹及上游数据保留在服务器，独立重算涉及它们的部分请用下一节。

另可运行 `python -B m9_rgbd/verify93.py --decode`，逐个将本地随附的 MP4 解码到末帧，核对帧数、起止时钟、编码信息和文件摘要。此项另需 PATH 中的 ffmpeg，或 Python 包 imageio-ffmpeg。视频每 5 个物理步取一帧，末尾额外显示 48 帧。解码检查会核对这些帧，但不将画面停留计入物理时间。

## 在原服务器复核本次结果

```bash
cd /root/gpufree-data/silr-enjade
RUN93=m9_rgbd_20261229T0917Z JOBS93=4 bash first-step/m9_rgbd/reproduce93.sh review
```

此命令检查输入和存档文件，从已保存网格复算离线误差，重读每个 120 Hz 状态，交叉核对同刻原图、机器人和夹口，重新运行旧 M5 检查并比较各次闭合、碰撞和分数。它在独立临时目录中写复核结果，无需开启推理服务，不调用新物理试验。每个原始回合在退出时先用原始位置和速度通过 `checks.check` 的完整计分。归档保留所有位置、120 Hz 的关节及夹持运动、24 Hz 的原始速度和 120 Hz 落稳窗口的均方速度、最大速度和位移范围。[独立复核](reaudit93.py)以这些充分统计量复算稳定性，另以原始速度按可获得的时刻交叉验证。未插补缺失速度。

[离线重算](recount93.py)从无损网格归档开始，在临时目录中重做 152 条轨迹的逐项误差、网格缺陷、覆盖率和汇总。相同的样本、顶点编号、条件和工具位姿下，逐个数组值和覆盖明细须与归档一致。除清单中包含本次用时的重算文件摘要外，汇总表要求字节一致。可在设置 `RUN93` 并载入环境后单独执行 `python -B "$D93/recount93.py" -j 4`。

另在回放时记录导致控制器终止的原始逆解请求。`summary/rerender.csv` 的 `ik_terminal` 表示最终抛出不可达异常，之前可能已有夹空、相交或落稳失败。控制器退出后，用同一基座、同一目标与同一起始关节再次调用[原逆解](../m1/h1.py)，要求异常文本逐字相同。`ik_joint` 和 `ik_side` 对应第 90 次迭代开始时离关节限位最近的关节及其上下界。`ik_at_guard` 是该侧在 90 次求值中恰好位于内缩 0.001 rad 边界的次数。位置残差为 mm，姿态残差为度，目标坐标为床系 m。便携校验从原异常文本复算残差。未改变关节限位、求解器或实际命令。记录的是这次局部求解未收敛，不能推断该位姿在所有初值下均不可达。

[全量图像回放](rerender93.py)是归档前另一步验证。按每回合的整段关节序列及同刻保存的被面位置，用 M7 的 `Render.frame` 独立再渲染每次已发生的曝光。逐路与原始哈希核对，有无损包的再逐像素比较。重新运行原先验、融合和整个控制器，每条命令与存档相同才允许回放指针前进。每一条网络输入及输出另用 [M7 权重逐次复算](reaudit93.py)。这些步骤都不再推动物理状态，检查表列出实际曝光和命令数。

## 从同一批资产完整复跑

保留实际服务器的 M0–M9 依赖、原生动态库、所有相机和场景资产及两个 Python 环境。把已发布的 `m9_rgbd/` 放到同一工作区的 `first-step/` 下，包含 `evidence/freeze.json` 与 `evidence/placements.json`。[上游环境](../m9/env9.sh)和[本轮路径设置](env.sh)须在导入模块前生效。建议实际服务使用原 L40 和相同的 PyTorch、CUDA、编译器与 FFmpeg。依赖完整列表可在[运行清单](evidence/inventory.json)和[源文件基线](base.json)中检查。

```bash
cd /root/gpufree-data/silr-enjade
RUN93=m9_rgbd_replay01 JOBS93=6 ALL_FILMS93=1 bash first-step/m9_rgbd/reproduce93.sh all
```

- `all` 要求新建输出目录，不能把本次正式目录当作目标。通过同一分层生成程序复现冻结的 20 个初态，不扩样。脚本从 M7–M9 存档开始，不重训网络，不重新运行旧队列。
- 默认仅重新制作指定类别的首例视频。`ALL_FILMS93=1` 制作全部初态视频。`JOBS93` 决定离线分析和复核并发，显存或主存紧张时减为 1 或 2。实际执行端串行，每条命令前进 5 个 120 Hz 物理步。
- 冻结后如遇技术中断，使用相同的 `RUN93` 将最后的 `all` 改为 `resume`。检查每个完成标记的冻结值、分数及文件摘要。已有物理终止的回合不换样、不重新执行，已落盘执行结果的优先续计分。中断片段及每次尝试分别留在 `attempts/`。该入口不影响原 M9。
- 上述命令为便于复核按顺序执行。实际实验把 CPU 离线拟合和影片制作同串行仿真并行安排，墙钟时长与设备负载会变化。不要用时延文件本身的字节是否完全一致衡量动力学是否复现。对照每步图像、网格、命令和状态的哈希以及最终的配对表。

## 只重建一段复盘证据

```bash
cd /root/gpufree-data/silr-enjade
export RUN93=m9_rgbd_20261229T0917Z
source first-step/m9_rgbd/env.sh
python -B "$D93/verify93.py" --base "$Z" --stage design
python -B "$D93/verify93.py" --base "$Z" --stage offline
python -B "$D93/summarize93.py" --check
python -B "$D93/media93.py" --keys rgbd_00
```

视频存在时核对其来源和摘要，缺失时按完整四分支轨迹生成。每 5 步一帧，分支提前停止就定格，最长分支结束后额外停留 48 帧。首帧为 S0 第 1440 步。按视频秒数定位物理事件可用 `(tick - 1440) / 120`。视频红框按刚刚过去的 5 步内有无夹指与被面相交确定，显示的碰撞时刻来自 120 Hz 首次检测。床侧、右小腿俯视和夹口特写是复盘视角。真实控制器用的顶视和头部原始图像见叠图及对应文件夹。

## 大文件在哪里

服务器根目录为 `/root/gpufree-data/silr-enjade`，本次 `Z` 为 `results/m9_rgbd_20261229T0917Z`。路径按工作区根目录展开。

| 内容 | 路径 |
|---|---|
| 历史同刻四流 | `results/m7_20261226T1444Z_rgbd/rig-v2/control/<episode>/` |
| 同一执行轨迹 | `results/m7_20261226T1444Z/<episode>/` |
| M7 动作权重 | `first-step/m7/models/online.npz` |
| M8 输入与标签 | `results/m8_20261227T0544Z/{dataset.npz,truth.npy,visibility/}` |
| M8 与 DINOv2 权重 | `results/m8_20261227T0544Z/weights/{visual.pt,dinov2_vits14_pretrain.pth}` |
| 旧 M9 只读对照 | `results/m9_20261227T1439Z/` |
| 正式回合 | `$Z/formal/rgbd_XX/Gn/`，含 `q120.zst`、`motion.npz`、`estimate.npz`、`images/`、评分及动作档案 |
| 原始试提诊断 | `$Z/clips/{train,validation,history}/` |
| 先验、四输入网格和误差 | `$Z/{prior,offline,reduced}/<pool>/<三位轨迹号>` |
| 完整视频、夹口叠图、原图 | `$Z/{media,overlays}/` |
| 复核与表格 | `$Z/{reaudit,rerender,summary,archive}/` |

大文件摘要在 `summary/inputs.csv` 和 `summary/server_files.csv`。前者用 `summary/paths.json` 解析根路径，后者均相对 `Z`。每个 `formal/.../complete.json` 还单列该回合的输入和输出哈希。原图哈希在 `acquire.json`。离线网格为无损差分归档，按 [offline93.blocks](offline93.py) 分块读取，模式顺序 V0、VT、VH、VB，每个模式依次为 `fused` 与 `used`。V0 的 `fused` 即 `q0`。

## 表格口径

- `episodes.csv` 保留 M5 终止原因及未达项。`first_failure` 是按时间排出的首个可观察问题，`first_reason` 是原检查列表的第一项，两者可能不同。`clean_counts.csv` 的 `actual_clean_from_S0` 统计从初态到该次闭合无夹指相交的实抓，`actual_clean_in_stage` 在第二次闭合时改从 S1 起算。`clean_pairs.csv` 的 `both_reached` 只在两组均达到该次闭合时作补充对照。
- `progression.csv` 按动作顺序累计仍满足各项检查的初态，`checkpoints.csv` 保留逐项编号。这里从 S0 达标开始，在接管和两次释放等节点检查此前全机器人有无相交。首抓和重抓要有实际绑定，松手时核对绑定是否保持。S1、S2 先查到达且此前无相交，再查覆盖、误露、头面和落稳。它用于解释中途损失，不改变以全部 20 个初态为分母的主指标和整轮评分。
- `after_handoff.csv` 仅在通过主指标的回合上，列出接管时刻起最早出现的带时间戳问题。只按相交、S1 或 S2 评分、重抓结果和终止记录排序。首列保留 S0 是否达标及整段首个问题。没有新的时间记录不等于整轮通过。不会将 S0 未落稳从正式分母中剔除。
- `closes.csv` 的 `insert_mm` 和 `abs_slot_mm` 面向选定的材料段，分别是两个样点的最小夹入与最大法向距离。`margin_mm` 取两条夹入边界及法向边界的最小剩余量。超出窗口为负，未横跨两点留空。`actual_depth_mm` 记录实际绑定的样点，单点绑定仍有自己的深度。
- [window_breakdown.csv](evidence/summary/window_breakdown.csv) 按选定边的实测坐标分组。`no_span` 表示没有同时横跨 ±8 mm，`shallow` 表示浅端夹入为负，`deep` 表示深端超过 12 mm，`offset` 表示最大法向偏离超过 2 mm。重叠情形以 `+` 连接。`inside` 只代表两点入窗，`actual_method` 独立记录实际结果。每行的 `ids` 为初态，`max_depth_mm` 是该行全部可读样点的最大深度。汇总使用原判定，未重新设置任何窗口。
- `offline/edge.csv` 及 `edge_scene.csv` 的 `current` 指本帧工具系，`closure` 指同一轨迹该次闭合工具系。首抓 `track` 在闭合前 10 个物理步，重抓在前 5 步。偏差为估计减真实，工具 X 为边切向，Y 为法向，Z 为进爪方向。夹入量取 −Z。高度为床系 Z。边方向角为两个有序边向量的夹角，0° 到 180°。`visible_both` 要求两机分别看到两个端点。`neither` 指两机均看不全，允许部分可见。全被面误差的可见性按各个顶点计。
- `offline/surface.csv` 报告逐帧平均顶点误差的分位数，并用 `mpve_mm` 列出按顶点数加权的均值。`target60` 和 `actual60` 为未变形材料坐标下相对目标段或真实绑定中心 60 mm 内的区域。`coverage.csv` 的偏差以百分点表示。`evidence.csv` 统计深度缺测、轮廓支持、冲突和回退，`shape.csv` 单列形变和相交。`unique` 依照 M8 去重标记，绝不把相邻帧当独立铺放。
- [夹口截面说明](GRIP.md)中，`online/jaw_cad.csv` 从闭合 CAD 计算三个截面的逐深度间隙，`jaw.csv` 记录真实绑定、静态几何与同层投影，`jaw_sections.csv` 只跟踪实抓双点的三个截面，`jaw_traces.json` 另存夹空与单点的原始网格交线供回看。所有长度以 mm 计。运行 `python -B "$D93/jaw93.py"` 可单独重算。完整 `review` 在临时目录独立重算这三张表、交线和以下夹入分解，逐项比对摘要，不修改物理判据。
- `online/insertion.csv` 对每次实际执行的闭合解释夹入。以闭合时的工具 Z 正方向投影，从最后一次跟踪到闭合的估计中点记作 E、跟踪时和闭合时的真实中点记作 A 和 B、目标和实际工具原点记作 C 和 P。实际中点夹入 `(P−B)·Z` 等于目标 `(C−E)·Z`、逆解执行残差 `(P−C)·Z`、视觉偏差 `(E−A)·Z`、材料移动项 `(A−B)·Z` 之和。目标偏移为[首抓](../m5/policy.py) 0.23 mm、[重抓](../m5/regrasp.py) 0.40 mm，后者有转角限速，沿实际闭合轴的投影可能略小。中点夹入加 `pad_min_minus_mid_mm` 才是选定段两样点的最浅夹入，未跨双点时留空。实际绑定样点独立列在 `bound_depth_mm`。汇总表 `online/insertion_groups.csv` 的分位数按列单算，不能相加。
- [三截面坐标](evidence/summary/online/slots.csv) 只取试提前实际闭合的原时刻。同一条目标边的两个端点在夹爪坐标系内以 `measured` 和 `estimate` 分别记录执行端中面与控制端 `q_used`，单位 mm。`minus`、`center`、`plus` 分别对应 X 为 −8、0、+8 mm。`depth` 等于 −Z，`y` 保留符号。该材料段未跨过对应截面时留空。`verify93.py` 根据端点距离比例重算三个截面，并与原窗口和实际绑定交叉检查。`review` 还从存档的网格和工具位姿独立重建该表。
- `online/cross.csv` 是首次相交线在实际工具系中的位置。相交部位可从每对三角形和交线端点复核，详见[夹口截面说明](GRIP.md)。先运行 `OMP_THREAD_LIMIT=2 python -B "$D93/localize93.py"`，再运行 `python -B "$D93/cross93.py"`。`review` 只在临时目录重算交线，并会再次调用原 M5 对全部 120 Hz 轨迹检查。
- `online/onsets.csv` 以 S1 为分界，在掀开、回盖两段中分别列出夹指与织物最早相交的一步。`relative_release`、`relative_close` 用相交步减松手步、闭合步。`stage_hit_ticks` 跨手指去重。原 `intersections.npz` 每步每对网格只记录找到的第一个三角面。`localize93.py` 用原 `intersect.so` 在同一姿态反复排除已找到的面，直到不再相交，逐面编号见 `online/onset_faces.csv`。若三角形的顶点含绑定点，只能说该处被面与绑定点相邻，不能据此认定穿过了绑定点或推断拉力。
- `online/settling.csv` 列出末 60 个物理步的 61 个采样点，均方根速度上限 10 mm/s，均方根位移范围 1.5 mm，最大位移范围 7.5 mm。最大瞬时速度记录在案，不另作门槛。
- `online/probe_context.csv` 对每个铺放分别记录 G2 和 G3 的首抓、重抓是否到达。只有两组都达到，且到闭合为止的 120 Hz 被面、机器人、夹口与命令序列，选边和闭合时刻的四路原图，实际绑定及原判定都一致，才列作同条件闭合。多出的验抓曝光不被当作物理动作，比较跳过计算时延。没有到达的分支保留空值。
- `online/matched_frames.csv` 是冻结后的同帧检查。按原执行组分层，只在同一回合的同一次曝光，依次给重建程序 V0、VT、VH、VB 四种通道组合。先验、材料段和闭合夹爪系均固定，执行所用的那组输入须逐坐标复现在线值。S0 和已达的 S1 即使未走到闭合也保留整面和自由边误差，此时目标段留空。`online/matched_effects.csv` 的 `lower`、`higher`、`tied` 分别为误差变低、变高和不变的初态数。`paired_delta_p50` 先取同一初态新减旧再取中位数。`ref_segments` 与 `estimated_segments` 只用 `regrasp.search` 的不同段编号计数，未做避障和逆解，不代表能抓住。各来源分开报告，相同铺放不跨组累加。
- `timing.csv` 中 `transport_plus_rpc_ms` 为曝光请求往返扣除渲染、打包、哈希与存档后的剩余开销，包含 IPC、调度和首次初始化。`warm_transport_plus_rpc_ms` 排除各回合首次曝光。`vision_ms` 是推理服务本身，`vision_rpc_ms` 包含调用。`cycle_ms` 从获取观测到命令的 5 个物理步返回，逆解失败的调用另记 `until_reject_ms`。分项有包含关系，不能相加。显存为约 0.5 秒采样的整卡峰值。计时中的 `sim_s` 从 S0 后起算，`total_sim_s` 包括最初的 12 秒落被。

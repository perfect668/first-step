# 复跑与离线复核

## 本机复算

在 first-step 仓库根目录执行。需要 Python 3.11 或更新版和 NumPy。不要开启 `-O`。不用服务器、GPU、EnJade、外部 CAD、模型权重或联网。离线复核会读取同一仓库的 M4 资产哈希、M7 原始铺放和颜色配置，需保留这些文件。

```bash
python -B m9_4/package94.py
```

[package94.py](package94.py) 包含冻结的整包复算，还核对 tr09 独立演示、现场重抓、首抓失效相邻步、H1 资产和外观、视频哈希、四行表及播放器。快速检查加 `--quick`，会跳过承载区间逐步重算。需要单独运行冻结时的各项检查时可用下面三条命令。

```bash
python -B m9_4/verify94.py
python -B m9_4/continuity94.py
python -B m9_4/check94.py
```

第一条从精简数据重新投射 M5 六区所有采样点，按接触模板和真实指位复算每次闭合、停压、抬升、试提、横移中点、放手前、张开后及撤离时的关键帧。第二条重算闭合结束至松开命令前的**每个物理步**，比对材料滑移、指缝、压力和三截面缺失。第三条包括前两项，还检查发布清单、冻结版本、配对候选、0/1 命令、事件连贯性、判定和视频帧号表。只想先看关键帧和汇总校验可运行 `python -B m9_4/check94.py --quick`。

精简包保留所有分区的三维采样点及观察时点的整张被面。对承载区间只保留材料锚点周围 125 mm 和指爪接触涉及的节点，以及原始接触编号、权重、法向、载荷。未存区域复算时为 NaN。完整 CAD 相交和全场应变仍需服务器原始数据与对应资产。

将整个 `m9_4` 文件夹保留在一起，双击 [review.html](review.html) 可离线看录像，点闭合、试提后、松手前或 S0/S1/S2 跳帧。浏览器需能播放 H.264。GitHub 代码页面只显示 HTML 源码。已记录的 S0 从第 1,440 物理步开始，片子包括该步直至最后一次观察。24 帧/秒，插入、开合与停压 0.4 倍速，部分空载段 1.6 倍速，观察等待 6 倍速，其余 1 倍速。每段最后一帧指向精确的结束步。俯视图为看到覆盖掩码而隐藏机械臂，近景按工具 X=0 剖开以便看清被边。全景保留完整场景。

## 运行基线

- 复用现有目录 `/root/gpufree-data/silr-enjade`。核对 [3357927](https://github.com/perfect668/first-step/commit/335792743ed4181252d42e99866e6bd1450730dd) 的 [254 项源码和参数摘要](baseline.json)，服务器差异为 0。提交前同步上游 [574d097](https://github.com/perfect668/first-step/commit/574d097ecf64ef8d202db4f87783f9fa43ed0dfd)，仅新增交接与计划文档。实际仿真依赖未变。
- NVIDIA L40，46,068 MiB，驱动 580.126.09，CUDA 13.0.88。仿真 Python 为 `enjade/.build-env/bin/python` 3.13.18，NumPy 2.5.5，SciPy 1.18.1，Pillow 13.0.0。EnJade 源码 8d4b3c334b4d2cdac0c2012a9de39143db673485。CareSpace 28591e5e60e530a984f52b41e1f3969393228e67，资产目录 `/root/gpufree-data/CareSpace`。查看 [environment.json](evidence/environment.json) 获取模块路径、编译器、指垫惯性、工具变换、库和 131 项资产哈希。
- [env.sh](env.sh) 继承 M7 和 M0 的路径，复用 M5 碰撞、垂直投射和穿越检测库。若已有库不齐，[prepare94.sh](prepare94.sh) 通过 g++、Eigen 和 OpenMP 编译到本轮目录。录制依赖原 M4/M5 渲染器、字体、FFmpeg、ffprobe。仓库没有再分发外部模型和网格。
- 只取 [原始铺放表](../m7/split.json) 中各场景记录，沿用 [M8 的编号](../m8/evidence/episodes.csv)。初始网格在 M4 的原中心施加对应 x/y 偏移与偏航，读取记录的随机种子。若旧 M7 teacher 存在，仅检查 condition、静止网格是否逐项一致。没有加载 teacher 动态状态、图像或成功轨迹。

## 独立复跑

下列命令在同样布置的服务器上执行。新建独立输出目录，以免覆盖原始记录。单卡单环境串行运行。这里的验证命令供日后独立复现，复跑输出不得合并进原四例。

```bash
cd /root/gpufree-data/silr-enjade
export RUN94="m9_4_repro_$(date -u +%Y%m%dT%H%M%SZ)"
source first-step/m9_4/env.sh
bash "$D94/prepare94.sh"
python -Bu "$D94/probe94.py" binaryprobe
python -Bu "$D94/development94.py" b10 b11 l01
python -Bu "$D94/execute94.py" tr09 --tag tx09
bash "$D94/assess94.sh" b10 b11 l01 tx09
bash "$D94/validate94.sh"
```

`b10` 是正常床边试提和横移，`b11` 是偏开夹空，`l01` 为 tr00 上采用指定材料段的开发轨迹。三者由 [development94.py](development94.py) 单独复现。`tx09` 是以正式规则参数运行的训练铺放 tr09。验证从 [execute94.py](execute94.py) 进入，四轮均用实时多候选规划。两种入口不共享成功状态。已有目录会拒绝创建。冻结文件哈希不符、正式铺放被改名或传入开发规则都会拒绝启动正式轨迹。

由 [validate94.sh](validate94.sh) 顺序执行 va00、va01、va02、va03。每例一次独立进程构造一个物理世界，过程日志写到 `$Z/logs/场景名.log`，起止和程序退出码在 `$Z/validation/`。退出码只表示执行是否完整，任务成败以 `verdict.json` 为准。遇到失败保留该例，脚本不重试。CUDA 和接触求解有数值敏感性，独立复跑不承诺逐比特一致。

[validate94.sh](validate94.sh) 已经调用评估脚本。如需在**独立复跑目录**重算评分，可单独执行 `bash "$D94/assess94.sh" va00 va01 va02 va03`。下面单独生成白色双臂的交付回放、三张原始关键帧和审核数据。编码器拒绝覆盖同名视频。

```bash
for scene in va03 b10 b11 va00 va01 va02 tx09 l01; do
    python -Bu "$D94/studio94.py" "$scene" --workers 9
done
python -Bu "$D94/studio94.py" va03 --preview 1440 1882 6097
for scene in va00 va01 va02 va03; do
    python -Bu "$D94/appearance94.py" "$scene"
done
python -Bu "$D94/publish94.py" compact va00 va01 va02 va03 b10 b11 l01
python -Bu "$D94/publish94.py" sameparams tx09
python -Bu "$D94/history94.py" --extract "$Z/traced"
```

[publish94.py](publish94.py) 在新建的 `$Z/compact` 中只收集精简审核文件，分别运行两层复核后列出 SHA-256 清单。复制到本机时逐项比对。[appearance94.py](appearance94.py) 在每个正式铺放中比较 M7 原装配与交付渲染的网格、颜色、拓扑及 9 个时刻的同机位深度。把生成的 appearance.json 放到各自的证据子目录。四例的逐步时钟、原始日志与初始化抽样另由 [history94.py](history94.py) 从同次运行提取。合并 compact 各回合目录与 traced 的同名目录。将 sameparams/tx09 单独放入 evidence/train/tx09，保留分组。原始服务器采用分批导出，内容按回合相同。

视频、帧号表和渲染来源按 [对应关系](evidence/media/index.json) 存在 evidence/media。每个回合的 white.mp4、white.csv、white.json 使用该表中的媒体名作为文件名。服务器保留初版 replay.mp4 和 replay.csv。首次导出时若存在旧帧号表，脚本强制检查与新表逐字节一致。全景回到 M7 和 M9.3 使用的方向。材质来自 [M7 原表](../m7/config/cameras.json) 及 [部件分类](../m7/appearance7.py)。[studio94.py](studio94.py) 只在临时编译的着色程序中给白色双臂加柔光，夹爪和连接件使用各自的黑色材质。俯视与夹指剖视保留原相机。未修改旧场景、执行器、打分或轨迹。导出的原始关键帧位于 `$Z/tmp/preview`。

在新的证据副本中合并好材料、各回合文件和媒体后，使用下面的命令重建表格、审核页和哈希。已发布包应直接使用本页开头的校验命令。

```bash
python -B m9_4/history94.py --export
python -B m9_4/release94.py --export
python -B m9_4/review94.py --inventory
python -B m9_4/package94.py
```

## 早期失败的网格检查

可选诊断使用 [meshcheck94.py](meshcheck94.py)，只重放原开发对照的关节命令，重新自然落被。给两个相同的材料区间分别做原网格和一次局部细化。输入只含阶段、关节、末端参考与 0/1 开关。分支限于 tr00，不能用作正式入口。

```bash
python -Bu "$D94/meshcheck94.py" f10 r10b
python -Bu "$D94/meshcheck94.py" --extract f10 r10b
```

## 原始目录与逐项定位

原始目录为 `/root/gpufree-data/silr-enjade/results/m9_4_20261230T0542Z/`。下表文件相对于单个回合目录。各例 raw_manifest.json 记录服务器绝对路径与原始哈希。服务器保留全量轨迹，仓库提供 CPU 可复算的子集。

| 文件 | 内容 |
|---|---|
| scene.json、config.json、steps.json | 初始参数、物理配置、事件时钟、关节与驱动摘要 |
| plan.json、ik.csv | 观察、排除原因、同批候选双模式结果、最近失败初值、完整链路和最终选择。配对 CSV 限于通用规划器 |
| mesh.npz、drop.npz、raw.npz | 服务器原始拓扑和材料坐标、落被每 6 步采样、S0 起每步位置与控制量。早期开发未记录 drop.npz |
| interactions.npz、contact-步号.npz | 服务器逐步接触模板，每个运动分段末尾另存含切向位移的完整记录 |
| motion.npz、grip.csv | 11 个关节、实际姿态、滑块状态、驱动与开关，接触区间逐步深度、力、滑移与缺失原因 |
| metrics.json、witness.npz、continuous.npz | 关键帧三截面、接触、六区覆盖计数、承载区间复算数据 |
| audit.json、diagnostics.json、verdict.json | 机械限位和碰撞、形变及头面遮挡、分项判定与未通过原因 |
| sections.png、white.mp4、white.csv、white.json | 两侧受压证据、交付回放、每一视频帧对应的物理步与倍速、来源记录 |
| run.json、run.log、timeline.npz | 证据子目录内的带时间运行记录、完整日志、初始落被和中间时点网格、逐步射线计数 |

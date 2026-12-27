# 复核、推理与复跑

[结果](README.md)　·　[方法](METHODS.md)　·　[单图说明](INFERENCE.md)　·　[完整文件索引](evidence/archive.json)

## 本地审核

下载 [M8_review.zip](https://github.com/perfect668/first-step/raw/refs/heads/main/M8_review.zip) 并解压。双击 `m8/evidence/index.html`，无需启动服务器。页面默认停在 `teacher/tr00` 第二次闭合，选择其他回合可以看正常盖回、二次夹空、无重抓候选和最差回合。选取关键帧后向下滚动可以拖动双网格、切换视角或按材料编号核对。每个回合均有三维关键帧，完整原分辨率视频在服务器。

页面的「动作」区可以按回合、阶段和输入被面单独选步。选「最大偏差」定位当前筛选下最偏的一步。左侧两幅图分别沿床面和侧面投影，右侧表格保留三轴符号。绿、蓝线都从同一原点出发，蓝线是换掉被面后冻结网络给出的下一步位移。点「看这一帧」可跳到同一时刻的本地视频或关键帧。没有本地对应画面时该按钮停用，服务器的原视频仍能按物理步定位。

压缩包附上复算所需的 M7 权重、特征定义、相机和划分清单及 M4 任务配置。正文测量采用米制几何、毫米误差和百分点差。解压根目录使用 Python 3.10 以上和 NumPy 运行下列命令。

```bash
python -B m8/verify8.py
```

[核验程序](verify8.py)检查文件清单和哈希、样本划分、训练日志与选模，重算回合及初态等权统计、原动作网络的四套输出、S0/S1/S2 掩码、候选中点、闭合目标边、三维关键帧和独立推理导出物。跨平台单精度 BLAS 的逐步允许差为 0.001 mm。若已安装 `ffprobe`，可追加 `--decode` 逐帧检查视频时间戳。未加该选项时仍检查文件哈希和逐帧记录。完整轨迹、全帧三维预测和权重保留在服务器。

## 服务器原始归档

M8 从 `7bae9a7163e25c9ba46f8d37c774695808adfa64` 起步。以下命令在服务器已有的 SILR 工作区执行。`env8.sh` 只复用 M7 的两个既有解释器。几何计算、射线和评估使用 EnJade 环境的 `python`。训练、视频渲染及推理使用 `"$TRAIN_PY"`。本次测试环境为 Python 3.13.18 / NumPy 2.5.5 与 Python 3.11 / torch 2.7.1+cu128 / NumPy 1.26.4 / OpenCV 4.11.0.86。视频与图表使用工作区已有的 FFmpeg、g++、Pillow、Noto Sans CJK 和 Lato。

```bash
cd /root/gpufree-data/silr-enjade
export O="$PWD/results/m7_20261226T1444Z"
export RGBD="${O}_rgbd"
export R="$PWD/results/m8_20261227T0544Z"
source first-step/m8/env8.sh

df -h "$O" "$RGBD" "$R" /dev/shm
nvidia-smi
python -B "$M/verify7.py" --raw "$O"
python -B "$M/verify_rgbd7.py" --archive "$RGBD"
python -Bu "$E/verify8.py" --evidence "$R/evidence" --archive "$R" --decode
```

| 服务器位置 | 含义 |
|---|---|
| `$R/weights/visual.pt` | 入选的视觉模块权重，含可学习材料向量 |
| `$R/weights/dinov2_vits14_pretrain.pth` | 冻结的 DINOv2 ViT-S/14 官方权重 |
| `$R/portable/M8_single.zip` | 可单独带走的推理包，含两个权重、固定标定和一张 RGB |
| `$R/dataset.npz`、`$R/truth.npy` | 92,042 行对齐索引及当前时刻真值，按 [episodes.csv](evidence/episodes.csv) 的 `start` 与 `n` 切片 |
| `$R/learn/e01.pt … e50.pt` | 50 轮参数，各轮摘要列在 [learning.csv](evidence/learning.csv) |
| `$R/visibility/` | 每个回合的顶视与头部射线分类及遮挡距离 |
| `$R/{demo,validation,comparison}/` | 单张顺序推理、相同阶段换图推理、各类误差、掩码和重抓审计，教师示范不换图 |
| `$R/films/` | 1 个示范与 18 个正式对照的原分辨率全长视频及关键帧 |
| `$R/sensitivity/` | 更换顶视标定后重渲染的同步样本 |
| `$R/evidence/` | 提交的轻量复核材料，额外的历史调试不计入正式结果 |

[冻结记录](evidence/freeze.json)、[推理包校验](evidence/inference_bundle.json)和[保留文件索引](evidence/archive.json)提供路径与 SHA-256。`trial` 是早期诊断区。`C8` 是可重建的临时 RGB8 缓存。服务器整体核验不依赖此缓存。

### 独立单图验收

在上文的服务器环境中执行，或将服务器上的 `M8_single.zip` 拷出并按 [单图说明](INFERENCE.md) 运行。单图代码不会导入仿真器，也不需要原回合目录。

```bash
sandbox=$(mktemp -d /tmp/m8-test-XXXXXXXX)
"$TRAIN_PY" -m zipfile -e "$R/portable/M8_single.zip" "$sandbox"
(
  cd "$sandbox"
  sha256sum -c sha256sums.txt
  env -i PATH=/usr/bin:/bin HOME="$sandbox" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    "$TRAIN_PY" -Bs infer8.py --rgb frame.png --calibration calibration.json \
    --weights visual.pt --dino dinov2_vits14_pretrain.pth --out result --benchmark 120
)
```

`frame.png` 是去掉路径依赖的原始 RGB。结果包含 `mesh.npz`、`blanket.obj`、`overlay.png` 和 `receipt.json`。[隔离验收记录](evidence/standalone/check.json)在独立进程退出后才与归档输出核对。另在整段示范均匀抽取 120 个不同的 RGB，先解码再逐个推理，15 次预热后计算中位和 P95。计时涵盖固定裁剪、缩放、模型、坐标变换和返回 CPU 数组，不计文件 I/O、初始化和制图。[逐帧耗时](evidence/latency.csv)

## 从现有 M7 数据重新开始

下文为全新实验的命令。运行前保留前文环境中的 `O` 和 `RGBD`。选用新结果目录可以保护已冻结的实测记录。GPU 训练解释器须能使用 BF16 与 PyTorch 融合注意力，缓存位置应有约 41 GiB 可用空间。也可把 `C8` 改为容量足够的本地磁盘目录。

```bash
cd /root/gpufree-data/silr-enjade
original="$PWD/results/m8_20261227T0544Z"
export R="$(mktemp -d "$PWD/results/m8_rerun_XXXXXXXX")"
export C8="$(mktemp -d /dev/shm/m8_rgb_XXXXXXXX)"
export DINO_SOURCE="$PWD/m8-dev/reference"
source first-step/m8/env8.sh
mkdir -p "$R/weights"
cp "$original/weights/dinov2_vits14_pretrain.pth" "$R/weights/"
bash "$E/prepare8.sh"
```

[准备脚本](prepare8.sh)依次执行清单与哈希核验、固定裁剪、训练抽样、RGB 解码、示范和其他回合的传感器检查、M7 双相机射线对照、DINOv2 特征核对、32 帧过拟合、可见性计算、验证集动作与评分复算。`DINO_SOURCE` 指向服务器保留的 [Meta 参考实现](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8)，只供特征核验，精确文件列表与预期 Git blob 存在 [encoder_check8.py](encoder_check8.py) 中。

```bash
set -o pipefail
"$TRAIN_PY" -Bu "$E/train8.py" --workers 5 | tee "$R/train.log"
"$TRAIN_PY" -Bu "$E/invariance8.py" --weights "$R/learn/e01.pt" --out "$R/evidence/invariance_e01.json"
python -Bu "$E/freeze8.py" --preflight
bash "$E/measure8.sh" all
```

训练中断时，保留同一 `R`。如缓存已丢失，先重新设置 `C8` 并执行 `"$TRAIN_PY" -Bu "$E/decode8.py" fit --workers 8`。随后 `"$TRAIN_PY" -Bu "$E/train8.py" --resume --workers 5` 从最近完整轮次继续。恢复时脚本比较训练代码和数据摘要。

[评估脚本](measure8.sh)在完整 50 轮通过后冻结选模记录，再依次运行示范、独立推理、换标定、验证和正式对照。正式对照先完成真值动作、覆盖和候选核对，再做 RGB 与换图两个固定顺序的前向。已有推理记录时复用预测，不二次选模型。可通过 `bash "$E/measure8.sh" comparison` 在原冻结结果上续跑其余指标。分析程序各自为 [metrics8.py](metrics8.py)、[coverage8.py](coverage8.py)、[actions8.py](actions8.py)、[regrasp8.py](regrasp8.py) 和 [detail8.py](detail8.py)。

```bash
"$TRAIN_PY" -Bu "$E/gallery8.py" --full --workers 2
"$TRAIN_PY" -Bu "$E/charts8.py"
"$TRAIN_PY" -Bu "$E/contact8.py"
python -Bu "$E/heights8.py" --base "$R/comparison" --dest "$R/evidence/figures/heights.csv" --write
"$TRAIN_PY" -Bu "$E/decision8.py"
python -Bu "$E/bundle8.py"
python -Bu "$E/publish8.py" --training-log "$R/train.log"
python -Bu "$E/verify8.py" --evidence "$R/evidence" --archive "$R" --decode
```

轻量材料由 `publish8.py` 写入本轮 `$R/evidence`。在本机仓库把该目录复制为 `m8/evidence`，即可使用 `python -B m8/pack8.py` 创建复核包。脚本计算文件哈希，并在新的本地临时目录解压复验。训练权重与大文件不加入 Git。

## 换标定、重渲染、再验证

[示例配置](config/top_focal_103.json)仅将顶视 RGB 的焦距由 1080 px 改为 1112.4 px。下面重渲染示范的 4160 至 4190，含端点。`capture7.py` 沿用同一批关节和被面，不推进动作。`recal8.py` 校验七个时刻的曝光步、被面哈希和姿态，用替换后的固定标定再次推理。该片段单独存档，未参与训练、选模或正式均值。

```bash
alt=$(mktemp -d "$R/alt_XXXXXXXX")
python -Bu "$M/capture7.py" --episodes teacher/tr00 --mode control --ticks 4160 4190 \
  --workers 1 --out "$alt" --calibration "$E/config/top_focal_103.json"
"$TRAIN_PY" -Bu "$E/recal8.py" --capture "$alt/m8-top-103/control-4160-4190/teacher/tr00" \
  --example 4175 --out "$alt/check"
```

实测标定按 M7 的 `cameras.json` 布局更新。可同时替换内参、畸变和固定的 `T_parent_rgb`，设置新版本号。`"$TRAIN_PY" -Bu "$E/recal8.py" --config /path/to/cameras.json --roi 420 0 1080 --out /path/to/calibration.json` 可单独转换完整配置。示例方窗只适用于现有构图。实测机位需用独立标定和训练侧检查确定固定方窗。支持无畸变和前向 Brown 5 / 8 参数。此入口没有验证真实传感器的时延、曝光、材料外观或跨域性能。

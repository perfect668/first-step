# M7 双相机采集与换标定

[四格回放](./evidence/media/rgbd.mp4) · [关键帧](./evidence/cameras/keyframes/) · [完整样本](./evidence/cameras/sample/) · [逐回合索引](./evidence/cameras/episodes.csv) · [逐流指标](./evidence/cameras/streams.csv) · [文件校验表](./evidence/cameras/capture_sha256.json)

双机观察 EnJade 实际执行世界。离线光栅化读取当步的 1,891 个布点、11 个活动关节、夹爪开度、固定头颈角、护理床和机器人模型。原始彩色及 Z 深度不含文字、轨迹或覆盖掩码。机器人不会移动相机去跟随抓点，未保存推演候选副本的图像。动作模型仍读被面真值。没有训练视觉网络、接力控或连接真机。

## 直接使用

从服务器工作目录执行。默认数据保留在服务器，仓库中提供可移植的单帧样本、视频和逐流哈希。环境脚本只设置项目路径，重渲染无需训练环境或 GPU 物理推演。

```bash
cd /root/gpufree-data/silr-enjade
export O="$PWD/results/m7_20261226T1444Z"
export RGBD="${O}_rgbd"
source first-step/m7/env7.sh
python -B "$M/sample7.py" --episode teacher/tr00 --tick 2130 --out "$(mktemp -d)/crossing"
```

读数返回 `sample.npz`、`metadata.json` 和 `cameras.json`。也可把 `--tick 2130` 改为 `--time 17.75`。时间从模拟器物理时钟零点起算，初态 t = 1440 对应 12 s，视频零点在这一帧。查看正式回合可用 `--episode formal/ab00/B` 配合该回合实际存在的物理步。默认拒绝不存在的帧。加 `--available` 逐流选择已到达的最近曝光，输出里同时给出各流的源帧、物理步、采集时刻、到达时刻和年龄。某流此前没有到达的图像时记为缺失，所有流均缺失时抛出异常。多流时刻不同时，各时刻的真值以 `t{物理步}_` 前缀单独保存。

```bash
python -B "$M/sample7.py" --episode teacher/tr00 --series native-1812-2780 \
  --tick 1815 --available --out "$(mktemp -d)/available"
```

独立读仓库中的示例无需 EnJade。以下命令从仓库根目录执行。

```python
import numpy as np
with np.load("m7/evidence/cameras/sample/sample.npz", allow_pickle=False) as x:
    print(x["tick"], x["q"].shape, x["j"], x["gap"], x["phase_next"], x["has_next"])
    print(x["kinect_top_rgb"].shape, x["orbbec_head_depth"].shape)
    print(x["kinect_top_rgb_K"], x["orbbec_head_depth_T_bed_optical"])
    print(x["orbbec_head_depth_in_rgb_m"].shape)
```

## 当前设备及待标定项

所有内参和安装值均为 **provisional**。没有读取到这两台具体设备按分辨率导出的 SDK 标定。下表中的焦距、主点以像素为单位。各路保留原始网格，像素中心为整数。

| 设备与流 | 分辨率 | fx / fy | cx / cy | 设备模式 | 初值依据 |
|---|---:|---:|---:|---:|---|
| Kinect V2 RGB | 1920 × 1080 | 1080 / 1080 | 959.5 / 539.5 | 30 Hz | 任务指定档位，临时俯视构图 |
| Kinect V2 Z | 512 × 424 | 365 / 365 | 255.5 / 211.5 | 30 Hz | 独立红外针孔，量程暂取 0.50–4.50 m |
| Gemini 335L RGB | 1280 × 720 | 596.810 / 599.141 | 639.5 / 359.5 | 30 Hz | 16∶9 水平 94°、垂直 62° 的针孔估计 |
| Gemini 335L Z | 1280 × 800 | 640 / 627.874 | 639.5 / 399.5 | 30 Hz | 16∶10 水平 90°、垂直 65°，量程暂取 0.25–5.50 m |

Gemini 档位依据 [Orbbec Gemini 330 Series Datasheet V1.6](https://www.orbbec.com/wp-content/uploads/2025/06/Gemini-330-series-Datasheet-V1.6.pdf) 印刷页 27、53。视场角与最小工作距离参考页 31、33、37。视场角推得的焦距只适用于当前模拟假设，实际分辨率、裁切与最短距离以后续 H1 导出为准。

| 字段 | 本次值 | 后续应使用的测量 |
|---|---|---|
| 每路 `width,height,fps,fx,fy,cx,cy` | 见上表 | 每台设备在实际工作档位下的 SDK 原始内参 |
| 每路 `distortion` | Brown–Conrady 五项均为零 | 实际模型、系数和方向。支持无畸变、五项或八项有理式 |
| 每路 `time_offset_s,latency_s` | 0 s | 两机时钟相位、曝光和传输延迟 |
| `stereo.T_rgb_depth` | 顶视 +52 mm、头部 +32 mm，沿各自彩色光学 X 轴，平行光轴 | 用 SDK 的深度到彩色刚性变换替换，米制，核对方向 |
| `depth.unit_m,range_m,invalid` | 0.001 m，量程见上，0 无效 | 深度比例、有效量程和缺失码 |
| `mount` | 顶视安装在床坐标，头部安装在 Head_link | 实测床到相机或安装连杆到相机的刚体关系，区分安装与设备内参 |
| `head_joints` | Neck_joint −0.0101607242 rad，Head_joint +0.0642876540 rad | 本次沿用参考角。真机时使用同步编码器和对应 URDF |
| 噪声与缺失 | 彩色噪声、深度噪声、随机失效均关闭 | 可配置 `color_noise_sd`、`noise_sigma_mm`、`dropout_probability`，尚未拟合实物 |

[配置](./config/cameras.json)给出完整数值、来源、版本、启用开关及状态。CareSpace 的 `assets/h1/controller07.urdf` 有随躯干运动的 `Head_link`。`left_camera` 和 `right_camera` 位于手腕。原 `carespace/sensors.py` 和视觉说明采用旧深度相机的安装估计。本次仅将其作为头部安装参考，局部再乘 Rx(−16°) Ry(+10°)，保留固定支架，不继承旧设备光学参数。头颈角沿用 `assets/h1/reference.json` 和该模型初始正解。床面高 0.765 m，顶视光心为 (−0.075, −0.140, 2.820) m，距床面 2.055 m，姿态 diag(−1, 1, −1)。头部安装平移约 (0.09078, −0.04275, 0.07057) m，完整旋转见配置。资源版本、CAD 和蒙皮几何摘要随回合保留。

`T_A_B` 将 B 坐标变换到 A。床系即 M4 世界系，+X 指向脚，−Y 指向假人右侧和机器人，+Z 朝上。光学坐标右、下、前。每次曝光计算

```text
T_bed_headRGB(t)   = T_bed_base × T_base_Head_link(t) × T_Head_link_headRGB
T_bed_depth(t)     = T_bed_RGB(t) × T_RGB_depth
[X, Y, Z]_optical  = T_optical_bed(t) × [x, y, z, 1]_bed
```

彩色与深度独立使用透视投影、近面裁剪以及最近表面的光轴 Z。默认无裁剪、缩放或去畸变。非零畸变按配置反求成像射线，从扩展的针孔平面就近取值，内部尺寸、原点偏移和新 K 写入 `calibration/raster.json`。五项顺序为 k1、k2、p1、p2、k3，八项再接分母 k4、k5、k6。不要把 SDK 的逆向畸变系数直接当成正向系数。非支持模型须先转换。

## 只换标定，沿用同一条实际轨迹

原始配置中 `version` 是目录名。每项更新为可合并的 JSON，必须给新版本号。按从左到右的顺序读取多个文件，后一份可独立更换安装位姿。设备的 `enabled` 可分别打开或关闭。任何校准状态都要附实际来源。同版本、同路径有完整数据时先校验并复用，不覆盖旧结果。校验不一致或已有半成品时停止，保留目录供排查。

**已实测的命令**在工作目录执行，沿用上面的环境。把同一段起提至松爪轨迹的头部 RGB 焦距增加 5%。其他三条流及所有物理状态保持不变。命令按回合参数批量处理，可以给 `--episodes` 传入多个回合或分组目录。切片的起止物理步必须存在于每一条轨迹。

```bash
python -Bu "$M/capture7.py" --mode native --ticks 1812 2780 --episodes teacher/tr00
python -Bu "$M/capture7.py" --mode native --ticks 1812 2780 --episodes teacher/tr00 \
  --calibration "$M/config/head_focal_example.json"
python -Bu "$M/exercise7.py" replace
```

[焦距替换示例](./config/head_focal_example.json) · [顶视 SDK 参数表](./config/kinect_top_sdk_example.json) · [顶视支架](./config/kinect_top_mount_example.json) · [头部 SDK 参数表](./config/orbbec_head_sdk_example.json) · [头部支架](./config/orbbec_head_mount_example.json)

**双回合批量命令也已实测。** 下例先从基础配置采集，再按顺序载入头部 SDK 样表、安装样表、焦距扰动。两个回合分别读自原生完整轨迹和经哈希对照的无损 120 Hz 轨迹。每个回合截取 11 个曝光时刻。经核对，只有头部 RGB 和相应内参发生变化。见[批量演练记录](./evidence/cameras/batch_swap.csv)。

```bash
python -Bu "$M/capture7.py" --episodes teacher/tr00 teacher/tr01 --mode native --ticks 1812 1852 --workers 2
python -Bu "$M/capture7.py" --episodes teacher/tr00 teacher/tr01 --mode native --ticks 1812 1852 --workers 2 \
  --calibration "$M/config/orbbec_head_sdk_example.json" "$M/config/orbbec_head_mount_example.json" \
  "$M/config/head_focal_example.json"
python -Bu "$M/catalog7.py" --batch-check
```

还实测了从新目录重新生成相同参数版本，避免走已有结果的复用分支。两段各 11 组时刻，共 88 张图像。两份输出各有 16 个内容文件，包含图像流、深度分块索引、标定、场景、逐时刻索引和动作标签。32 个文件的 SHA-256 均和第一次同版本结果一致，运行时间记录单独保留，不参与内容比对。命令最后打印新目录。

```bash
cd /root/gpufree-data/silr-enjade
export O="$PWD/results/m7_20261226T1444Z"
source first-step/m7/env7.sh
P=$(mktemp -d "$PWD/results/m7_recal_XXXXXXXX")
python -Bu "$M/capture7.py" --out "$P" --episodes teacher/tr00 teacher/tr01 \
  --mode native --ticks 1812 1852 --workers 2 \
  --calibration "$M/config/orbbec_head_sdk_example.json" \
  "$M/config/orbbec_head_mount_example.json" "$M/config/head_focal_example.json"
echo "$P"
```

以上 SDK 样表为可运行的临时数值，需用实际导出值填写。分别把实测相机参数和安装变换按样表写入文件后，可以执行以下批量命令。最后一份文件中使用全新版本名。省略 `--ticks` 会包含每回合的末尾及失败段。

```bash
python -Bu "$M/capture7.py" --mode control --episodes teacher formal \
  --calibration /path/to/head_sdk.json /path/to/head_mount.json --workers 4
```

重渲染只读源轨迹与场景。程序依赖 Linux、Python、NumPy、SciPy、Pillow、g++、原有 CareSpace 资产、FFmpeg/ffprobe、zstd 及 libzstd。数据根路径可以用 `--source` 和 `--out` 更换。SHA 复核通过后再移动归档。不同标定、原生帧率和控制帧率的同一初态始终保留原来的 `split`。

## 数据结构

每个采集目录位于 `$RGBD/<标定版本>/<模式或模式-起点-终点>/<回合>`。例如 `rig-v2/control/teacher/tr00`。完整物理记录只存一次，按相同回合键关联到 `$O`。相机图像与仿真监督分开，所有叠加标记仅进入审核目录。

| 文件 | 内容 |
|---|---|
| `observations/*_rgb.mp4` | 每台一个 H.264 文件，CRF 16、BT.709、4∶2∶0，有损压缩，无叠字。帧次序严格等于该流索引 |
| `observations/*_depth.zst` 和同名 JSON | 未拉伸的 uint16 小端光轴 Z。0 表示无有效表面，当前有效码乘 0.001 得米。每 16 帧独立分块，无损，带偏移、长度和原始块哈希 |
| `frames.csv`、`index.npz` | 每路帧号、采样序号、曝光时刻、到达时刻、实际物理步、状态行及量化误差 |
| `available.csv` | 每个控制时刻能读到的最新源帧、物理步、年龄和缺帧标记。不会向未来取帧 |
| `calibration/cameras.json`、`raster.json` | 每台设备及每路完整配置与内部栅格记录 |
| `calibration/poses.npz` | 每路独立 K，按 `tick` 查 `T_bed_optical` 及其逆变换，另含基座、安装连杆和固定头颈角 |
| `calibration/scene.json` | 场景配置、初始状态、资产哈希、网格拓扑、UV、材质、光照、生成器版本和编码器版本 |
| `labels/state.npz`、`state.csv` | 控制前的关节、开度、绑定点、工作点、当前及下一段、下一目标和实际到达、动作标签和布点哈希。在线示范另存学生与教师输出 |
| `labels/source.json` | 划分、原轨迹位置、网格和动作等源文件 SHA-256 |
| `capture_complete.json` | 四路帧数和大小、逐流摘要、渲染及写盘时间、目录内每个文件的哈希 |

动作归档的 `motion.npz` 按 120 Hz 保存状态。完整布点在 `raw.npz` 或 `q120.zst`，后者按 float32 位模式逐时刻差分后分字节平面无损压缩，解码见 [clock7.py](./clock7.py)。`frames.npz` 另存每 5 步的布点、速度与机器人状态。图像序列从自然落被后的 S0 开始。初始化超时的回合仅有最后一个诊断时刻。S1 及其后续动作沿用真实连续轨迹。更新任务前的早期回合只留了 24 Hz 布点和 120 Hz 运动记录，补齐方法见本页数据验收。

控制模式覆盖 t = 1440 至本回合最后一帧，步长为 5。四路在同一个仿真状态曝光，时间戳 t/120 s。动作标签用 t 的状态对应 t+5 的目标和实际到达。原日志的 `phase` 为刚结束的阶段，`phase_next` 是下一条指令所在阶段。`has_next` 为假时 `action_end` 为 −1，下一条目标和位移填 NaN。原生模式中的非控制时刻保留该时刻的网格真值且不捏造下一条控制命令。切片末尾若原轨迹仍有后续动作，仍可由源轨迹查询。

原生模式按每路的 n/f + offset 排定曝光时刻，取最近的物理步并记录量化误差，可用时刻取该步时间与曝光加延迟的较晚者。当前 30 Hz 初值正好每 4 步曝光。控制器若使用这些图像，只能选择到达时刻不晚于控制时刻的最新帧。两个采样网格每 20 个物理步才重合一次。两种模式均在 `frames.csv` 留下索引。相机记录没有接入本轮控制器。

深度解码见 [streams7.py](./streams7.py)。块首帧使用水平与竖直差分，后续帧在空间差分和相邻帧差分中选择非零项较少的一种。所有算术均按 16 位取模，再用 ZigZag、低高字节分离和 Zstandard 压缩。完成写盘后重新解码整块、比较无损前后的摘要。彩色编码后逐帧读回 PTS 检查顺序与帧数。

[配准代码](./geometry7.py)按深度 K 和畸变反投影，用 `T_rgb_depth` 移入 RGB 光心，再按彩色投影模型写到 RGB 像素。多个点落在同一像素时取最近的正 Z，空洞用 NaN。仅对同时刻的两路执行此操作，不补缺失区域。`*_depth_in_rgb_m` 为 float32 米，使用 RGB 内参。配准不能恢复另一光心看不到的表面。原始深度保持独立。

[配准预览](./evidence/cameras/registered.jpg) · [换焦距前后](./evidence/cameras/focal.jpg) · [关键时刻遮挡](./evidence/cameras/visible.csv) · [床角支撑像素](./evidence/cameras/corners.csv)

## 同步、遮挡和几何验收

### 完整回合 tr00

[四格视频](./evidence/media/rgbd.mp4)按真实仿真时长播放，四路全部来自 `teacher/tr00`。每路从物理步 1440 到 5230，共 759 帧，24 Hz，31.625 秒，缺帧 0，流间时间差 0，图像到相应控制时刻的时间差 0。伪彩色只用于看深度，黑色是无效值。视频中每格的缩放和偏移见[预览变换](./evidence/cameras/preview_transforms.json)。单帧样本保留原始网格。

[单回合容量试验](./evidence/cameras/first_episode.json)包含彩色、深度、逐帧标定、状态标签和索引。四路图像按未压缩 RGB8 和 Z16 计约 8.70 GB，压缩归档 124,993,701 字节。创建场景 4.04 s，渲染 511.11 s，编码和写入 17.72 s，尾帧刷盘及读回检查 18.93 s，总耗时 551.92 s，约 1.38 组四路画面每秒。CPU 批量工作进程的时长可相互重叠，不能将它们相加当成实际等待时长。上述时间均未计入动作决策。

[姿态核验](./evidence/cameras/mounts.json)逐帧比较批量正解与 H1 原关节链正解。顶视安装无变化，头部相对首帧最大平移 0.379 m、最大转角 50.02°，共有 626 种不同姿态，正解矩阵元素的最大绝对差为 1.11 × 10⁻¹⁶。顶视 RGB 首帧床头中心投影横坐标 1521.84，床尾 477.05，假人右小腿投影纵坐标 560.46，低于中线数值 613.08，因而在中线上方。头部首帧右小腿及右夹爪中心投影约为 (665,329)、(699,617)。这些位置只核验构图方向，进入画幅的点仍可能被遮挡。

[12 个关键时刻的逐点评估](./evidence/cameras/visible.csv)中，越沿 t = 2130 时头部 RGB 有 115 个材料点被手臂、腕部或夹爪遮挡。首次松爪 t = 2775 时，顶视 RGB 中两个绑定点均被腕部挡住，头部 RGB 能看到其中一个，另一个被夹指挡住。二次闭合 t = 4175 时，头部 RGB 可见两个绑定点，顶视 RGB 一个被夹指挡住、另一个落在像素间。提起折边 t = 4355 时，头部 RGB 有 201 个材料点被机器人挡住。在抽查的时刻未发现床栏挡住被面材料点。遮挡和被面自遮挡都保留，表中分别记录总数、视野内数量、被挡数量、可见数量和夹持点状态。

### 可见点与深度

[检查程序](./camera_check7.py)用独立的[双精度射线求交](./visible7.cc)重建最近表面，先在连续投影位置要求射线命中该物体且深度误差不超过 0.02 mm。再检查取整后像素是否命中该点的邻接三角面，床垫则要求命中同一顶面。通过检查且深度有效才能计入常规统计。未通过的点保留在[逐射线数据](./evidence/cameras/rays.npz)。这项验收衡量仿真内部的可见性、栅格化和位姿一致性，不能用来估计实机标定误差。

[分项统计](./evidence/cameras/projection.csv)中的像素误差指连续投影与实际采样像素中心的欧氏距离。下表分别列出被面与夹指的可见样本数，以及第 95 百分位误差。Z 误差比较原始深度码与**同一像素中心射线**的独立交点。彩色没有实测 Z，光栅化的浮点深度缓冲仅用于验算，未当作深度传感器输出。

| 流 | 夹指样本 | 被面样本 | 夹指 / 被面像素误差 P95 | 夹指 / 被面同射线 Z 误差 P95 |
|---|---:|---:|---:|---:|
| 顶视 RGB | 1,879 | 17,023 | 0.575 / 0.601 px | — |
| 顶视 Z | 758 | 16,802 | 0.533 / 0.606 px | 0.4765 / 0.4741 mm |
| 头部 RGB | 1,933 | 10,411 | 0.589 / 0.600 px | — |
| 头部 Z | 1,895 | 9,848 | 0.580 / 0.604 px | 0.4841 / 0.4730 mm |

如果直接把取整后深度与原三维顶点的 Z 比较，还会引入面倾角和有限像素尺寸的影响。顶视夹指、被面误差 P95 分别为 4.045、6.616 mm，头部分别为 2.087、2.789 mm。两种误差已分列为 `cell_error_mm` 和 `marker_error_mm`。

床的精确边角处，最近整数像素很容易落到床外。严格取整时，顶视 RGB、Z 各有 0 个角点通过，头部 RGB、Z 分别通过 3、2 个。为此分别报告[角点邻域统计](./evidence/cameras/corners.csv)。只对连续射线未被遮挡的角点，在 3 × 3 像素内另找最近的同一床垫顶面。顶视 RGB、Z 分别能找到 30、28 个，像素误差 P95 为 1.119、1.210 px。头部 RGB、Z 分别为 8、7 个，P95 为 1.396、0.971 px。两路原始 Z 同射线误差 P95 分别小于 0.001 mm 和 0.396 mm。床角内侧 6–30 mm 的固定检查点见 `corner_patch`，与上述角点分开。

### 两机原生 30 Hz 与单路焦距替换

[替换结果](./evidence/cameras/replacement.json)覆盖 tr00 的 1812–2780 步，共 243 次曝光，每 4 个物理步一帧。四路各 243 帧，无缺帧，采样网格量化误差为零。与 24 Hz 控制网格重合的 49 个时刻两机 Z 均逐值相同。194 个控制时刻按[实际到达索引](./evidence/cameras/native_available.csv)取图，取到的源帧落后 0、1、2、3 个物理步的次数依次为 49、48、48、49，最大 25 ms。没有使用未来图像。

只改变头部彩色焦距，fx / fy 从 596.810 / 599.141 变为 626.650 / 629.098 px。243 张头部彩色画面全部改变，每通道绝对差均值为 13.039 个灰阶。顶视彩色压缩文件、顶视 Z、头部 Z、曝光索引、逐帧位姿、物理轨迹和动作标签均保持一致。原始数据与改动版分别保存。

### 分开启停、实际读帧和延迟检查

可以用以下命令在服务器复验。第一项只测试计算，第二项用 tr00 在临时目录内渲染，结束后自动清理。第三项从已完成归档顺序解码，逐流与随机跳帧读取结果对比，包含片头、片尾、中段、深度分块边界及 H.264 关键帧间隔附近的图像。

```bash
python -B "$M/test_sensors7.py"
python -Bu "$M/test_recalibration7.py"
python -Bu "$M/seek7.py" --suite --archive "$RGBD" --out "$(mktemp -d)/readback.csv"
```

[临时配置试验](./test_recalibration7.py)的参数仅用于测试软件。第一次只开顶视，深度单位改为 0.5 mm，无效码改为 65535。三个时刻的无效区域与原始毫米图逐像素相同，有效区域换算后相差不超过 0.5 mm。第二次只开头部，彩色使用 15 Hz 加 15 ms 相位，深度使用 30 Hz 加 100 ms 延迟，同时启用非零畸变、噪声与随机深度缺失。13 个不同物理时刻对应 4 次彩色和 9 次深度曝光。第 1815 步无图像到达，第 1820 步只有来自第 1818 步的彩色，第 1830 步最近的图像来自第 1826 步的彩色和第 1816 步的深度。读取脚本分别返回两份被面，不把异步帧当作配准对。两种测试都通过了同版本重复调用的文件摘要检查。测试参数没有进入正式数据。

[逐帧跳读校验](./evidence/cameras/readback.csv)覆盖 6 个控制回合和 3 段原生采样。程序[逐流顺序解码并抽查跳读](./seek7.py)，在同一台服务器上比较解码后的 RGB8 和 Z16 原始字节。仓库内的第 2130 步单帧样本可直接与四条解码摘要核对。不同平台使用的颜色转换库或舍入规则可能不同。归档以编码文件的 SHA-256 为准。

### 直接看闭合时的传感器图像

[首抓画面](./evidence/cameras/closures/ab02-B-1.png) · [同一回合的重抓画面](./evidence/cameras/closures/ab02-B-2.png) · [全部 30 次闭合的画面](./evidence/cameras/closures/) · [逐流裁切参数与摘要](./evidence/cameras/closures/views.csv)

[读取程序](./contact_views7.py)对 30 次实际闭合分别从正式控制归档解码四路画面，共 120 个原始分辨率的局部窗口。每个窗口从该流自己的光学模型投影夹爪工作点，以该点居中并限制在画幅内。窗口大小为 320 × 224 px，不缩放、不配准、不填遮挡。该操作只用于离线复核，既没有让相机跟踪抓点，也没有更改原始流。表中 `left,top` 给出原帧左上角偏移，裁切后主点等于原主点减去这两个值，焦距、畸变和相机位姿不变。

[像素与变换](./evidence/cameras/closures/pixels.npz)按 CSV 的 `index` 行号取数。彩色为视频解码后的 RGB8，深度为无损的 Z16。两者均无叠字。每个 `<stream>` 对应一个数组，另有 `<stream>_K` 和 `<stream>_T_optical_bed`。所有原图、逐帧参数及未裁切的记录仍以服务器归档为准。网页“看截面”中点击“双机画面”可在两套资料之间切换。截面图合并了六个初态中完全相同的首抓几何，传感器图按 A、B、C 各自的实际视频读取。

这里用仿真几何估计成像尺度。在工具 X = 0 处保持选定边的工具 Y 不变，分别投影指尖平面上的 Z = 0 和选定边的 Z，量两点的像素距离。这个投影长度不代表能看见的轮廓宽度，也没有将它当作可见标注。真实的指尖、自遮挡和配准空洞都可能使判断更难。相应的像素长度和轴向光学 Z 差见 `projected_px` 与 `delta_optical_z_mm`。

例如 [ab02 网络组重抓](./evidence/cameras/closures/ab02-B-2.png)，第 4125 步中心深度 0.326 mm，在顶视彩色、顶视深度、头部彩色和头部深度上的理论投影长度依次为 0.155、0.053、0.125 和 0.126 px。网页放大有助于查看动作，无法直接量出这样的亚像素余量。对应的[夹爪几何图](./evidence/closeups/ab02-B-2.jpg)从实际关节和被面得到。

正式对照中实际绑定的 24 次闭合，四路共 96 个理论投影长度均小于 1 像素。这 24 次中包含同一初态共享的首抓。下表对每路的 24 个投影取统计量，单位为原始像素，未把闭合次数当作独立初态数。投影短于 1 像素只说明直接读量困难，不能推出传感器完全没有可用的线索。

| 流 | 最小值 | 中位数 | 最大值 |
|---|---:|---:|---:|
| 顶视彩色 | 0.056 | 0.186 | 0.685 |
| 顶视 Z | 0.019 | 0.063 | 0.232 |
| 头部彩色 | 0.044 | 0.212 | 0.718 |
| 头部 Z | 0.045 | 0.222 | 0.750 |

从仓库根目录可读出同一步的未标注窗口。

```python
import csv
import numpy as np
from pathlib import Path

p = Path("m7/evidence/cameras/closures")
with (p / "views.csv").open(encoding="utf8") as f:
    row = next(r for r in csv.DictReader(f)
               if (r["case"], r["group"], r["grasp"], r["stream"])
               == ("ab02", "B", "2", "orbbec_head_depth"))
with np.load(p / "pixels.npz", allow_pickle=False) as a:
    i, key = int(row["index"]), row["stream"]
    print(row["tick"], a[key][i].shape, a[key + "_K"][i])
    print(a[key + "_T_optical_bed"][i])
```

### H1 外观

[材质配置](./config/cameras.json)的 `render.h1_finish` 为双臂外壳指定白色 (242,243,241)，左右腕部连接件指定黑色 (23,24,26)，两侧夹爪本体和夹指指定黑色 (19,20,22)。[材质代码](./appearance7.py)只设置 CAD 顶点的颜色通道。原 H1 运动学、碰撞体、抓取窗口、橙色被子和灰白格病号服均保留。传感器画面、辅助相机和动作回放都读取这套材质。

[外观复核](./evidence/cameras/material.json)覆盖 24 个指定连杆。修改前已采集的 14 个控制时钟回合和 2 段原生时钟轨迹共 9,544 组时刻，均使用原轨迹重新出图。修改前后各组的两路彩色数据均有变化，两路深度、时间索引、相机外参和动作标签的 SHA-256 一致。详见[逐项校验表](./evidence/cameras/material_check.csv)。审核页、模型演示与正式索引仅使用白色双臂、黑色连接件和黑色夹爪版本。

## 120 Hz 轨迹如何补齐

[保留记录](./evidence/retention.json)涵盖 48 个训练和 4 个验证教师回合，共 148,982 个物理时刻。任务更新时，部分教师轨迹已按早期方案保留 24 Hz 完整状态、120 Hz 关节与夹爪，以及原始 120 Hz 数组的 SHA-256。只为缺少的时刻补齐布点。

| 来源 | 回合数 | 核对方式 |
|---|---:|---|
| 原始完整 `raw.npz` | 1 | tr00 与 M5 原始 SHA-256 相同 |
| 直接记录 `q120.zst` | 8 | 原始浮点位置无损编码，逐帧解码比对 |
| M6 正式 A 组 | 2 | tr01、tr02 与 −10、−20 mm 对应的原始归档摘要完全相同 |
| 仅保留初始化末帧 | 2 | tr10、tr16 初态超时，未启动夹取，末帧等于唯一控制记录 |
| 由实际运动日志恢复 | 39 | 所有控制时刻的位置和速度逐值相同，复原整份原始 120 Hz 数组的 SHA-256 完全相同 |

[恢复程序](./recover7.py)只按原有逐步工作点、夹爪开度和已发生的绑定与释放事件推进。没有再做选点、策略查询、控制器推理、训练或更新评分。每 5 步与原记录逐项比对，最后把全部位置、速度和运动字段按原顺序重建原归档并校验哈希。校验合格才存入补齐的布点。其余学生试验、纠偏、验证、预检和正式回合在运行时已保存完整物理步的成像所需状态。后续只更换相机参数不需要进行此步骤。

## 全批数据验收

本次 [逐回合清单](./evidence/cameras/episodes.csv) 覆盖 152 个实际执行回合和 6 段额外原生采样。前者按 24 Hz 保留动作前画面和最终状态，后者按 30 Hz 重采已有轨迹，包括替换焦距的版本。原生重采不增加训练初态或对照分母。所有图像均能追溯到原回合、标定版本、曝光物理步和数据划分。

| 来源 | 回合 | 任务未通过 | 物理时刻 | 四路同步时刻 | 图像张数 | 体积 GiB | 渲染 h | 编码与写入 h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 规则示范 | 52 | 43 | 148,982 | 29,838 | 119,352 | 4.47 | 5.76 | 0.20 |
| 单回合开发 | 3 | 2 | 11,098 | 2,222 | 8,888 | 0.33 | 0.43 | 0.01 |
| 在线模仿 | 48 | 41 | 133,258 | 26,690 | 106,760 | 4.02 | 5.04 | 0.17 |
| 验证 | 28 | 19 | 101,683 | 20,359 | 81,436 | 3.04 | 3.81 | 0.12 |
| 推演预检 | 3 | 0 | 11,018 | 2,206 | 8,824 | 0.34 | 0.41 | 0.01 |
| 正式对照 | 18 | 14 | 53,563 | 10,727 | 42,908 | 1.58 | 2.00 | 0.07 |
| 控制合计 | 152 | 119 | 459,602 | 92,042 | 368,168 | 13.78 | 17.44 | 0.59 |

任务未通过包括初始化超时、夹空、碰撞、无可行重抓点、覆盖未达标或运动失败。全部保留在数据集中。未通过任务的 119 个回合也通过了相机完整性检查。表中各类回合可能使用相同初态，不能相加当作独立测试结果。tr10 和 tr16 两个初态在规则示范和在线模仿中均出现初始化超时，合计 4 个回合，各保留一个诊断时刻。

统计按各回合 CPU 进程的实测时长求和。控制模式的场景初始化为 0.14 h，结束编码与读回为 0.64 h，进程耗时合计 18.81 h。并行进程的时段会重叠。额外原生采样为 530 组、2,120 张图像，含两段 243 帧比较和四段 11 帧检查。共渲染 392.44 s，编码与写入 13.06 s。

两个采样模式共有 **370,288 张图像**、14,892,319,629 字节（13.87 GiB）。这是已登记回合的文件大小，包含索引、位姿和标签。四条流的实际帧数与预期逐一吻合，无缺帧。当前配置的曝光时刻和实际采样物理步间的最大误差为 0 s。30 Hz 的曝光与控制时刻之间另有 0–25 ms 的差值，详见[原生模式索引](./evidence/cameras/native_available.csv)。逐流记录见 [streams.csv](./evidence/cameras/streams.csv)，分组统计及时间见 [summary.json](./evidence/cameras/summary.json)。

逐时刻使用 M5 原始逐次正解重建基座、头部、夹爪和两台设备的彩深光心，独立对照批量计算保存的外参。两个模式中，顶视变换最大元素差为 0，头部相机为 1.11 × 10⁻¹⁶，工作点为 2.22 × 10⁻¹⁶。这些值是 4 × 4 位姿矩阵各元素的绝对差，只用于仿真一致性检查。顺序解码与随机跳读比较了 36 条图像流的 280 帧，解码数据逐字节一致。

控制归档中共有 15,140 条网络输出记录，其中 15,139 条对应实际下一步。若预测后出现逆解等失败，保留网络尝试，后续动作与实际到达留空。例如 validation/online6500/va00 有 228 次网络输出，实际向前执行了 227 步。在线模仿的 6,886 次查询中 6,605 条标签有效，正式回合的教师查询为 0。程序按物理步核对每条索引、网络输出、教师有效位和纠偏标签。

全部当前采集位于服务器数据盘的 `rig-v2` 和 `head-focal-105-v2`。历史配色的两套中间记录 `rig-v1` 与 `head-focal-105` 在校验后转存到系统盘 `/root/m7-rgbd-20261226T1444Z/`，原目录留有链接。系统盘可能随实例重建而清空。正式数据的读取、审核与重渲染均不依赖这两套历史画面。完整重采需要按实测体积另留输出空间。若数据盘不足，可通过 `--out` 选择另一块可写的数据盘。

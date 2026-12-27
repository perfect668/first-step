# 一张顶视 RGB 导出被面

输入为未标注 RGB 图和一份固定相机标定。运行时另需已训练的 `visual.pt` 和 [DINOv2 ViT-S/14 原权重](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth)。服务器上的 `M8_single.zip` 已将上述文件、三个推理源文件和一张示例图放在同一目录。压缩包不带轨迹、标签、动作网络或仿真环境。

已测 Python 3.11、PyTorch 2.7.1+cu128、NumPy 1.26.4、OpenCV 4.11.0。已安装兼容依赖时无需联网。先在解压目录检查 `sha256sums.txt`，然后执行下列命令。

```bash
sha256sum -c sha256sums.txt
python -B infer8.py --rgb frame.png --calibration calibration.json --weights visual.pt --dino dinov2_vits14_pretrain.pth --out result --benchmark 120
```

脚本优先使用 CUDA，也支持 `--device cpu`。CPU 全精度结果可能与 CUDA BF16 有数值差异。省略 `--benchmark` 只做一次推理。使用新的输出目录可保留已有结果。

| 文件 | 内容 |
|---|---|
| `mesh.npz` | `vertices` 为床坐标系 1891 × 3 米制坐标，`faces` 为 3600 × 3 零基三角面，`ids` 为原始材料编号，另存 `camera`、`K`、`T_bed_optical` |
| `blanket.obj` | 同一顶点顺序的三角网格，OBJ 索引从 1 开始 |
| `overlay.png` | 去畸变 RGB 上投影的全网格，含被其他物体或被子自身挡住的部分 |
| `receipt.json` | 输入、标定和权重哈希，设备、首帧用时及可选热机计时 |

也可在同一进程中反复使用实例。每次调用仅接收 H × W × 3 的 `uint8` RGB 数组，不依赖前一张图片。

```python
from infer8 import Estimator, get_image

model = Estimator("visual.pt", "dinov2_vits14_pretrain.pth", "calibration.json")
bed_m, camera_m = model.predict(get_image("frame.png"))
print(bed_m.shape, model.faces.shape)
```

随包标定是仿真临时值。画幅 1920 × 1080，光心按像素中心定义。`roi` 依次为左、上、方窗边长，预处理为 392 方图。`K392` 必须与固定裁剪矩阵乘 `K` 一致。`T_bed_optical` 把相机坐标变换到床坐标，+X 朝脚端，−Y 朝机器人，+Z 向上。替换内参、镜头畸变或机位后先固定新区间、重新渲染并验证。单张图像不能确认夹持牢固程度。

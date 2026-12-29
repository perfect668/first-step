# M9.3-RGBD · H1 右臂掀被与回盖

运行的是 [bf271bb](https://github.com/perfect668/first-step/commit/bf271bb1a3dce7844bc706847bb77e3c6f5b5159)，[ac6749b](https://github.com/perfect668/first-step/commit/ac6749b3daca726ce3b86c88fa18148f26f0d6a7) 在首个正式回合前封存了代码、权重、标定和初态。[首个改善与单目误报视频](evidence/media/rgbd_00.mp4) · [头部相机首次增加接管](evidence/media/rgbd_11.mp4) · [试提首次纠正空爪误报](evidence/media/rgbd_05.mp4)

**20 个不同的初始铺放，每个铺放各运行 4 组。** 首次把实抓的被子无相交地交给动作网络，G0 至 G3 依次为 1、16、19、19。按原 M5 检查，没有回合通过完整掀盖任务，合计 0/80。四个预定配对的主指标都没有退步样本。若单看 S1，初态 00 的 G1 达标而 G2 未达标。两者在此之前都已经发生夹指相交。

[一页结果](RESULTS.md) · [复核记录](AUDIT.md) · [闭环定位与失败过程](ONLINE.md) · [四组离线复核页](review.html) · [是否应改抓取窗口](GRIP.md) · [逐回合 CSV](evidence/summary/episodes.csv) · [配对明细](evidence/summary/pairs.csv) · [夹空原因](evidence/summary/window_breakdown.csv) · [全部视频目录与摘要](evidence/summary/movies.csv)

在 GitHub 上可以直接查看三张夹指截面图，分别是[刚过指尖就绑定](figures/12-g0-minus8.png)、[视觉判持被但实际夹空](figures/13-g2-plus8.png)和[边点在窗口内但相邻布面与夹指相交](figures/17-g2-plus8.png)。

打开本地 `review.html` 可按初态、分组和物理事件定位视频，检查原图、验抓轨迹、夹指截面及碰撞和落稳。请保留同级的 `evidence` 目录。GitHub 文件页只展示网页源代码。仓库带有 7 个重点初态的影片和全部 20 个初态的数值、夹指截面及影片索引。服务器和本机完整版有 20 部影片。视频为统一床侧、俯视及夹口复盘视角，控制器只接收各自允许的传感器输入。画面中的真实材料编号仅用于审核。

| 重点回合 | 建议查看的位置 |
|---|---|
| [00 首次改善](evidence/media/rgbd_00.mp4) | 第 1815 步，G0 夹空却判持被，三种深度方案都实际抓到。后续仍有失败。 |
| [11 头部增益](evidence/media/rgbd_11.mp4) | G1 擦边夹空。G2 和 G3 两次实抓与释放，第二次松手后逆解失败，未到 S2。 |
| [05 纠正误报](evidence/media/rgbd_05.mp4) | G2 第二次夹空继续调用网络，G3 在原轨迹试提后终止。该初态的 S0 未达标。 |
| [01 漏报恢复](evidence/media/rgbd_01.mp4) | 第 5420 步实际单点 1863。G3 恢复了持被判断，但材料类型和编号仍有误。 |
| [03 重抓后相交](evidence/media/rgbd_03.mp4) | 绑定 1864、1865，起提后第 5425 步首次指被相交。 |
| [12 极浅绑定](evidence/media/rgbd_12.mp4) | G0 夹入约 0.003 mm 就绑定，视频中显示 +0.00 mm。 |
| [17 抓到但未通过](evidence/media/rgbd_17.mp4) | G2 在第 1814 步已相交，闭合时浅端夹入 1.326 mm。 |

## 方法与证据

本目录只做 EnJade 连续仿真。假人、照护床、H1 右臂、AGX 夹爪、1.80 m 被子及原轨迹继承上游。执行端按原 M5 几何绑定计实抓。该结果不能说明真机摩擦、夹力、抗撕裂或防滑性能。

- [预先固定的 20 个铺放](evidence/placements.csv)和[去重记录](evidence/dedup.json)
- [方法、盲区与统计口径](PROTOCOL.md) 和[视觉校验与开发记录](VALIDATION.md)
- [四输入离线定位结果](OFFLINE.md)与[逐帧复算清单](evidence/summary/recount.csv)
- [耗时和显存](TIMING.md)及[传感器与控制器逐帧回放](evidence/summary/rerender.csv)
- [配置](config.json)、[单回合](online93.py)、[有限队列](batch93.py)、[独立评分](evaluate93.py)、[配对审计](paired93.py)
- [复核和复跑说明](REPRODUCE.md)与[执行入口](reproduce93.sh)

| 组 | 控制器能看到的图像 | 判抓 |
|---|---|---|
| G0 | 顶视 RGB | 原 M9 丙组 |
| G1 | 顶视 RGB-D | 原 M5 |
| G2 | 顶视与头部 RGB-D | 原 M5 |
| G3 | 顶视与头部 RGB-D | 同一次原闭合，再独立试提复核 |

VH 只在离线对照中使用顶视 RGB 和头部 RGB-D。四组关闭扰动和 MPPI。主指标是首次调用 `to_knee` 时实抓、估计持被同时成立且到该步为止夹指与被面无相交。未到达按未通过。整轮由原 `m5/checks.py` 另行验收。

## 复跑入口

核对已交付的证据包时，在仓库根目录运行 `python -B m9_rgbd/verify93.py`。从头重跑仿真时，在下列上游仿真工作区根目录执行。完整复跑使用发布时随附的 `evidence/freeze.json` 对照可执行文件哈希，按[同一清单](evidence/placements.json)原样复核。一次只指定一个新的结果目录，避免污染封存结果。

```bash
cd /root/gpufree-data/silr-enjade
RUN93=m9_rgbd_replay01 JOBS93=6 bash first-step/m9_rgbd/reproduce93.sh all
```

`resume` 从相同输入和冻结记录续跑未完项。`review` 复核已归档的完整配对。复跑依赖同一服务器的 M7、M8、M9、EnJade、相机资产、权重与环境。原始轨迹不随 Git 分发。详见 [env.sh](env.sh)、[上游文件清单](base.json) 和 [inventory.py](inventory.py)。

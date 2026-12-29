# M9.3-RGBD · H1 右臂掀被与回盖

本目录只做 EnJade 连续仿真。假人、照护床、H1 右臂、AGX 夹爪、1.80 m 被子及原轨迹继承上游。执行端按原 M5 几何绑定计实抓。该结果不能说明真机摩擦、夹力、抗撕裂或防滑性能。

- [预先固定的 20 个铺放](evidence/placements.csv)和[去重记录](evidence/dedup.json)
- [方法、盲区与统计口径](PROTOCOL.md) 和[视觉校验与开发记录](VALIDATION.md)
- [四输入离线定位结果](OFFLINE.md)与[逐帧复算清单](evidence/summary/recount.csv)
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

在同一套上游仿真工作区根目录执行。完整复跑使用发布时随附的 `evidence/freeze.json` 对照可执行文件哈希，按[同一清单](evidence/placements.json)原样复核。一次只指定一个新的结果目录，避免污染封存结果。

```bash
cd /root/gpufree-data/silr-enjade
RUN93=m9_rgbd_replay01 JOBS93=6 bash first-step/m9_rgbd/reproduce93.sh all
```

`resume` 从相同输入和冻结记录续跑未完项。`review` 复核已归档的完整配对。复跑依赖同一服务器的 M7、M8、M9、EnJade、相机资产、权重与环境。原始轨迹不随 Git 分发。详见 [env.sh](env.sh)、[上游文件清单](base.json) 和 [inventory.py](inventory.py)。

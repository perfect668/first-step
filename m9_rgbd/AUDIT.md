# M9.3-RGBD 复核记录

[一页摘要](RESULTS.md) · [夹口复核](GRIP.md) · [闭环失败顺序](ONLINE.md) · [复算命令](REPRODUCE.md)

## 版本和范围

实际运行代码为 [bf271bb](https://github.com/perfect668/first-step/commit/bf271bb1a3dce7844bc706847bb77e3c6f5b5159)，测试前的封存提交为 [ac6749b](https://github.com/perfect668/first-step/commit/ac6749b3daca726ce3b86c88fa18148f26f0d6a7)。[冻结记录](evidence/freeze.json) 的 SHA-256 为 `20d12939a5f9932ff136b98f592c4761dcaef1bc1c29805bd5c7c3ad16946053`。执行端所在服务器使用上游代码的文件镜像。复核了基线的 186 个文件、本次 30 个实验源文件和 23 项封存前证据。封存后的分析代码用来读存档和做对照，未替换在线判据。

2026 年 12 月 29 日，按 UTC 计，10:02:31 封存，10:09:52 开始首回合，14:13:41 正式队列结束。20 个初态均与已有 198 条记录按种子和位姿去重。每个初态完整运行四个分支，遇原终止条件停止。共 80 次完成记录，技术中断 0，额外尝试 0。两个未通过 S0 的初态 05、12 保留在分母内。[尝试清单](evidence/summary/attempts.csv) · [初态清单](evidence/placements.csv) · [上游环境](evidence/inventory.json)

三次回合外的工具错误均已修正，原始日志保留在本次 `Z/logs`。冻结前离线短测 `offpilot` 遇到 C 接口的缓冲区类型不匹配，修复后 `offpilot2` 在训练、验证样本上完成，随后处理全量存档。评分完毕后制作叠图的 `plates` 命令漏选输入范围，参数检查立即退出，改用 `--all --overlays-only` 后 `plates_all` 成功。首次运行完整复核入口 `full_review` 时，校验程序尝试将 CSV 布尔文本 `False` 直接转换成整数而退出。现按布尔文本与 JSON 的 0 / 1 标记严格比对，重新运行 `review_records`。上述修复都没有改动已封存的仿真、回合记录或分数。

## 独立检查

| 检查 | 数量与结果 | 复查入口 |
|---|---|---|
| 同铺放四组 | 共 120 对，S0、工具、关节及公共原图一致。G2/G3 的 20 次首抓和 17 次实际到达的重抓在闭合前缀上相同 | [配对](evidence/summary/checks.csv) · [试提上下文](evidence/summary/online/probe_context.csv) |
| 整段控制回放 | 12,114 次曝光、48,456 幅原生图像，重渲染均与原始摘要一致。1,518 次另有无损原包，逐像素一致。复算先验与重建，控制器发出的 36,137 条命令及观测决策与记录一致 | [回放](evidence/summary/rerender.csv) |
| M5 评分与 M7 调用 | 自 S0 起 277,245 个 120 Hz 位置采样点，147 个已到达的落稳窗口，10,668 次网络输入输出，80 份结果均通过复核 | [回合](evidence/summary/reaudit.csv) · [落稳](evidence/summary/online/settling.csv) |
| 夹口和相交 | 128 次闭合、62 次双点，按材料端点重建三截面，186 个双点绑定截面与独立几何计算相符。分掀开与回盖定位 62 个阶段首次相交，173 条交线两端均落在所报的两三角形内 | [夹口](evidence/summary/online/slots.csv) · [交线](evidence/summary/online/cross.csv) |
| 同帧换输入 | 393 条分支时刻记录，共 1,572 份同帧重建。原执行输入与在线值相符，其余输入只复查定位 | [明细](evidence/summary/online/matched_frames.csv) |
| 历史离线 | 152 条轨迹，92,042 帧，按 M8 去重为 78,635 个状态。5,819 个无损块独立读取，误差及覆盖一致，10 张汇总表按复核规则匹配 | [重算](evidence/summary/recount.json) · [关键帧](evidence/summary/offline/keyframes.csv) |
| 原件与视频 | 3,084 份输入及 9,757 份输出按路径、字节数和 SHA-256 校验。20 部影片全部解码到末尾，共 20,927 帧。仓库内 7 部共 7,735 帧，另含 14 张叠图 | [输入](evidence/summary/inputs.csv) · [输出](evidence/summary/server_files.csv) · [影片](evidence/summary/movies.csv) · [叠图](evidence/summary/plates.csv) |

[根路径](evidence/summary/paths.json)内的 `Z` 指向服务器的 `/root/gpufree-data/silr-enjade/results/m9_rgbd_20261229T0917Z`。清单覆盖的输入共 21,755,919,785 字节，输出共 18,503,881,612 字节。复核目录中的临时文件、日志及重复导出的传输包不计入这两个数字。

## 如何理解复核通过

复核通过说明这批存档能重建给出的观测、判定和成绩。这里没有重启一轮随机仿真。原执行已按完整速度序列计分，复核使用保存的 120 Hz 位置、落稳所需的原始统计量和可用的 24 Hz 速度交叉校验。不会补造缺失速度。

原 M5 记录的是几何绑定，不能从中推断缝边压缩、抓力、滑移或撕裂。**项目主指标最高 19/20，原整轮检查仍是 0/80。** 没有额外采样、提高或降低门槛、改动原抓取窗口或进入后续阶段。

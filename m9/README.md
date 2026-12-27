# M9　单帧视觉闭环与 MPPI 四组对照

本目录记录 H1 右臂在 CareSpace 照护床上的仿真实验。整轮从空爪开始，要求掀开右小腿的被子、松手撤离、重新抓住被边、盖回并再次撤离。

[固定实验方法](PROTOCOL.md) · [运行参数](protocol9.json) · [冻结记录](evidence/freeze.json) · [旧初态检查](evidence/development)

正式组在北京时间 2026 年 12 月 27 日 23:09:37 冻结，使用 [M7 的预留初态](../m7/split.json)。正常与受扰条件各 20 个初态、每个初态 4 组。每一组都重新落被，实际夹持与碰撞按 M5 验收。开发证据中的已持被诊断使用旧初态，不能算作空爪整轮成功。

同一时刻的完整相机输出与在线顶视原始图在 [22 个抽查帧](evidence/development/same_tick.csv) 上逐像素相同。可查看 [丙、丁三步实测](evidence/development/paired.json)、[隐藏数据替换试验](evidence/development/hidden.json)、[静止指令推演](evidence/development/stationary.csv) 和 [松手时钟](evidence/development/windows.csv)。

## 首组连续回放

[四组同屏，29.42 秒](evidence/media/m9_00.mp4) · [夹口 5 倍慢放，12.67 秒](evidence/media/m9_00_close.mp4) · [物理步与视频校验](evidence/media/m9_00.json)

![第 1815 步，甲乙首抓成立，丙丁误判夹持](evidence/media/m9_00_1815.jpg)

这里展示预留集首个初态 m9_00。主画面和小窗均来自实际执行轨迹。四组从物理步 1440 同步播放，先结束的组保留末帧并标记停止时间。第 3.125 秒两种感知的夹持结果分开。丙预测两个样点各进入夹口约 0.23 mm，实际仍在夹口外 3.26 和 2.50 mm。甲乙掀开后右小腿覆盖为 11.32% 和 10.67%，接下来都没有找到能重新抓取的被边。甲另有落稳超时。单个初态仅说明这条轨迹的经过。

![同一物理步的夹口局部坐标](evidence/media/m9_00_close_1815.jpg)

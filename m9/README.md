# M9　单帧视觉闭环与 MPPI 四组对照

本目录记录 H1 右臂在 CareSpace 照护床上的仿真实验。整轮从空爪开始，要求掀开右小腿的被子、松手撤离、重新抓住被边、盖回并再次撤离。

[固定实验方法](PROTOCOL.md) · [运行参数](protocol9.json) · [冻结记录](evidence/freeze.json) · [旧初态检查](evidence/development)

正式组在北京时间 2026 年 12 月 27 日 23:09:37 冻结，使用 [M7 的预留初态](../m7/split.json)。正常与受扰条件各 20 个初态、每个初态 4 组。每一组都重新落被，实际夹持与碰撞按 M5 验收。开发证据中的已持被诊断使用旧初态，不能算作空爪整轮成功。

同一时刻的完整相机输出与在线顶视原始图在 [22 个抽查帧](evidence/development/same_tick.csv) 上逐像素相同。可查看 [丙、丁三步实测](evidence/development/paired.json)、[隐藏数据替换试验](evidence/development/hidden.json)、[静止指令推演](evidence/development/stationary.csv) 和 [松手时钟](evidence/development/windows.csv)。

当前提交用于保存测试前冻结的实现与证据。正式回合统一在独立运行目录中落盘，按四组配对后另行归档。M0 至 M8 保持原样。

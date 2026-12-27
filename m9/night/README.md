# 夜间队列与日志

队列已退出。队列 `M9-20261227T1439Z`，控制进程 1284，常驻推理进程 781。北京时间 2026-12-27T22:48:47+08:00 启动。服务器限时 2026-12-28T08:00:00+08:00。

[进度与接续](../progress.json) · [控制进程原始记录](supervisor_progress.json) · [队列参数](supervisor.json) · [超时和恢复测试](test.json) · [全部作业回执](jobs.json) · [进程检查](observation.json) · [下批缺项预览](next.json)

首次测试进程在保存第一条记录后由超时机制终止。第二个进程复用该记录并退出。下面按队列实际启动顺序列出 24 项作业，仿真和 CPU 复核分通道，每个通道一次运行一项。

| 作业 | 类型 | 进程 | 开始 | 耗时（秒） | 状态 |
|---|---|---|---|---|---|
| windows | cpu | 1296 | 12-27 22:48:51 | 1.001 | error |
| windows2 | cpu | 1313 | 12-27 22:49:27 | 1.001 | done |
| compare | sim | 1330 | 12-27 22:49:58 | 55.018 | done |
| devcam | sim | 1458 | 12-27 22:52:46 | 130.044 | error |
| devpush | sim | 1600 | 12-27 22:54:56 | 69.029 | done |
| devtruth | sim | 1680 | 12-27 22:56:05 | 69.032 | done |
| testcamera | cpu | 1701 | 12-27 22:56:38 | 53.027 | done |
| positive | sim | 1768 | 12-27 22:57:14 | 49.023 | done |
| devcam2 | sim | 1821 | 12-27 22:58:03 | 356.183 | done |
| measuretest | cpu | 2043 | 12-27 23:03:14 | 6.004 | done |
| hidden | sim | 2093 | 12-27 23:03:59 | 10.006 | error |
| devideal | sim | 2120 | 12-27 23:04:09 | 293.178 | done |
| preview | cpu | 2173 | 12-27 23:05:44 | 9.006 | done |
| render_measure | cpu | 2221 | 12-27 23:06:48 | 16456.498 | done |
| hidden2 | sim | 2296 | 12-27 23:09:02 | 32.021 | done |
| run_formal | sim | 2346 | 12-27 23:09:34 | 16143.293 | done |
| verify_delivery | cpu | 19746 | 12-28 03:41:04 | 37.022 | done |
| branches_pilot | sim | 19851 | 12-28 03:47:08 | 210.115 | done |
| branches_all | sim | 20212 | 12-28 03:50:53 | 676.393 | done |
| variant_dev | sim | 21130 | 12-28 04:02:18 | 413.266 | done |
| film_ab01 | cpu | 21457 | 12-28 04:05:47 | 60.041 | done |
| variant_supp | sim | 21882 | 12-28 04:09:11 | 12935.904 | done |
| preview_s92 | cpu | 22492 | 12-28 04:20:01 | 36.027 | done |
| film_s92 | cpu | 22654 | 12-28 04:21:04 | 343.296 | done |

正式组冻结前有三项开发检查退出异常。devcam 遇到 EnJade 进程互斥，原工作目录保留在服务器 interrupted。hidden 检查初次观测的时钟断言失败。windows 第一次没有对齐松手事件。修复后的 devcam2、hidden2 和 windows2 均完成。正式组没有中断或重跑。这三次异常不列入任务失败。早期重抓慢放在 CPU 补渲染中断后接续，已核对时间和帧数，没有重新启动物理回合。

[日志索引](log_index.csv) 对应 [全部 423 份文本日志](logs.json.gz)。解压后为路径到原始 UTF-8 文本的 JSON 映射，哈希按还原后的 UTF-8 字节计算。以 logs/ 和 revision/logs/ 开头的路径相对于本次结果根目录。m9-dev/ 相对于工程根目录。

下批先查 `s92_0110`，首个缺项为 `stock`。预览没有启动仿真。命令见[晨报](../morning_report.md)。

在仓库根目录运行以下命令，校验退出记录、时间、单通道执行、就绪标记、补充执行时钟和日志。

~~~bash
python -B m9/nightcheck9.py
~~~

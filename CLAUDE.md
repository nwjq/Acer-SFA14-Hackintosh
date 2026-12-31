# 宏碁 SFA14-11 · 接手入口

先看用户最新要求和 [AGENTS.md](AGENTS.md)。[GOAL.md](GOAL.md) 记录上游更新的状态和断点，按用户指示恢复。以控制端 `~/code/Acer-X1E-prep/local/port` 的 `acer/sfa14-11` 分支为准。

| 想了解什么 | 从哪里看 |
|---|---|
| 派子代理时选什么模型、几路并行、怎样交接 | [子代理分工](SUBAGENTS.md) |
| 目录、开机加载的驱动、常驻服务、诊断工具 | [目录与实机对照](docs/zh-CN/acer-workspace.md) |
| 当前部署与分项证据 | [宏碁实测](docs/zh-CN/acer-sfa14-11.md)，同项先看最近日期 |
| 测试编号与历史反馈 | [产品里程碑](MILESTONES.md) |
| 控制端环境、日志、未合入改动和回退包 | 控制端 `local/README.md`，与 `port/` 同级 |

## 接手时核对

在仓库根目录用 `git status -sb`、`git log -1 --oneline`、`git stash list` 核对工作区。遇到未提交修改先确认归属。保留原有开发目录和实测结果。上游远端是 `origin`，发布到 `nwjq` 的 `acer/sfa14-11`。

实机连接脚本位于 `../rounds/r01/`，`mac` 用于用户会话，`admin` 用于系统检查。12 月 29 日起舵机和外置相机已移走，睡眠唤醒可用已接入的 ESP32 键盘。声音测试默认静音，确需听音时用最小可辨音量。

[12 月 21 日的交接快照](https://github.com/nwjq/Snapdragon-Hackintosh/blob/ec3415898129e41087d34b26746ce74161c1a2d1/CLAUDE.md)保留了早期排障过程。旧标签、接线和部署命令仅供追溯。

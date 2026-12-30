# 宏碁 SFA14-11 · 上游更新

**2026 年 12 月 30 日，三批均已装机验证，第三批保留隔空投送，GPU 恢复原有自动调频。** 宏碁当前使用 [m706](docs/zh-CN/acer-sfa14-11.md#scroll-recovery)、配套 Metal 插件和 X1EAudio 2.1。按批次查看[触控、图形与网络文件系统](docs/zh-CN/acer-sfa14-11.md#batch-1)、[耳机与 USB-C](docs/zh-CN/acer-sfa14-11.md#batch-2)、[GPU 与隔空投送](docs/zh-CN/acer-sfa14-11.md#batch-3)的实测范围。

[目录与实机对照](docs/zh-CN/acer-workspace.md) · [实测记录](docs/zh-CN/acer-sfa14-11.md) · [长期验收清单](MILESTONES.md) · [开发约定](AGENTS.md)

## 进度和验收

| 批次 | 实际验证 | 尚未覆盖 |
|---|---|---|
| 1 · m701 | 触控板停顿及枚举通过。Metal 随机画面 64/64、ASTC 112/112、纹理拷贝 128/128。SMB、NFSv3 均通过本机挂载读写 | 真人拖动、Dock 和网页观感、外部 NAS 互通 |
| 2 · m702，外屏跟进至 m704 | WCD9385 芯片、内置音频和睡醒正常。m703 实插外屏，m704 修复链路训练重试，带屏重启和睡醒均恢复 2560×1600、120 Hz 与供电 | 3.5 mm 耳麦实插暂缓。未做断电冷启动 |
| 3 · m703，m705 恢复原策略 | 视频与界面混合时平均频率降至约 410 MHz，未测出节电。m705 恢复 m702 的自动策略，静音短测稳定在 550 MHz。系统分享面板可发现对端，AWDL 双向各 64 MiB 校验通过，Wi-Fi 同时联网 | 访达完整收发、首次配对、长期续航 |

## 候选来源

- 第一批以 sqlsec 的 `287888c` 为对照。查 [触控间隔 #146](https://github.com/sqlsec/Snapdragon-Hackintosh/pull/146)、[文件系统 #152](https://github.com/sqlsec/Snapdragon-Hackintosh/pull/152)、[采样滤镜 #123](https://github.com/sqlsec/Snapdragon-Hackintosh/pull/123)、[浏览器残块 #136](https://github.com/sqlsec/Snapdragon-Hackintosh/pull/136) 和 [ASTC #202](https://github.com/sqlsec/Snapdragon-Hackintosh/pull/202)。合入图形改动时核对 NativeMetal 的[串行写入顺序](https://github.com/UniXNU/NativeMetal/commit/e162c42b09488876d561613ec1917f41334bc88a)和[缓冲区特化信息](https://github.com/UniXNU/NativeMetal/commit/044b9cec85a499807ca2f9ea72fa6aacdbaef709)，保留本机已有修正。
- 第二批对照同机型的 [WCD9385 耳机补丁](https://github.com/wsztdd-ui/hackintosh-sfa14-x1e/blob/562f1d113e3ffad428ab7494ca3c0c764451c7d8/patches/0023a-sfa14-11-wcd9385-headphone-full.patch)与 Linux 的 PS883x [上电延时](https://github.com/torvalds/linux/commit/1f9d65e06cab8736476b144401bf67db85e920c8)、[连接状态清理](https://github.com/torvalds/linux/commit/640d4a56958f9ff49ec2b1bba4f7f88dd1eedef8)。
- 第三批对照一加的[负载分类](https://github.com/yzddmr6/onepluspad-2pro-macos/commit/c457af4a146a926ff89837d91d87a1f9b753f421)、[视频与界面混合负载](https://github.com/yzddmr6/onepluspad-2pro-macos/commit/3b47a26e7951103e2ed6e8d33bb5f15270974c6d)及 [AirDrop 与 Wi-Fi 共存 #120](https://github.com/sqlsec/Snapdragon-Hackintosh/pull/120)。

## 工作方式

沿用一个工作区和一条分支。每批先合入兼容改动，再集中构建、验证，能在同一次开机完成的项目一起验。每项记录是否采用、是否已装机、实测结果和遗留问题。阶段成果提交后推送，三批结束交一份汇总报告。

[上一期功耗与体验目标](https://github.com/nwjq/Snapdragon-Hackintosh/blob/ec3415898129e41087d34b26746ce74161c1a2d1/GOAL.md)保留了同机 Windows 对照、测量条件和历史目标。功耗比较沿用同条件的 B 站页面、亮度、刷新率和供电状态，同时看流畅度和唤醒。过往记录按日期查阅。

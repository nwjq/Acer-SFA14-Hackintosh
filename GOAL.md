# 宏碁 SFA14-11 · 上游更新

**暂停中，2026 年 12 月 30 日。** 这三批候选改动均未部署。用户恢复这个 Goal 后，从第一批的内核镜像校验接着做。

[目录与实机对照](docs/zh-CN/acer-workspace.md) · [实测记录](docs/zh-CN/acer-sfa14-11.md) · [长期验收清单](MILESTONES.md) · [开发约定](AGENTS.md)

## 进度和验收

| 批次 | 范围 | 当前进度 | 集中验证 |
|---|---|---|---|
| 1 | 触控板、Metal 渲染修正、ASTC、SMB/NFS | 触控板和文件系统的改动已在本地搁置。Metal 和 ASTC 待合入 | 触摸停顿和拖动，Dock 缩放和网页重绘，ASTC 纹理显示，SMB 与 NFS 各自的挂载读写 |
| 2 | 耳机驱动、USB-C 上电时序 | 已定位候选实现 | 耳机插拔与扬声器切换，外屏冷启动、热插拔、睡醒后的画面和供电 |
| 3 | GPU 调频、AirDrop | 已定位候选实现 | 同画面下的流畅度与功耗，播放中操作界面的频率变化，双向传输和同时联网 |

**第一批的断点。** 触控板的控制端测试已通过。合并 SMB/NFS 后，内核集合（KC）校验报告 `com.apple.filesystems.smbfs` 的 `__TEXT_EXEC` 与 `com.apple.kernel` 重叠。候选镜像未部署。恢复时先核对布局和校验日志，保留已通过的触控板结果。7 个文件的补丁、暂存编号和日志位置见控制端 `local/README.md`。

## 候选来源

- 第一批以 sqlsec 的 `287888c` 为对照。查 [触控间隔 #146](https://github.com/sqlsec/Snapdragon-Hackintosh/pull/146)、[文件系统 #152](https://github.com/sqlsec/Snapdragon-Hackintosh/pull/152)、[采样滤镜 #123](https://github.com/sqlsec/Snapdragon-Hackintosh/pull/123)、[浏览器残块 #136](https://github.com/sqlsec/Snapdragon-Hackintosh/pull/136) 和 [ASTC #202](https://github.com/sqlsec/Snapdragon-Hackintosh/pull/202)。合入图形改动时核对 NativeMetal 的[串行写入顺序](https://github.com/UniXNU/NativeMetal/commit/e162c42b09488876d561613ec1917f41334bc88a)和[缓冲区特化信息](https://github.com/UniXNU/NativeMetal/commit/044b9cec85a499807ca2f9ea72fa6aacdbaef709)，保留本机已有修正。
- 第二批对照同机型的 [WCD9385 耳机补丁](https://github.com/wsztdd-ui/hackintosh-sfa14-x1e/blob/562f1d113e3ffad428ab7494ca3c0c764451c7d8/patches/0023a-sfa14-11-wcd9385-headphone-full.patch)与 Linux 的 PS883x [上电延时](https://github.com/torvalds/linux/commit/1f9d65e06cab8736476b144401bf67db85e920c8)、[连接状态清理](https://github.com/torvalds/linux/commit/640d4a56958f9ff49ec2b1bba4f7f88dd1eedef8)。
- 第三批对照一加的[负载分类](https://github.com/yzddmr6/onepluspad-2pro-macos/commit/c457af4a146a926ff89837d91d87a1f9b753f421)、[视频与界面混合负载](https://github.com/yzddmr6/onepluspad-2pro-macos/commit/3b47a26e7951103e2ed6e8d33bb5f15270974c6d)及 [AirDrop 与 Wi-Fi 共存 #120](https://github.com/sqlsec/Snapdragon-Hackintosh/pull/120)。

## 交付

沿用一个工作区和一条分支。每批先合入兼容改动，再集中构建、验证，能在同一次开机完成的项目一起验。每项记录是否采用、是否已装机、实测结果和遗留问题。阶段成果提交后推送，三批结束交一份汇总报告。

[上一期功耗与体验目标](https://github.com/nwjq/Snapdragon-Hackintosh/blob/ec3415898129e41087d34b26746ce74161c1a2d1/GOAL.md)保留了同机 Windows 对照、测量条件和历史目标。功耗比较沿用同条件的 B 站页面、亮度、刷新率和供电状态，同时看流畅度和唤醒。过往记录按日期查阅。

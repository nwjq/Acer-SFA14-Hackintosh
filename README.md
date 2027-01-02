<p align="center">
  <img src="docs/assets/elite-circuit.webp" alt="Snapdragon X Elite" width="100%">
</p>

<h1 align="center">Acer SFA14 Hackintosh</h1>

<p align="center">
  <b>在宏碁 SFA14-11 上，从 UEFI 直接启动 macOS 27</b><br>
  骁龙 X Elite X1E-78-100 · 32 GB · 1 TB · macOS 27.3（26C62）
</p>

<p align="center">
  <b>简体中文</b> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.en.md">English</a>
</p>

<p align="center">
  <a href="CHANGELOG.md">更新说明</a> ·
  <a href="docs/zh-CN/acer-workspace.md">目录与实机对照</a> ·
  <a href="docs/zh-CN/acer-sfa14-11.md">实测记录</a> ·
  <a href="https://github.com/sqlsec/Snapdragon-Hackintosh">上游（联想 Yoga Slim 7x）</a>
</p>

---

> [!WARNING]
> 这是实验性软件，按现状提供。安装会改分区表和启动项，可能导致设备无法启动或数据丢失，请先备份，只在备用机上尝试。本项目由社区独立开展，开源、非营利，与 Apple、高通、宏碁、联想均无隶属关系。仓库**只有源码**，不含 Apple 系统文件和厂商固件，也不提供成品下载。

## 这是什么

[Snapdragon Hackintosh](https://github.com/sqlsec/Snapdragon-Hackintosh) 让 macOS 27 直接跑在骁龙 X Elite 笔记本上，不用虚拟机，也不借 Linux 宿主。它面向联想 Yoga Slim 7x。本仓库从它分出，专门适配宏碁 SFA14-11，独立维护，按需引入上游修复。

```
原厂 UEFI → UniXNU 引导菜单 → DarwinBoot → XNU（EL1，Gunyah 在 EL2）+ 原生驱动
```

**只在一台 SFA14-11（X1E-78-100，32 GB，1 TB）上验证过。** 屏幕、键盘、相机、启动配置和磁盘布局都按这台机器写。其他机型请用上游。

## 硬件支持

| 功能 | 状态 | 说明 |
| --- | :---: | --- |
| 处理器 | ✅ | 12 核，按簇调频，温度控制，正常和省电两种模式 |
| 显卡 Adreno X1-85 | ✅ | Metal 3，网格着色，光线追踪，分块着色。全量回归 5,168 项通过 |
| 内屏 2560×1600 | ✅ | 60 / 120 Hz，四档 HiDPI，亮度调节 |
| 键盘和触控板 | ✅ | 多指手势，键盘背光可开关，熄屏时自动熄灯 |
| 固态硬盘 | ✅ | 从内置盘启动，APFS 读写 |
| 无线网络 | ✅ | 开机自动连接，睡醒重连 |
| 隔空投送 | ✅ | 与 Mac 双向传输 |
| 睡眠和唤醒 | ✅ | 整夜待机平均 0.96 W，每小时约掉 2% |
| 电池 | ✅ | 电量、健康度、剩余时间，系统充电上限 |
| 喇叭和麦克风 | ✅ | 立体声外放，内置麦克风录音 |
| 摄像头 | ✅ | 照片亭和相机应用可用 |
| 视频硬件加速 | ✅ | 硬解 H.264、HEVC、VP9、AV1，含 4K 120 帧，硬件导出 |
| 外接显示器 | ✅ | USB-C 和 HDMI，镜像或扩展，可以边接屏边充电 |
| 指纹 | 🔧 | 能解锁锁屏，也能在应用里代替密码（如谷歌浏览器查看密码）。开机后第一次登录仍要密码 |
| 听写 | 🔧 | Apple 自带听写不可用。可选装项目自带的[普通话离线听写](tools/acer-sfa14-11/dictation/) |
| 实况文本 | ✅ | 照片里的中英文可以选中和复制，识别走 NPU |
| 蓝牙外设 | ⏳ | 蓝牙可用，还没有系统地测过耳机和键鼠 |
| 耳机孔 | ⏳ | 驱动已接通，音质和耳麦收音未实测 |
| 合盖睡眠 | ⏳ | 未完整验收 |
| Apple 账户、App Store、FaceTime、接力、随航、iPhone 镜像 | ⏳ | 未验证 |
| 雷电 / USB4 | ❌ | 没有驱动。同一接口的 USB 和显示输出正常 |

✅ 实机验证过 · 🔧 部分可用 · ⏳ 未完整验证 · ❌ 不支持

## 性能

| 项目 | 结果 | 条件 |
| --- | ---: | --- |
| Geekbench 7 单核 / 多核 | 2,226 / 15,423 | 12 月 27 日 |
| Geekbench 7 Metal | 21,058 | 1 月 1 日，电池供电 |
| 桌面静止功耗 | 约 3.8 W | 最低亮度，键盘背光关 |
| 键盘背光 | 约 1.55 W | 开着时另加 |

更多场景和前后对照见[实测记录](docs/zh-CN/acer-sfa14-11.md)。

## 已知问题

- **不要升级系统。** 内核只配 27.3（26C62），升到 27.3.1 或别的版本就启动不了。请在系统设置里关掉自动下载和自动安装。
- 开机登录、钥匙串授权不能用指纹。
- 外接屏的 HiDPI 分辨率要按显示器型号手动添加，方法见[实测记录](docs/zh-CN/acer-sfa14-11.md)的外接显示一节。
- 蓝牙键盘和鼠标不能唤醒睡眠中的机器。
- 图形驱动不支持 Metal 4 和稀疏纹理，目前没有遇到依赖它们的日常应用。
- 12 月 31 日锁屏空闲时自动重启过一次，没有留下记录，原因不明。

每个版本的完整列表见[更新说明](CHANGELOG.md)。

## 安装和构建

**目前还没有宏碁从零安装的完整步骤**，计划在 1.0 正式版补齐。熟悉命令行的话，可以参考：

1. 分区、准备 IPSW 和工具链：参照上游的[安装教程](docs/zh-CN/install.md)。磁盘布局和启动项以宏碁文档为准。
2. 构建启动包：见[在 macOS 上重建](docs/zh-CN/acer-sfa14-11.md#在-macos-上重建)，入口是 `tools/acer-sfa14-11/build.sh`，启动菜单用 [config/acer-sfa14-11.toml](config/acer-sfa14-11.toml)。它需要事先编好的内核，在 Mac 上编内核的脚本还没有整理进仓库。
3. 构建图形驱动：见[并行开发说明](tools/stage4-native-metal/dev/README.md)。
4. 安装宏碁控制台和后台服务：见[安装与回退](tools/acer-sfa14-11/helper/README.md)。
5. 安装指纹：先看[读头驱动](tools/acer-sfa14-11/fingerprint/TESTING.md)，再看[锁屏助手](tools/acer-sfa14-11/fingerprint/screen-unlock/README.md)。

> [!IMPORTANT]
> 每台机器都要用 `tools/gen-identity.py` 生成自己的序列号、MLB 和 MAC。不要提交 `config/machine.env`。

装好后，**「宏碁控制台」**负责日常设置：电源模式、显卡降压曲线、键盘背光、指纹解锁，菜单栏显示整机功耗和处理器活动。退出它不影响后台服务。

**回退：** 更新内核前，把能用的一套复制到启动菜单的 `Side kernel`。开机看到标志时按 Esc 或方向键展开菜单。

## 分支

| 分支 | 内容 |
| --- | --- |
| `main` | 发布过的版本，每个版本有标签 |
| `dev` | 日常开发，可能不稳定 |

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [tools/acer-sfa14-11/](tools/acer-sfa14-11/) | 宏碁硬件适配、控制台、后台服务、安装和诊断工具 |
| [patches/xnu-x1e/](patches/xnu-x1e/)、[patches/efi/](patches/efi/)、[patches/drivers/](patches/drivers/) | 内核、引导程序和驱动补丁 |
| [tools/stage1-kc/](tools/stage1-kc/) | 原生驱动源码和内核集合构建脚本 |
| [tools/stage1-kernel/](tools/stage1-kernel/) | 内核构建、设备树生成 |
| [tools/stage4-native-metal/](tools/stage4-native-metal/) | Adreno X1-85 的 Metal 驱动补丁、测试和开发工具 |
| [tools/stage5-wifi/](tools/stage5-wifi/)、[tools/stage5-bt/](tools/stage5-bt/) | 无线和蓝牙用户态组件 |
| [config/](config/) | 引导菜单和本机配置模板 |
| [docs/](docs/) | 文档。`install.md`、`benchmarks.md` 和 `architecture.md` 来自上游，以 Yoga 为例 |

开发规则见 [AGENTS.md](AGENTS.md)，当前任务见 [GOAL.md](GOAL.md)，验收清单见[产品里程碑](MILESTONES.md)。

## 致谢

首先感谢上游 [sqlsec/Snapdragon-Hackintosh](https://github.com/sqlsec/Snapdragon-Hackintosh) 和它的贡献者，本仓库的基础都来自那里。

同样感谢这些项目（按字母排序）：[UniXNU](https://github.com/UniXNU)（引导、DarwinBoot、驱动框架、NativeMetal）、[Snapintosh](https://github.com/Snapintosh)（X2 Elite、SnapI2CHID）、[macOS-DroidVM](https://github.com/Droid-VM/macOS-DroidVM)（内核与工具链）、[xnulinux](https://github.com/AFK-surf/xnulinux)、[lenzhang/UniXNU-xiaomipad8pro](https://github.com/lenzhang/UniXNU-xiaomipad8pro)、[yzddmr6](https://github.com/yzddmr6)、[CyberK1911](https://github.com/CyberK1911)、[mccding](https://github.com/mccding)、[Mesa](https://gitlab.freedesktop.org/mesa/mesa)，以及 Apple 开源的 [XNU](https://github.com/apple-oss-distributions/xnu)。完整列表见 [tools/fetch-refs.sh](tools/fetch-refs.sh)。

## 许可证

原创代码以 [MIT 许可证](LICENSE)发布，第三方代码说明见 [NOTICE](NOTICE)。各源文件以文件头标注的许可证为准，改写自第三方的代码保留原版权头。GPL 组件（如 Ath12k 无线驱动）作为独立组件构建，保持原许可证。

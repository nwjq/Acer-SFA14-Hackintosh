# 宏碁 SFA14-11 安装、恢复与指纹调研

2026-12-21 · [上游能力探索仓库](upstream-capabilities.md) · [宏碁实测](acer-sfa14-11.md) · [产品里程碑](../../MILESTONES.md)

**安装优先参考一加平板 2 Pro，指纹已接入 NativeTouchID 进程内目录，系统解锁未接通。** 下文区分外部项目公开能力和宏碁实测。本次调研不改变本期 65 项范围或验收状态。

## 安装与恢复

希望用户拿到机器后自己创建第一个账户，系统坏了能在本机恢复。保留 Apple 原始镜像作为只读输入，把定制 XNU、驱动、固件和必需的用户态组件按机型和系统构建号独立管理。每项额外修改都应能从干净镜像重建。

[一加平板 2 Pro 仓库](https://github.com/yzddmr6/onepluspad-2pro-macos)的安装环境可以在平板上联网、下载 Apple 资源和项目组件并组装磁盘。其 [APFS 布局](https://github.com/yzddmr6/onepluspad-2pro-macos/blob/190aa67ffd3069f0e4b33e0123f2e9b8c246e615/docs/ARCHITECTURE.md#L101-L116)沿用 Apple 的 System 卷，只调整卷组标识，另外准备 Data、Preboot 和 VM。项目组件集中在 `BOOT.BIN`。可参考[系统盘组装源码](https://github.com/yzddmr6/onepluspad-2pro-macos/blob/190aa67ffd3069f0e4b33e0123f2e9b8c246e615/image/system_disk.py)和[安装器源码](https://github.com/yzddmr6/onepluspad-2pro-macos/blob/190aa67ffd3069f0e4b33e0123f2e9b8c246e615/tools/installer/main.py)。宏碁使用内置 NVMe，保留现有 UEFI 启动方式，无需照搬平板的 Android 分区布局。

| 用户想做什么 | 一加项目公开实现 | 宏碁需要验证什么 |
|---|---|---|
| 新机首次开机 | 默认预建管理员。电脑端[自定义配方](https://github.com/yzddmr6/onepluspad-2pro-macos/blob/190aa67ffd3069f0e4b33e0123f2e9b8c246e615/docs/BUILD.md#L179-L201)可以不建账户，让系统进入设置助理 | 从空白 Data 创建首个管理员，重启登录、改密和钥匙串均正常 |
| 只更新适配包 | [设备端更新](https://github.com/yzddmr6/onepluspad-2pro-macos/blob/190aa67ffd3069f0e4b33e0123f2e9b8c246e615/docs/INSTALL.md#L142-L162)保留系统和用户数据。同一系统版本可退回上次启动文件 | 更新失败后旧包能启动，原账户与个人文件保留 |
| 修复当前系统 | 电脑端 [`--reinstall-system`](https://github.com/yzddmr6/onepluspad-2pro-macos/blob/190aa67ffd3069f0e4b33e0123f2e9b8c246e615/docs/BUILD.md#L460-L477) 更换 System 和 Preboot，保留 Data | 抽验文件、应用、账户、钥匙串及启动后的驱动 |
| 清空重装 | [设备端重装](https://github.com/yzddmr6/onepluspad-2pro-macos/blob/190aa67ffd3069f0e4b33e0123f2e9b8c246e615/docs/INSTALL.md#L166-L174)清空 macOS 数据，保留其他系统 | 回到首次设置，无旧用户、凭据或调试残留。另验设备上的指纹模板是否清除 |
| 更换已适配的 macOS 版本 | [电脑端升级](https://github.com/yzddmr6/onepluspad-2pro-macos/blob/190aa67ffd3069f0e4b33e0123f2e9b8c246e615/docs/BUILD.md#L460-L477)先写入并校验新系统再切换，保留 Data。旧版 Data 兼容性限制降级 | 首次启动完成数据迁移。分别验证中断恢复和跨版本回退条件 |

**两个容易误判的结果**

- [宏碁 B01](acer-sfa14-11.md#b01-首次登录排查)通过的是已有本地凭据的新账户首次登录和欢迎动画。另一次新建标准账户时，日志记录首次 SEP 凭据创建失败。无账户启动至设置助理、成功创建首个管理员、改密后正常解锁钥匙串需要逐项验证。优先测原生流程，若建号单独受阻，可接受由本机初始化向导收集用户名和密码，再交还系统。交付镜像不预置个人账户。
- 一加的版本更新由项目安装器完成，[项目说明](https://github.com/yzddmr6/onepluspad-2pro-macos#readme)仍列出系统在线更新不受支持。保留 Data 的修复、清空重装、[Apple 抹掉所有内容和设置](https://support.apple.com/zh-cn/102664)是三种不同操作。当前没有宏碁原生 OTA 或原生抹掉通过的证据。

## 指纹

内置电源键读头的 USB ID 为 `3274:9003`，Windows 匹配 `microarraymocwbdi.inf`，macOS 识别为 Realtek USB2.0 Finger Print Bridge。[libfprint 开发版设备表](https://fprint.freedesktop.org/supported-devices.html)已列出该型号。[宏碁驱动](../../tools/acer-sfa14-11/fingerprint)通过 IOKit 访问内置 USB 接口，通信协议参考 [Realtek MOC 驱动](https://gitlab.freedesktop.org/libfprint/libfprint/-/blob/master/libfprint/drivers/realtek/realtek.c)。

**12 月 29 日，宏碁已装读头驱动及 NativeTouchID 目录组件。** 旧版管理应用、后台服务、授权插件和自定义锁屏规则已移除。桌面登录、解锁和 sudo 仍由系统处理。没有改动系统认证服务或密钥包。

| 模块 | 实现及状态 |
| --- | --- |
| `/usr/local/lib/libAcerFingerprintReader.dylib` | [原有 USB 驱动](../../tools/acer-sfa14-11/fingerprint/Reader.h)，新接口可按毫秒超时、取消、报告匹配到的绑定序号和物理占用数。原 C 接口保留 |
| `/usr/local/lib/libAcerNativeTouchID.dylib` | [上游代码范围](../../tools/acer-sfa14-11/fingerprint/NativeTouchID)和[宏碁适配](../../tools/acer-sfa14-11/fingerprint/AcerNativeTouchID.m)。调用方进程内的 BiometricKit 指纹目录，按需打开读头，关闭会话释放互斥锁 |
| macOS 触控 ID | 系统仍运行原有 `biometrickitd`。系统设置、锁屏和应用授权尚未接到这份目录。没有独立 App，也没有新增常驻进程 |

**存储。** 模板由 Realtek 芯片保存、比对。主机的 `/var/db/sfa14-fingerprint` 只保留本地账户和读头标签的关联。目录不接收其他账户、未知标签或未验证的绑定。新录入需要在桌面解锁期间完成采样和再次比对，删除仅针对指定绑定。两者尚待真人验证。

**构建和无触摸检查。** 在仓库根目录运行 `bash tools/acer-sfa14-11/fingerprint/build.sh "$out"`。产物包括两个 arm64 动态库、上游许可证和 `check-reader`。检查程序和两个库放在同一个受保护目录下，在宏碁上以管理员权限运行检查程序，以便读取仅 root 可读的绑定。程序不执行录入和删除。安装的上游许可证位于 `/usr/local/share/licenses/AcerNativeTouchID/LICENSE`。私有框架接口按 26C62 核对，系统更新后需要复查。

## 其他可追踪的仓库

| 仓库 | 参考内容 |
|---|---|
| [sqlsec/Snapdragon-Hackintosh](https://github.com/sqlsec/Snapdragon-Hackintosh) | [联想安装流程](https://github.com/sqlsec/Snapdragon-Hackintosh/blob/main/docs/zh-CN/install.md)通过 Mac 虚拟机准备系统并定制 Data，预建账户、跳过设置助理。另记系统设置改密报 5103 |
| [Snapintosh/Snapintosh](https://github.com/Snapintosh/Snapintosh) | [华硕 A16 安装记录](https://github.com/Snapintosh/Snapintosh/blob/940eeb95ba637528dc45ba098e6b8091163dd489/docs/FULL-INSTALL.md#L44-L71)分别保存未启动的母版与在 Mac 虚拟机内完成设置的副本 |
| [iOSNJBrepo/macOS-uke](https://github.com/iOSNJBrepo/macOS-uke) | [小米平板 7](https://github.com/iOSNJBrepo/macOS-uke/blob/main/INSTALL.md)用模板填充 Data 并跳过设置助理 |
| [lenzhang/UniXNU-xiaomipad8pro](https://github.com/lenzhang/UniXNU-xiaomipad8pro) | [小米平板 8 Pro](https://github.com/lenzhang/UniXNU-xiaomipad8pro/blob/db63836ae7da5cd70731462f93905010d8fcd364/docs/INSTALL.md)记录了干净 Data 模板等尚未公开的构建依赖 |
| [mccding/UniXNU-xiaomipad6spro](https://github.com/mccding/UniXNU-xiaomipad6spro) | 小米平板 6S Pro 的 Linux 构建与三系统冷启动 |
| [UniXNU/UniXNU](https://github.com/UniXNU/UniXNU) · [UniXNU/NativeMetal](https://github.com/UniXNU/NativeMetal) | 追踪通用 ARM64 引导和用户态图形驱动，区分平台共用能力与机型专用实现 |

# 宏碁 SFA14-11 安装、恢复与指纹调研

2026-12-21 · [上游能力探索仓库](upstream-capabilities.md) · [宏碁实测](acer-sfa14-11.md) · [产品里程碑](../../MILESTONES.md)

**安装优先参考一加平板 2 Pro，指纹优先核对 libfprint 的 Realtek 驱动和小米平板 6S Pro 的系统集成。** 下文区分外部项目公开能力和宏碁实测。本次调研不改变本期 65 项范围或验收状态。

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

**12 月 29 日实机已录入并验证一枚指纹，切换小米管理工具后保留原记录。** 本机 Windows 采集的 Biometric 设备为 USB `3274:9003`，匹配 `microarraymocwbdi.inf`。macOS 唤醒日志可见 Realtek USB2.0 Finger Print Bridge。实机通过 IOKit 读取了传感器当前存储区的 10 个槽位，已用 0 个。

1. **传感器。** [同型号宏碁 Linux 项目](https://github.com/Ratizux/linux-device-acer-sfa14-11)把指纹标为缺少驱动。[libfprint 开发版设备表](https://fprint.freedesktop.org/supported-devices.html)已列出完全相同的 ID。[libfprint 仓库](https://gitlab.freedesktop.org/libfprint/libfprint)的 [Realtek 驱动](https://gitlab.freedesktop.org/libfprint/libfprint/-/blob/master/libfprint/drivers/realtek/realtek.c)注册了录入和验证接口。先确认本机固件能完成录入、正确手指通过、其他手指拒绝、删除后失效，并验证睡醒后仍可用。
2. **系统集成。** [小米平板 6S Pro 仓库](https://github.com/UniXNU/UniXNU-sheng)的[指纹服务说明](https://github.com/UniXNU/UniXNU-sheng/blob/358df514adf25918951b6391954964776d215315/scripts/fp/README.md)记录了五枚指纹管理、可选 sudo 授权和锁屏解锁。它依赖小米设备自己的传感器和固件。可借鉴服务与授权分层，宏碁的设备通信需独立验证。
3. **用户体验。** 目标是冷启动输密码，之后唤醒可用指纹，失败保留密码入口。小米项目默认保留原生锁屏，启用其可选解锁插件会改用传统密码窗口。分别验收识别、锁屏外观、多用户隔离和重置清理。项目没有提供首次登录、钥匙串解锁或 [Apple Touch ID](https://support.apple.com/zh-cn/105095) 身份。

### 12 月 28 日指纹试用版

12 月 29 日起使用 [UniXNU-sheng 的指纹管理工具](https://github.com/UniXNU/UniXNU-sheng/tree/358df514adf25918951b6391954964776d215315/scripts/fp)。[本项目引入的 Swift 源码和许可](../../tools/acer-sfa14-11/fingerprint/sheng)包含原版窗口、通信、管理工具和启动配置。上游的开关控制 sudo，宏碁版接到已有的锁屏解锁功能，不改 sudo。工具仍按上游最多显示和管理 5 枚指纹，读头有 10 个物理槽位。

1. 打开“宏碁指纹”，点“刷新”读取列表。原有第一枚指纹可直接用。要添加时点“录入指纹”，反复轻触电源键并抬起，完成 9 次采样后再轻触一次确认。可选择列表中的指纹重命名或删除。
2. 勾选“启用指纹解锁”，点“锁定屏幕”或按 ⌃⌘Q，唤出解锁界面后轻触电源键。预期未识别或等待约 6 秒后交回系统密码分支。启用期间可能显示传统密码窗口。首登和钥匙串不变。
3. 取消勾选可恢复原锁屏，保留指纹。桌面不可用时，可从已授权的管理员终端执行 `sudo /Library/PrivilegedHelperTools/org.sfa14.fingerprint restore`。删除最后一枚有效指纹前会先停用解锁。

**权限和存储。** 启动服务通过本地套接字核验内核提供的账户 UID，只接受原管理工具的六种固定动作。与上游相同，服务信任该账户的进程，录入和删除也不逐次要求管理员密码。管理工具记录显示名称，读头适配层校验已登录账户和模板标签。模板留在传感器，不保存密码、指纹图像或模板副本。USB 通信未提供可验证的传感器身份，不具备 Apple 触控 ID 的安全保障，仅供测试机体验。

**构建和更新。** 在仓库根目录运行 `tools/acer-sfa14-11/fingerprint/build.sh "$out"`，其中 `out` 指向空目录。核对产物后在目标宏碁的所有者账户登录期间运行产物目录中的 `sudo ./install.sh`。已启用时安装器核对并保留在用的锁屏插件。首枚本地绑定、原锁屏备份和开关均保留。上游许可随应用置于 `Contents/Resources/UniXNU-LICENSE`。

## 其他可追踪的仓库

| 仓库 | 参考内容 |
|---|---|
| [sqlsec/Snapdragon-Hackintosh](https://github.com/sqlsec/Snapdragon-Hackintosh) | [联想安装流程](https://github.com/sqlsec/Snapdragon-Hackintosh/blob/main/docs/zh-CN/install.md)通过 Mac 虚拟机准备系统并定制 Data，预建账户、跳过设置助理。另记系统设置改密报 5103 |
| [Snapintosh/Snapintosh](https://github.com/Snapintosh/Snapintosh) | [华硕 A16 安装记录](https://github.com/Snapintosh/Snapintosh/blob/940eeb95ba637528dc45ba098e6b8091163dd489/docs/FULL-INSTALL.md#L44-L71)分别保存未启动的母版与在 Mac 虚拟机内完成设置的副本 |
| [iOSNJBrepo/macOS-uke](https://github.com/iOSNJBrepo/macOS-uke) | [小米平板 7](https://github.com/iOSNJBrepo/macOS-uke/blob/main/INSTALL.md)用模板填充 Data 并跳过设置助理 |
| [lenzhang/UniXNU-xiaomipad8pro](https://github.com/lenzhang/UniXNU-xiaomipad8pro) | [小米平板 8 Pro](https://github.com/lenzhang/UniXNU-xiaomipad8pro/blob/db63836ae7da5cd70731462f93905010d8fcd364/docs/INSTALL.md)记录了干净 Data 模板等尚未公开的构建依赖 |
| [mccding/UniXNU-xiaomipad6spro](https://github.com/mccding/UniXNU-xiaomipad6spro) | 小米平板 6S Pro 的 Linux 构建与三系统冷启动 |
| [UniXNU/UniXNU](https://github.com/UniXNU/UniXNU) · [UniXNU/NativeMetal](https://github.com/UniXNU/NativeMetal) | 追踪通用 ARM64 引导和用户态图形驱动，区分平台共用能力与机型专用实现 |

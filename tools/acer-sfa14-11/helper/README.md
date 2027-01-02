# 宏碁控制台 3.2 和内置后台

「宏碁控制台.app」包含界面、AcerHelper 和 AcerUnlock 三个组件。控制台的「设置 → 指纹解锁设置」和菜单栏右键菜单都能打开内置指纹组件的设置窗口。

Acer Helper 开机运行。桌面用户登录后，系统另行启动已授权的 AcerUnlock，继续使用这个账户自己的登录钥匙串和辅助功能权限。宏碁控制台可以单独打开和退出，「登录时打开控制台」只影响界面。

| 组件 | 负责的工作 |
|---|---|
| AcerHelper | 系统电源模式同步、GPU 曲线、键盘背光记忆、老驱动的亮度恢复、指纹管理和锁屏匹配 |
| AcerUnlock | 在已登录的锁屏会话申请匹配。本人指纹匹配后，向登录窗口填入钥匙串里的密码 |
| 宏碁控制台 | 显示监控读数，通过 XPC 修改模式、曲线、键灯。录制和菜单栏显示随应用退出而停止 |
| 驱动和 macOS | CPU、GPU 实时调频，显示器熄屏联动，当前版本的内屏亮度恢复和系统充电限制 |

「设置 → 菜单栏显示」默认选「活动量 / 功耗（自动）」。接电时，波形图标旁显示按频率加权的 CPU 活动量，包括电池已停充的情况。用电池时，闪电图标旁显示由电池电压和放电电流计算的整机功耗。电量百分比仍在面板内。手动切换面板曲线不影响菜单栏。

系统端的三个 XPC 接口各有自己的权限检查。控制台接口只接受配套签名的前台用户应用，GPU 设置还要求管理员组。锁屏识别沿用原有的客户端签名、用户和会话检查。两个指纹入口使用同一份 Realtek 驱动和读头互斥锁。控制台无法发起匹配或取出密码。

应用包中 `Contents/Library/LaunchServices/AcerHelper` 负责系统任务，`Contents/Library/LoginItems/AcerUnlock.app` 负责登录会话。两个启动配置随应用发布。安装时将配置复制到系统的 LaunchDaemons 和 LaunchAgents 目录。先签署内层组件，再签署外层控制台，最后把控制台签名标识写入 root 所有的启动配置。启动时未拿到有效标识会拒绝控制台连接。

## 开机启动的模块

Wi-Fi、蓝牙、声音、外接显示器、视频编码、图形编译文件和 AI 芯片（NPU）各有一个 launchd 任务。它们的配置放在 `/Library/Application Support/Acer/Modules`，由 AcerHelper 开机时交给 launchd 启动（[Modules.m](Modules.m)），所以系统的登录项里只有宏碁控制台。启动后仍由 launchd 守护，更新或重启 AcerHelper 不影响正在运行的模块。「设置」页列出已安装的模块。

各模块自己的安装脚本仍把配置写进 `/Library/LaunchDaemons`。装完后再运行一次 `install-helper.sh`，配置会移进上面的目录。`--rollback` 会先把配置移回原处。

## 从原有服务升级

本包适用于已有宏碁指纹服务、AcerUnlock 登录项和键盘背光驱动的 SFA14-11。新装时先按 [指纹安装说明](../fingerprint/TESTING.md) 和 [锁屏助手说明](../fingerprint/screen-unlock/README.md) 完成指纹组件的初次设置。升级不会重新录入指纹或替换已获授权的 AcerUnlock。

在仓库根目录执行下列命令。控制台和 Helper 必须配套构建、安装。如果现有 AcerUnlock 签名与本次构建产物不同，可把环境变量 `ACER_UNLOCK_APP` 设为已授权应用副本的绝对路径，构建时将直接核对其签名。

```sh
bash tools/acer-sfa14-11/build-monitor.sh
```

只需把生成的 `build/acer-monitor/宏碁控制台.app` 复制到宏碁的临时目录。退出旧版控制台，从临时目录运行包内的安装脚本。直接覆盖应用不会更新启动配置和签名校验值。

```sh
sudo bash "宏碁控制台.app/Contents/Resources/install-helper.sh"
open /Applications/宏碁控制台.app
```

安装器核对原会话组件签名，保留开机曲线、键灯和已有指纹设置。迁移时会移走独立的 AcerUnlock 和旧系统服务目录，备份存放在 `/usr/local/libexec/acer-console.previous`。安装失败会恢复原配置。要手动回退，先退出控制台，再执行以下命令。

```sh
sudo bash "/Applications/宏碁控制台.app/Contents/Resources/install-helper.sh" --rollback
```

## 核对

```sh
sudo launchctl print system/org.unixnu.acer.helper
launchctl print "gui/$(id -u)/org.unixnu.acer.screen-unlock"
sysctl debug.x1e_power_mode debug.acer_keylight debug.acer_keys
sysctl debug.x1e_gpu_uv_curve debug.x1e_gpu_uv_curve_applied
```

退出控制台后，切换系统低电量模式，核对驱动的正常档 1 和省电档 2。亮屏时按 Fn＋空格，约 5 秒后核对 `/Library/Preferences/org.x1e.keylight`。内置键盘不发送专门的背光报告，Helper 在亮屏时定时读取 EC，状态未改变时不写文件。屏幕熄灭时实际 PWM 为零，逻辑开关可以保持开启。

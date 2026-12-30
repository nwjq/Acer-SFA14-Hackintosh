# Acer Helper 和宏碁控制台

Acer Helper 开机运行。桌面用户登录后，系统另行启动已授权的 AcerUnlock，继续使用这个账户自己的登录钥匙串和辅助功能权限。宏碁控制台可以单独打开和退出，「登录时打开控制台」只影响界面。

| 组件 | 负责的工作 |
|---|---|
| AcerHelper | 系统电源模式同步、GPU 曲线、键盘背光记忆、老驱动的亮度恢复、指纹管理和锁屏匹配 |
| AcerUnlock | 在已登录的锁屏会话申请匹配。本人指纹匹配后，向登录窗口填入钥匙串里的密码 |
| 宏碁控制台 | 显示监控读数，通过 XPC 修改模式、曲线、键灯。录制和菜单栏显示随应用退出而停止 |
| 驱动和 macOS | CPU、GPU 实时调频，显示器熄屏联动，当前版本的内屏亮度恢复和系统充电限制 |

系统端的三个 XPC 接口各有自己的权限检查。控制台接口只接受配套签名的前台用户应用，GPU 设置还要求管理员组。锁屏识别沿用原有的客户端签名、用户和会话检查。两个指纹入口使用同一份 Realtek 驱动和读头互斥锁。控制台无法发起匹配或取出密码。

## 从原有服务升级

本包适用于已有宏碁指纹服务、AcerUnlock 登录项和键盘背光驱动的 SFA14-11。新装时先按 [指纹安装说明](../fingerprint/TESTING.md) 和 [锁屏助手说明](../fingerprint/screen-unlock/README.md) 完成指纹组件的初次设置。升级不会重新录入指纹或替换已获授权的 AcerUnlock。

在仓库根目录执行下列命令。控制台和 Helper 必须配套构建、安装。如果现有 AcerUnlock 签名与本次构建产物不同，可把环境变量 `ACER_UNLOCK_APP` 设为已授权应用副本的绝对路径，构建时将直接核对其签名。

```sh
bash tools/acer-sfa14-11/build-monitor.sh
```

将 `build/acer-monitor` 目录复制到宏碁，退出旧控制台，在该目录执行下列命令。

```sh
sudo bash install-helper.sh
open /Applications/宏碁控制台.app
```

安装器会保留开机曲线和键灯设置，替换旧的电源、指纹管理和锁屏匹配启动项。三项旧服务的可执行文件留在原位置，用于回退。升级后不要再单独安装或卸载旧指纹后台。若要恢复上一版，退出控制台并在包目录执行 `sudo bash install-helper.sh --rollback`。恢复旧启动项后再单独管理各组件。

## 核对

```sh
sudo launchctl print system/org.unixnu.acer.helper
launchctl print "gui/$(id -u)/org.unixnu.acer.screen-unlock"
sysctl debug.x1e_power_mode debug.acer_keylight debug.acer_keys
sysctl debug.x1e_gpu_uv_curve debug.x1e_gpu_uv_curve_applied
```

退出控制台后，切换系统低电量模式，核对驱动的正常档 1 和省电档 2。亮屏时按 Fn＋空格，约 5 秒后核对 `/Library/Preferences/org.x1e.keylight`。内置键盘不发送专门的背光报告，Helper 在亮屏时定时读取 EC，状态未改变时不写文件。屏幕熄灭时实际 PWM 为零，逻辑开关可以保持开启。

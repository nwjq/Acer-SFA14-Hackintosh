# 宏碁 SFA14-11 · 目录与实机对照

[当前目标](../../GOAL.md) · [实测记录](acer-sfa14-11.md) · [控制台安装与回退](../../tools/acer-sfa14-11/helper/README.md)

**日常使用只需要认识「宏碁控制台」。** 退出控制台后，系统继续调频、保存键灯状态并处理锁屏指纹。要查某个功能的代码，按下表中的功能名找。控制端改源码、提交或推送后，宏碁上原有的程序仍在运行，直到对应组件被安装并加载。

## 控制端 Mac 上的目录

| 路径 | 用途 | 何时影响宏碁 |
|---|---|---|
| [config/](../../config/) 和 [patches/](../../patches/) | 引导配置模板和上游源码补丁 | 用它们构建、部署并切换启动项后 |
| [tools/acer-sfa14-11/](../../tools/acer-sfa14-11/) | 本机的主板适配、控制台、安装脚本和检查工具 | 按下面的组件分别部署 |
| [tools/stage1-kernel/](../../tools/stage1-kernel/) 和 [tools/stage1-kc/](../../tools/stage1-kc/) | 内核、设备树、驱动与内核集合（KC） | 随所选启动镜像加载 |
| `tools/stage4-*`、`tools/stage5-*`、[tools/cdsp-npu/](../../tools/cdsp-npu/) | 图形、网络、蓝牙、相机和计算相关组件 | 有些单独安装，有些参与镜像构建。编号表示工程分组 |
| `refs/`、`build/` | 本地外部依赖、工具链、中间文件和构建结果 | 控制端专用。`refs/` 是共享链接，`build/` 中有重建必需的内核和驱动输入 |
| [docs/](../)、`*.md`、`.github/` | 文档、协作说明和仓库模板 | 供开发者阅读 |

控制端上一级目录 `local/` 还保存固件原件、安装材料、调试脚本与回退包。具体位置看控制端 `local/README.md`。开发只改 `local/port/` 这一份源码。

## 宏碁上实际用到什么

2026 年 12 月 30 日核对，macOS 27.3（26C62）。2027 年 1 月 2 日起日常启动镜像为 m737，备用为 m736。Metal 已含[第一批渲染修正](acer-sfa14-11.md#batch-1)，控制台为 3.2。`26C60` 是此处沿用的内核构建配置名。表中省略了机型文件的 `tools/acer-sfa14-11/` 前缀和 `native-*` 驱动的 `tools/stage1-kc/` 前缀。

| 功能 | 主要源码 | 宏碁上的位置和启动方式 |
|---|---|---|
| 启动、键鼠、电池、USB-C、睡眠 | [board.patch](../../tools/acer-sfa14-11/board.patch)、`Acer*.h`、[native-input/](../../tools/stage1-kc/native-input/) 等驱动 | EFI 分区 `EFI/UniXNU/Payloads/` 下的 `acer-core.macho` 或 `acer-side.macho`。同名 `.adt`、`.gpuaddon`、`.trustcache` 随镜像配套 |
| CPU 和 GPU 实时调频 | [native-display/](../../tools/stage1-kc/native-display/)、[native-gpu/](../../tools/stage1-kc/native-gpu/) 与机型补丁 | 内核驱动执行，m706 优化省电模式下的高刷滚动，沿用 m702 的 GPU 自动调频。Helper 同步电源模式和 GPU 降压曲线 |
| 图形渲染 | [stage4-native-metal/](../../tools/stage4-native-metal/) 和 `native-gpu/` | `/Library/GPUBundles/NativeAdrenoMetalV2.bundle` 配合内核 GPU 驱动 |
| 声音、视频与计算 | `native-audio/`、`native-video/`、`native-cdsp/`、`tools/cdsp-npu/` 和机型安装脚本 | [音频插件 2.1](acer-sfa14-11.md#batch-2) `/Library/Audio/Plug-Ins/HAL/X1EAudio.driver`，另有视频编码、NPU 等服务。DSP 固件从 `/private/var/firmware/qcom/x1e80100/ACER/SFA14-11/` 加载 |
| 无线、蓝牙、外屏 | `native-wifi/`、`native-bt/`、[stage5-wifi/](../../tools/stage5-wifi/)、[stage5-bt/](../../tools/stage5-bt/)、`install-dp.sh` | 内核驱动配合 `/usr/local/libexec/` 中的 `x1e-wpa_supplicant`、`x1e-bluetool`、[`x1e-dp0d`](acer-sfa14-11.md#dp-retry) |
| 内置摄像头 | `native-usb/`、`AcerUvc*.h` | 内置 USB 摄像头走 UVC。`stage5-camera/` 是另一套相机方案 |
| 控制台界面 | [monitor/](../../tools/acer-sfa14-11/monitor/) | `/Applications/宏碁控制台.app` 中的 `AcerMonitor`。可单独退出。菜单栏默认接电时显示 CPU 活动量，用电池时显示整机功耗。点击读数打开控制台。面板分「常用」「监测」「GPU」「设置」四页。「监测」页可关闭定期读数，关闭后菜单栏只留图标。在「设置」中可更换菜单栏显示内容 |
| 系统后台 | [helper/](../../tools/acer-sfa14-11/helper/)、`power.c` | 包内 `Contents/Library/LaunchServices/AcerHelper`。开机启动，负责模式、GPU 曲线、键盘灯、功能键、指纹管理和匹配，并启动其余硬件服务 |
| 读头与锁屏解锁 | [fingerprint/](../../tools/acer-sfa14-11/fingerprint/)、[screen-unlock/](../../tools/acer-sfa14-11/fingerprint/screen-unlock/) | 读头库和工具在 `/usr/local/libexec/acer-touchid/`。包内 `Contents/Library/LoginItems/AcerUnlock.app` 登录后运行，实指匹配后解锁当前会话。开机登录、钥匙串和应用的原生 Touch ID 授权仍走系统原有流程 |
| 听写 | [dictation/](../../tools/acer-sfa14-11/dictation/) | 可选，需要时自己构建安装。1 月 1 日已从宏碁移除 |

系统启动项只有 `/Library/LaunchDaemons/org.unixnu.acer.helper.plist`，登录项是 `/Library/LaunchAgents/org.unixnu.acer.screen-unlock.plist`。Wi-Fi、蓝牙、声音、外接显示器、视频编码、Metal 模块和实况文本的任务配置在 `/Library/Application Support/Acer/Modules/`，由 AcerHelper 开机时交给 launchd（[说明](../../tools/acer-sfa14-11/helper/README.md#开机启动的模块)）。音频初始化和 Metal 模块加载任务执行后可以退出。`/usr/local/libexec/` 中的 `*.previous` 留作回退，`*.plist.disabled` 是停用的旧配置。

## 手动诊断与实验

| 内容 | 什么时候运行 |
|---|---|
| `/usr/local/libexec/acer-dev/AcerShot.app` | 截屏用。其余诊断应用 1 月 1 日已从宏碁移除，需要时从源码构建 |
| `check-*`、`test-*`、[efficiency/](../../tools/acer-sfa14-11/efficiency/)、`tools/perf-suite/`、`tools/frame-pacing/` | 开发者按需调用。测试程序不会随控制台启动 |
| `ff84ba9` 功耗实验和 USB-C 记录 | 相关驱动代码由 `X1E_POWER_LAB` 控制，默认关闭。核对时日用内核没有注册 `debug.x1e_lab` |
| `7497664` 原生指纹认证实验 | `ec34158` 已将其封存为[独立补丁](../../tools/acer-sfa14-11/experiments/native-touchid.patch.disabled)。日常构建不应用，现用的读头和锁屏服务独立工作 |

1 月 1 日清理了宏碁上的测试材料、旧驱动备份和旧内核。`~/acer-test/` 只留 Geekbench，在 `gb144/`，手动测试时用。启动菜单只有 macOS、备用内核和 Ubuntu 救援三项，启动镜像只留 `acer-core.macho` 和 `acer-side.macho`。Windows 测试分区已删，macOS 扩到 1.0 TB。

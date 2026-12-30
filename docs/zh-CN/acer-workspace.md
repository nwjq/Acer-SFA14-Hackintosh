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

2026 年 12 月 30 日核对，macOS 27.3（26C62），日常和备用启动镜像均为 [m706](acer-sfa14-11.md#scroll-recovery)，Metal 已含[第一批渲染修正](acer-sfa14-11.md#batch-1)，控制台为 3.2。`26C60` 是此处沿用的内核构建配置名。表中省略了机型文件的 `tools/acer-sfa14-11/` 前缀和 `native-*` 驱动的 `tools/stage1-kc/` 前缀。

| 功能 | 主要源码 | 宏碁上的位置和启动方式 |
|---|---|---|
| 启动、键鼠、电池、USB-C、睡眠 | [board.patch](../../tools/acer-sfa14-11/board.patch)、`Acer*.h`、[native-input/](../../tools/stage1-kc/native-input/) 等驱动 | EFI 分区 `EFI/UniXNU/Payloads/` 下的 `acer-core.macho` 或 `acer-side.macho`。同名 `.adt`、`.gpuaddon`、`.trustcache` 随镜像配套 |
| CPU 和 GPU 实时调频 | [native-display/](../../tools/stage1-kc/native-display/)、[native-gpu/](../../tools/stage1-kc/native-gpu/) 与机型补丁 | 内核驱动执行，m706 优化省电模式下的高刷滚动，沿用 m702 的 GPU 自动调频。Helper 同步电源模式和 GPU 降压曲线 |
| 图形渲染 | [stage4-native-metal/](../../tools/stage4-native-metal/) 和 `native-gpu/` | `/Library/GPUBundles/NativeAdrenoMetalV2.bundle` 配合内核 GPU 驱动 |
| 声音、视频与计算 | `native-audio/`、`native-video/`、`native-cdsp/`、`tools/cdsp-npu/` 和机型安装脚本 | [音频插件 2.1](acer-sfa14-11.md#batch-2) `/Library/Audio/Plug-Ins/HAL/X1EAudio.driver`，另有视频编码、NPU 等服务。DSP 固件从 `/private/var/firmware/qcom/x1e80100/ACER/SFA14-11/` 加载 |
| 无线、蓝牙、外屏 | `native-wifi/`、`native-bt/`、[stage5-wifi/](../../tools/stage5-wifi/)、[stage5-bt/](../../tools/stage5-bt/)、`install-dp.sh` | 内核驱动配合 `/usr/local/libexec/` 中的 `x1e-wpa_supplicant`、`x1e-bluetool`、[`x1e-dp0d`](acer-sfa14-11.md#dp-retry) |
| 内置摄像头 | `native-usb/`、`AcerUvc*.h` | 内置 USB 摄像头走 UVC。`stage5-camera/` 是另一套相机方案 |
| 控制台界面 | [monitor/](../../tools/acer-sfa14-11/monitor/) | `/Applications/宏碁控制台.app` 中的 `AcerMonitor`。可单独退出。菜单栏默认接电时显示 CPU 活动量，用电池时显示整机功耗。点击读数打开控制台。在「录制与偏好」中可更换菜单栏显示内容 |
| 系统后台 | [helper/](../../tools/acer-sfa14-11/helper/)、`power.c` | 包内 `Contents/Library/LaunchServices/AcerHelper`。开机启动，负责模式、GPU 曲线、键盘灯、指纹管理和匹配 |
| 读头与锁屏解锁 | [fingerprint/](../../tools/acer-sfa14-11/fingerprint/)、[screen-unlock/](../../tools/acer-sfa14-11/fingerprint/screen-unlock/) | 读头库和工具在 `/usr/local/libexec/acer-touchid/`。包内 `Contents/Library/LoginItems/AcerUnlock.app` 登录后运行，实指匹配后解锁当前会话。开机登录、钥匙串和应用的原生 Touch ID 授权仍走系统原有流程 |
| 听写 | [dictation/](../../tools/acer-sfa14-11/dictation/) | `/Applications/AcerDictation.app` 独立使用 |

系统启动项放在 `/Library/LaunchDaemons/`，登录项放在 `/Library/LaunchAgents/`。控制台对应 `org.unixnu.acer.helper` 和 `org.unixnu.acer.screen-unlock`。音频初始化和 Metal 模块加载任务执行后可以退出。`/usr/local/libexec/` 中的 `*.previous` 留作回退，`*.plist.disabled` 是停用的旧配置。

## 手动诊断与实验

| 内容 | 什么时候运行 |
|---|---|
| `/Applications/AcerDiagnostics/` | 手动启动。`AcerCapture` 检查相机，`AcerShot` 截屏，`AcerLoop` 检查音频回环，`AcerTone` 发测试音，`AcerPermission` 检查权限，`DragReference` 测量窗口拖动。六个工具均未注册开机或登录启动项 |
| `check-*`、`test-*`、[efficiency/](../../tools/acer-sfa14-11/efficiency/)、`tools/perf-suite/`、`tools/frame-pacing/` | 开发者按需调用。测试程序不会随控制台启动 |
| `ff84ba9` 功耗实验和 USB-C 记录 | 相关驱动代码由 `X1E_POWER_LAB` 控制，默认关闭。核对时日用内核没有注册 `debug.x1e_lab` |
| `7497664` 原生指纹认证实验 | `ec34158` 已将其封存为[独立补丁](../../tools/acer-sfa14-11/experiments/native-touchid.patch.disabled)。日常构建不应用，现用的读头和锁屏服务独立工作 |

宏碁用户目录的 `~/acer-test/` 放测试材料与采集结果。`archive/2026-12-net7/` 保存旧的睡眠联网记录。`archive/2026-12-staging-apps/` 保存 11 份旧测试应用（包括四份旧控制台）、原路径清单和校验值，避免 Spotlight 搜出多个控制台。Geekbench 仍在 `gb144/`，只在手动测试时使用。

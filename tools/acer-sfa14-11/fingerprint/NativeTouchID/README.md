# UniXNU NativeTouchID

来源为 [UniXNU/NativeTouchID 的 efd6177](https://github.com/UniXNU/NativeTouchID/tree/efd6177d0dc3057c9be8e8e601cdad8f61c10648)，沿用 [BSD-2-Clause-Patent 许可](LICENSE)。

| 文件 | 复用范围 |
| --- | --- |
| `Catalog.inc` | 取自 `sheng_biometricd.m` 的身份枚举、记录格式、容量查询、模板验证入口、默认命名和录入进度读取 |
| `sheng_auth_alignment.h` | 上游原件，生成录入进度的布局数据 |
| `sheng_auth_private.h` | 保留指纹身份、录入操作、客户端、服务端与目录记录所用的声明 |
| `FingerprintPolicy.h` | 保留持有者文件检查 |
| `stubs` | 上游原件，链接系统自带的 BiometricKit 和 BiometricSupport |

[宏碁适配](../AcerNativeTouchID.m)沿用上游的 `BiometricKitXPCServer` 子类结构。换用 Realtek 传感器的 10 个槽位和 9 次采样。读取主机上已验证的绑定，根据标签向传感器核对每枚指纹。用户标识取自当前控制台会话，不采用固定 UID。原有标签派生出的 UUID 仅供本地目录索引。

这个组件只在调用方进程内创建目录，退出时调用 `closeSession`。不注册系统级 XPC 端点，不提供系统授权凭据。没有打包小米的应用、FPC1020 固件、后台服务或锁屏插件。

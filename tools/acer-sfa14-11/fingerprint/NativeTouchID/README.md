# UniXNU NativeTouchID

来源为 [UniXNU/NativeTouchID 的 efd6177](https://github.com/UniXNU/NativeTouchID/tree/efd6177d0dc3057c9be8e8e601cdad8f61c10648)，沿用 [BSD-2-Clause-Patent 许可](LICENSE)。

| 文件 | 复用范围 |
| --- | --- |
| `Catalog.inc` | 取自 `sheng_biometricd.m` 的身份枚举、记录格式、容量查询、模板验证入口、默认命名和录入进度读取 |
| `sheng_auth_alignment.h` | 上游原件，生成录入进度的布局数据 |
| `sheng_auth_private.h` | 保留身份、录入、匹配、配置和 XPC 服务所用声明；身份过滤拒绝截断或计数不符的数据 |
| `FingerprintPolicy.h` | 保留持有者文件检查 |
| `stubs` | 上游原件，链接系统自带的 BiometricKit 和 BiometricSupport |

[宏碁适配](../AcerNativeTouchID.m)沿用上游的 `BiometricKitXPCServer` 子类结构。换用 Realtek 传感器的 10 个槽位和 9 次采样。读取主机上已验证的绑定，根据标签向传感器核对每枚指纹。用户标识取自当前控制台会话，不采用固定 UID。原有标签派生出的 UUID 仅供本地目录索引。

`libAcerNativeTouchID` 保留进程内调用方式，退出时调用 `closeSession`。新增的 [AcerTouchIDServer.m](../AcerTouchIDServer.m) 复用上游的 Mesa 设备记录、XPC 监听和操作队列生命周期，按需调用 Realtek 组件。USB 会话只在请求期间持有，空闲不轮询。

上游包含 BIO 解锁和 ACM 匹配，完整链路还依赖 `UniXNU-sheng` 的内核实现。当前宏碁版本提供录入、芯片内识别和目录管理，原生解锁和带凭据的匹配尚未实现，当前返回 `ENOTSUP`。XPC 连接使用 Apple 基类的权限检查。

宏碁的只读 System 卷没有上游 `/usr/libexec` 挂载覆盖机制，因此安装器在 Data 卷注册 `org.unixnu.acer.biometrickitd`，停用 Apple 原任务并接管同一个 `com.apple.biometrickitd` Mach 服务；卸载时恢复原任务。没有修改 Apple 二进制、锁屏规则或密钥包，没有打包 FPC1020 固件、授权插件或独立图形应用。详见[测试与恢复](../TESTING.md)。

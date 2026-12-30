# 宏碁指纹测试

适用内置 Realtek `3274:9003`、macOS 27.3（26C62）。代码基于 UniXNU/NativeTouchID。控制台 3.1 已将指纹 XPC 服务合并到 [AcerHelper](../helper/README.md)，下文独立服务的安装与恢复步骤适用于初装或旧版。

本页测试录入、芯片内识别及目录管理。已登录会话的解锁由[锁屏助手](screen-unlock/README.md)处理。命令行比对不会解锁，sudo、钥匙串、应用授权和 Apple Pay 也未接入原生 Touch ID。

## 先在系统设置测试

打开“系统设置 → 触控 ID 与密码 → 添加指纹”，输入本机账户密码，然后在电源键上轻放、抬起同一根手指。按提示采样。进入“获取指纹边缘”后，继续用同一根手指轻放和抬起，直至界面提示完成。

完成录入后检查系统设置中能否显示、改名和删除该指纹，并按下面的 `identify` 命令检查芯片匹配。芯片在边缘确认之前就可能保存已核验的模板。若中途取消，请先查看已录入的指纹，避免重复录入。

## 终端测试与诊断

在宏碁登录并解锁桌面，打开终端。若系统设置正在录入，先取消，再使用命令行。

1. 运行 `sudo acer-fingerprint status` 查看容量和已有指纹。总容量为 10 枚。
2. 运行 `sudo acer-fingerprint enroll`，在电源键读头上轻放并抬起同一根手指，完成九次采样；随后再放一次作独立核验。只有核验通过才保存账户绑定并输出 UUID。请记录 UUID。
3. 运行 `sudo acer-fingerprint identify`，同一根手指应返回同一个 UUID；换未录入的手指应失败。再次运行，不触摸应在约 30 秒后超时。
4. 运行 `sudo acer-fingerprint rename UUID '右手食指'`，再运行 `status`，应显示新名称。将 `UUID` 替换为上一步输出的实际值。
5. 重启或睡眠唤醒后，再运行 `status` 和 `identify`，检查名称、UUID 和匹配均保留。
6. 运行 `sudo acer-fingerprint remove UUID`，随后 `status` 中应消失。只有这一枚时，`identify` 应报告没有已录入指纹。

录入期间随时按 Ctrl-C 可取消；未核验的新模板会撤回。录入不触摸约 90 秒后超时。重复录同一根手指、放置不完整和满容量的反馈也请留意。删除只针对选定绑定，不清空 Windows 或未知来源的槽位。

## 系统设置

关闭后重新打开“系统设置 → 触控 ID 与密码”。已实机确认能发现内置读头、读取设备状态和空目录，并通过密码验证进入指纹采样页。录入和锁屏解锁的后续结果见[实测记录](../../../docs/zh-CN/acer-sfa14-11.md)。完成命令行录入后，也可在这里检查目录。若系统设置的认证步骤不通过，继续用上面的命令行测试，并记录具体提示，不能据此认定芯片不支持录入。

“使用触控 ID 解锁 Mac”等授权选项不属于本轮可用功能。LocalAuthentication 当前应继续返回不可用。

## 检查和恢复

无触摸检查（不会录入或删除）：

```sh
sudo /usr/local/libexec/acer-touchid/check-reader
sudo /usr/local/libexec/acer-touchid/check-native
```

前者检查目录、物理槽位、会话互斥、取消和身份过滤；后者确认无权限的测试客户端被系统服务拒绝，且原生授权仍不可用。系统设置的连接另由 Apple 自带客户端验证。

独立安装的旧版本可用以下命令恢复 Apple 原服务。使用控制台 3.1 时先看[整包回退步骤](../helper/README.md)。

```sh
sudo bash /usr/local/libexec/acer-touchid/install.sh --uninstall
```

此操作停用宏碁 XPC 服务、恢复 Apple `biometrickitd`，保留指纹模板、绑定和安装包。不需要修改锁屏规则或系统密钥包。

## 从源码重建

在仓库根目录执行：

```sh
bash tools/acer-sfa14-11/fingerprint/build.sh /absolute/output/directory
```

将完整输出目录复制到宏碁，由 root 持有并保护，然后在该目录运行 `sudo bash install.sh`。安装器检查系统构建号、X1E 平台、读头、签名和无触摸检查，更新失败时恢复先前服务。库、安装器及上游许可证一起分发。二进制和本机绑定不入库。

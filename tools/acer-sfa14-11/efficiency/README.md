# 宏碁 SFA14-11 能效曲线

用这台机器上的 X1E 驱动测单线程、12 线程和 Metal 的 FP32 计算。每个频点都单独启动负载。控制端只负责收数据和画图。实机结果见[实测记录](../../../docs/zh-CN/acer-sfa14-11.md#cpu-与-gpu-能效曲线)。

## 复测

在宏碁开发系统上进入本目录。接好电源并等电池停止充电，保持屏幕、后台任务、散热和电源模式一致。测试会要求管理员权限以读取固件功耗记录和临时调整频率。准备好 Xcode 命令行工具与 Python 3 后运行以下命令。

```sh
work=$(mktemp -d)
xcrun clang -O3 -Wall -Wextra -arch arm64 -fobjc-arc -framework Metal -framework Foundation point.m -o "$work/point"
cp sweep.py "$work/"
sudo python3 "$work/sweep.py" > "$work/sweep.csv" 2> "$work/sweep.log"
python3 report.py "$work/sweep.csv" --out "$work/curve"
```

产物为自包含的 `curve.html` 和按频率汇总的 `curve.csv`。分析也可在另一台电脑上完成。默认每个频点采三条完整秒记录，第一轮随机交错，第二轮倒序，每轮前后各测一次空闲。可单独复测峰值附近和最高档位，例如本次使用以下命令。

```sh
sudo python3 "$work/sweep.py" --rounds 1 --seconds 7 --seed 53 -- \
  1/8 1/9 1/10 1/11 1/12 12/4 12/5 12/6 12/7 12/12 \
  -1/4 -1/5 -1/6 -1/7 -1/11 > "$work/confirm.csv" 2> "$work/confirm.log"
sudo python3 "$work/sweep.py" --rounds 1 --seconds 7 --seed 54 -- -1/8 -1/9 -1/10 > "$work/high.csv" 2> "$work/high.log"
python3 report.py "$work/sweep.csv" --extra 7 "$work/confirm.csv" --extra 7 "$work/high.csv" --out "$work/curve"
```

参数为线程数/档位编号。CPU 线程数 1 到 12，档位 0 到 12。GPU 用 -1，档位 1 到 11。频率表见 `point.m`。只在 CPU 自动调频模式 3、GPU 自动档且未超频时启动。全核测试先让调度器启用全部核心，再让三簇同频。CPU 手动模式会让驱动保持内存带宽请求，GPU 测试保留 CPU 自动调频。该差异也计入整机功耗。

每个点结束、收到中断信号或温度达到 90 °C 和系统温度限制减 3 °C 中较低者时恢复自动模式。过温窗口跳过并记入日志。若进程被强杀，核对这三项并按测试前读数恢复。本机的初始值分别为 3、1、0。

```sh
sysctl debug.x1e_cpufreq_gov debug.x1e_core_span debug.x1e_gpu_opp_lock
```

## 读图

- CPU 每个线程执行 8 条独立的四路 NEON 乘加链，检查每批结果范围。GPU 用三个在途命令缓冲区，核对完成状态和抽样结果。一次标量乘加计两次运算。吞吐只统计已完成批次。
- 至少预热 750 毫秒，再等下一条固件记录完成才开始计量。每约 20 毫秒采样驱动报告的频率和最高温度。驱动读数反映调频档位，不能独立证明每个时钟周期的实际频率。
- `report.py` 剔除频率不符、记录不连续、时长异常或 CPU 时间不足预期 95% 等整组窗口。剔除原因写到标准错误，原始数据保留。各窗口在同一频率下合并，吞吐按总运算量除以实际用时，整机功耗取固件等长秒记录均值。长测因而占更高权重。竖线为各窗口能效的最小值和最大值。
- 主曲线使用固件 `debug.x1e_power_ring` 的整机通道，未扣空闲。每瓦吞吐等于每焦耳运算量。同量计算节能比例等于 1 减去最高频能效与当前能效的比值。限时任务可改用性能门槛。95% 是可调的选档偏好。
- 汇总中的 `cpu_w` 和 `cpu_gflop_j` 只计三簇供电，单线程低功耗时相对误差大。此机 GPU 计算时独立读数仍为零，原始 `gpu_w` 不用于推算显卡功耗。整机口径包含内存、散热、其他硬件和后台进程。
- 分析自测用 `python3 -B -m unittest`。短时计算曲线适合筛选频点，持续散热、日用交互、图形渲染和带宽瓶颈需要分别验证。

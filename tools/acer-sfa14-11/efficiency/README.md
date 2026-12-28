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

## Geekbench 7 混合负载复核

先用前面的固定计算量测出高效区，再用 Geekbench 7.1.2 对比少数候选档和正常调度。此处每个设置跑一次完整套件，CPU 按单核和多核分段，GPU 使用 Metal。需要宏碁开发系统、已安装的 Geekbench 7 和 Python 3，工具不包含 Geekbench。

免费版联网后自动向 Geekbench Browser 上传系统信息和成绩，成绩可能公开。采集脚本仅保留项目标记、成绩和功耗数据，不记录系统详情或成绩认领链接。采集进程通过 sudo 读固件功耗计，跑分程序以原登录用户身份启动。

```sh
cli="/Applications/Geekbench 7.app/Contents/Resources/geekbench7"
out=$(mktemp -d)
profile_geekbench() {
    local name=$1
    shift
    sudo python3 -Bu geekbench.py "$cli" "$@" > "$out/$name.csv" 2> "$out/$name.log" || return 1
    sleep 10
}
profile_geekbench cpu-2515 --cpu-max 2515200
profile_geekbench gpu-800 --gpu-max 800
profile_geekbench cpu-auto --cpu-max 0
profile_geekbench gpu-1000 --gpu-max 1000
profile_geekbench cpu-1920 --cpu-max 1920000
profile_geekbench gpu-auto --gpu-max 0
profile_geekbench cpu-2976 --cpu-max 2976000
profile_geekbench gpu-925 --gpu-max 925
python3 geek_report.py "$out"/cpu-*.csv "$out"/gpu-*.csv --out "$out/geek-results.csv"
```

**自动调频加上限。** `--cpu-max` 使用 kHz，单核、多核全程共用一个上限。三簇按负载独立调频，保留核心选择、内存带宽跟随和系统温控。`--gpu-max` 使用 MHz，包含唤醒时的频率请求，空闲仍可休眠。两个选项中传 0 分别取得各自的默认基准。每次只设一项，退出后恢复。每个测试阶段检查频率读数是否超过上限。曲线以同一套件的默认结果为 100%，各点按上限排列。图中右端的自动点按该轮回报的最高频率定位。

驱动接口为 `debug.x1e_cpufreq_max_khz` 和 `debug.x1e_gpu_max_opp`，后者接收硬件档位编号，脚本按 MHz 换算。两项均默认 0，不写入持久设置。若采集进程被强杀，可用 `sudo sysctl debug.x1e_cpufreq_max_khz=0 debug.x1e_gpu_max_opp=0` 撤销本次设置。

**复现早期的固定频率测试。** `--cpu` 的两个数依次为单核、多核频率，单位 kHz。收到多核阶段标记时切换档位。CPU 手动模式下所有簇同频、全部核心可供调度，内存带宽请求保持不变。这些也会影响功耗。手动模式到 90 °C 或触及系统限制前 3 °C 时中止。自动模式由原有系统温控管理。`--gpu` 的数值为 MHz，0 表示自动。采集结束恢复原调频设置。

- `geek_report.py` 读取同名 CSV 和日志，输出汇总 CSV 和可交互的 HTML。分项按 Geekbench 打印的起点划分，计入项目间等待，排除程序初始化和上传。整机功耗由固件秒记录按与测试窗口重叠的时长加权。轮询约 100 毫秒，跨项目的秒记录只能按时间比例分摊。末尾来不及取得的部分秒不外推，计入比例见 `coverage`。
- `target_mhz` 为固定频率，`ceiling_mhz` 为自动调频的上限。二者都为 0 表示默认调频。`min_mhz` 和 `max_mhz` 来自三簇或 GPU 非零频率回报。`target_fraction` 为固定档命中的样本比例。`gpu_zero_fraction` 单列 GPU 回报 0 MHz 的采样占比。GPU 唤醒过渡可能出现其他档位，采样比例不等于实际工作量占比。
- 仅在相同套件内比较每瓦得分。每瓦得分是综合分数与平均整机功耗的比值。不同设置的运行时长和执行工作量可能变化，阶段耗能无法直接换算成相同任务的省电百分比。命令行仅输出总分，分项只看功耗、计量时长与温度。Metal 计算不能替代游戏帧率测试。

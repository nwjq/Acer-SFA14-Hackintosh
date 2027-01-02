// SPDX-License-Identifier: MIT
import AppKit
import ServiceManagement
import SwiftUI

func formatted(_ v: Double, _ digits: Int = 1) -> String {
    guard v.isFinite && v >= 0 else { return "—" }
    return String(format: "%.*f", digits, v)
}
func pct(_ v: Double, _ digits: Int = 0) -> String {
    v < 0 ? "—" : formatted(v, digits) + "%"
}
func videoRate(_ rate: Double) -> String {
    rate < 0 ? "—" : formatted(rate, rate > 0 && rate < 1 ? 1 : 0) + " 帧/秒"
}
func coolingName(_ id: Int32) -> String? {
    switch id {
    case 1: "节能"
    case 2, 3: "均衡"
    case 4, 5: "性能"
    case 6, 7: "高性能"
    default: nil
    }
}
func bytes(_ v: UInt64) -> String {
    if v == UInt64.max { return "—" }
    if v == 0 { return "0 MB" }
    if v < 1 << 20 { return "<1 MB" }
    if v < 1 << 30 { return "\(v >> 20) MB" }
    return formatted(Double(v) / 1073741824) + " GB"
}
func duration(_ minutes: Int32) -> String? {
    guard minutes > 0 && minutes < 6000 else { return nil }
    return minutes < 60 ? "\(minutes) 分钟" : "\(minutes / 60) 小时 \(minutes % 60) 分"
}

extension AcerReading {
    var onBattery: Bool { connected == 0 }
    var automaticCurve: Curve { onBattery ? .watts : .work }
    /// Battery terminal power, positive while it supplies the machine.
    /// No sensor reports whole-machine power while the adapter is in.
    var systemWatts: Double {
        guard onBattery, millivolts > 0, milliamps < 0 else { return -1 }
        return Double(millivolts) * Double(-milliamps) / 1e6
    }
    var chargeWatts: Double {
        guard !onBattery, millivolts > 0, milliamps > 0 else { return -1 }
        return Double(millivolts) * Double(milliamps) / 1e6
    }
}

struct PointInTime {
    let date: Double
    let work: Double
    let watts: Double
    let mode: Int32
}

enum BarLabel: String, CaseIterable {
    case automatic = "power", heat, load, icon
    var title: String {
        switch self {
        case .automatic: "活动量 / 功耗（自动）"
        case .heat: "温度和风扇"
        case .load: "CPU 占用"
        case .icon: "仅图标"
        }
    }
}

/// A hardware service that Acer Helper starts at boot (helper/Modules.m).
struct Module {
    let id, title, detail, symbol: String
    static let all = [
        Module(id: "org.x1e.wifi.supplicant", title: "无线网络", detail: "连接 Wi-Fi", symbol: "wifi"),
        Module(id: "org.x1e.bluetool", title: "蓝牙", detail: "启动蓝牙芯片", symbol: "dot.radiowaves.left.and.right"),
        Module(id: "local.acer.sfa14-11.audio", title: "声音", detail: "开机时启动扬声器和麦克风，做完就退出", symbol: "speaker.wave.2.fill"),
        Module(id: "org.x1e.dp0", title: "外接显示器", detail: "处理显示器的插拔", symbol: "display"),
        Module(id: "com.x1e.vt-encoderd", title: "视频硬件编码", detail: "录屏、导出视频更快更省电", symbol: "video.fill"),
        Module(id: "org.x1e.metal-modules", title: "图形编译文件", detail: "系统更新后补齐，做完就退出", symbol: "cube.fill"),
        Module(id: "local.acer.live-text", title: "AI 芯片（NPU）", detail: "加速系统的 AI 识别，如图片选字", symbol: "text.viewfinder"),
    ]
    static func installed() -> [Module] {
        all.filter { FileManager.default.fileExists(atPath: "/Library/Application Support/Acer/Modules/\($0.id).plist") }
    }
}

enum Tab: String, CaseIterable {
    case daily, readings, gpu, settings
    var title: String {
        switch self {
        case .daily: "常用"
        case .readings: "监测"
        case .gpu: "GPU"
        case .settings: "设置"
        }
    }
    var symbol: String {
        switch self {
        case .daily: "house.fill"
        case .readings: "waveform.path.ecg"
        case .gpu: "slider.horizontal.3"
        case .settings: "gearshape.fill"
        }
    }
}

enum Curve: String {
    case watts, work

    var title: String { self == .watts ? "整机功耗" : "CPU 活动量" }
    var symbol: String { self == .watts ? "bolt.fill" : "waveform.path.ecg" }

    func value(in reading: AcerReading) -> Double {
        self == .watts ? reading.systemWatts : reading.work
    }

    func label(for value: Double) -> String {
        guard value.isFinite, value >= 0 else { return "—" }
        return self == .watts ? formatted(value) + "W" : pct(value, 1)
    }
}

private final class Meter {
    private var state = AcerSampler()
    private let queue = DispatchQueue(label: "org.x1e.monitor.read", qos: .utility)

    func read(fan: Bool, light: Bool, _ reply: @escaping (AcerReading, Int32, Int32) -> Void) {
        queue.async {
            let result = acerRead(&self.state, fan ? 1 : 0)
            let value = light ? acerKeyboardLight() : -1
            let row = light ? acerTopRow() : -1
            DispatchQueue.main.async { reply(result, value, row) }
        }
    }

    func submit(_ action: @escaping () -> Int32, reply: @escaping (Int32) -> Void) {
        queue.async {
            let error = action()
            DispatchQueue.main.async { reply(error) }
        }
    }
}

@MainActor
final class Monitor: ObservableObject {
    static let history = 1800.0

    /// Only a panel that can be seen is laid out again for a new reading. The menu bar item reads it by itself.
    var reading: AcerReading { willSet { if visible { objectWillChange.send() } } }
    @Published var period = 60
    @Published var message = ""
    @Published var pinned: Bool { didSet { store.set(pinned, forKey: "pinned"); pinChanged?() } }
    @Published var label: BarLabel { didSet { store.set(label.rawValue, forKey: "label"); update() } }
    @Published var curve: Curve?
    @Published var recording: Date?
    @Published var openAtLogin = SMAppService.mainApp.status == .enabled
    @Published var keyLight: Int32 = -1
    @Published var settingLight = false
    @Published var topRow: Int32 = -1
    @Published var settingTopRow = false
    @Published var threadClock: Int32 = -1
    @Published var tab: Tab {
        didSet {
            guard tab != oldValue else { return }
            store.set(tab.rawValue, forKey: "tab")
            if tab == .gpu { draft = max(0, gpu.requested) }
            if tab == .settings { modules = Module.installed() }
            schedule()
            update()
        }
    }
    /// Off: nothing is read in the background. Opening the panel or changing something still reads once.
    @Published var monitoring: Bool {
        didSet {
            store.set(monitoring, forKey: "monitoring")
            schedule()
            update()
        }
    }
    @Published var draft: Int32 = 0
    private(set) var modules = Module.installed()
    @Published var sending: Int32?
    private(set) var gpu = AcerGPU(requested: -1, applied: -1, startup: -1)

    var pinChanged: (() -> Void)?
    var onRead: (() -> Void)?
    var close: (() -> Void)?

    private(set) var samples = [PointInTime]()
    private var rows = [String]()
    private var timer: Timer?
    private var visible = false
    private var screenOff = false
    private var readingNow = false
    private let meter = Meter()
    private let store = UserDefaults.standard

    init(preview: AcerReading? = nil, samples: [PointInTime] = []) {
        var blank = AcerReading()
        blank.work = -1
        blank.mode = -1
        blank.connected = -1
        blank.swapped = UInt64.max
        reading = preview ?? blank
        if preview != nil {
            keyLight = 1
            topRow = 1
            threadClock = 1
            modules = Module.all
            gpu = AcerGPU(requested: acerGPUDaily(), applied: acerGPUDaily(), startup: acerGPUDaily())
        } else {
            gpu = acerGPURead()
            topRow = acerTopRow()
            threadClock = acerThreadClock()
        }
        draft = max(0, gpu.requested)
        self.samples = samples
        pinned = store.bool(forKey: "pinned")
        tab = Tab(rawValue: store.string(forKey: "tab") ?? "") ?? .daily
        monitoring = store.object(forKey: "monitoring") as? Bool ?? true
        label = BarLabel(rawValue: store.string(forKey: "label") ?? "") ?? .automatic
        if preview != nil { return }
        for (name, off) in [(NSWorkspace.screensDidSleepNotification, true), (NSWorkspace.screensDidWakeNotification, false)] {
            NSWorkspace.shared.notificationCenter.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.screen(off: off) }
            }
        }
    }

    /// Whole-machine power on battery, CPU activity on the adapter, unless picked by hand.
    var shownCurve: Curve { curve ?? reading.automaticCurve }

    var recent: [PointInTime] {
        let cutoff = reading.time - Double(period)
        return samples.filter { $0.date >= cutoff }
    }

    func update() {
        guard !readingNow else { return }
        readingNow = true
        // Reading the fan talks to the embedded controller, so skip it when nobody looks.
        meter.read(fan: visible && tab == .readings || monitoring && label == .heat || recording != nil,
                   light: visible && !screenOff) { [weak self] item, light, row in
            guard let self else { return }
            self.readingNow = false
            if !self.settingLight && light >= 0 && light != self.keyLight { self.keyLight = light }
            if !self.settingTopRow && row >= 0 && row != self.topRow { self.topRow = row }
            if item.work >= 0 {
                self.samples.removeAll { $0.date < item.time - Self.history }
                self.samples.append(PointInTime(date: item.time, work: item.work, watts: item.systemWatts, mode: item.mode))
            }
            if self.visible {
                self.gpu = acerGPURead()
                if self.sending == self.gpu.requested { self.sending = nil }
            }
            self.reading = item
            if self.recording != nil { self.rows.append(Self.row(item)) }
            self.onRead?()
        }
    }

    /// Once a second with the panel open or while recording, every five seconds for the menu bar, not at all with the screen off.
    /// Without monitoring only the GPU page, which shows when the driver takes a curve, keeps reading.
    func run(visible: Bool) {
        if visible { objectWillChange.send() }
        self.visible = visible
        schedule()
        update()
    }
    private func screen(off: Bool) {
        screenOff = off
        schedule()
        guard !off else { return }
        update()
        // Loads are the difference between two readings.
        DispatchQueue.main.asyncAfter(deadline: .now() + 1) { [weak self] in self?.update() }
    }
    private func schedule() {
        let step = recording != nil ? 1.0 : screenOff || !monitoring && !(visible && tab == .gpu) ? 0 : visible ? 1.0 : 5.0
        guard timer?.timeInterval ?? 0 != step else { return }
        timer?.invalidate()
        timer = nil
        guard step > 0 else { return }
        let next = Timer(timeInterval: step, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.update() }
        }
        next.tolerance = step * 0.12
        RunLoop.main.add(next, forMode: .common)
        timer = next
    }

    private func report(_ error: Int32, _ action: String) {
        say(error == ENOTCONN || error == ETIMEDOUT
            ? "无法连接 Acer Helper，请检查后台服务" : "\(action)失败（\(error)）")
    }

    func setKeyLight(_ on: Bool) {
        guard !settingLight else { return }
        settingLight = true
        meter.submit({ acerSetKeyboardLight(on ? 1 : 0) }) { [weak self] error in
            guard let self else { return }
            self.settingLight = false
            if error == 0 { self.keyLight = on ? 1 : 0 }
            else { self.report(error, "键盘背光设置") }
            self.update()
        }
    }

    func setTopRow(_ symbols: Bool) {
        guard !settingTopRow else { return }
        settingTopRow = true
        meter.submit({ acerSetTopRow(symbols ? 1 : 0) }) { [weak self] error in
            guard let self else { return }
            self.settingTopRow = false
            if error == 0 { self.topRow = symbols ? 1 : 0 }
            else { self.report(error, "功能键设置") }
            self.update()
        }
    }

    func setThreadClock(_ on: Int32) {
        guard on != threadClock else { return }
        meter.submit({ acerSetThreadClock(on) }) { [weak self] error in
            guard let self else { return }
            self.threadClock = acerThreadClock()
            if error != 0 { self.report(error, "调频切换") }
        }
    }

    func choose(_ mode: Int32) {
        meter.submit({ acerSelectMode(mode) }) { [weak self] error in
            guard let self else { return }
            if error == 0 { self.reading.mode = mode }
            else { self.report(error, "模式切换") }
            self.update()
        }
    }

    func setGPU(_ value: Int32, live: Bool, startup: Bool) {
        meter.submit({ acerGPUSet(value, live ? 1 : 0, startup ? 1 : 0) }) { [weak self] error in
            guard let self else { return }
            guard error == 0 else { self.report(error, "GPU 设置"); return }
            self.confirmGPU(value, live: live, startup: startup)
        }
    }

    private func confirmGPU(_ value: Int32, live: Bool, startup: Bool) {
        gpu = acerGPURead()
        draft = value
        if startup {
            guard gpu.startup == value else { say("无法核对开机曲线"); return }
            say(value == 0 ? "开机使用原厂曲线" : "已保存开机曲线")
        }
        if live && gpu.requested != value {
            sending = value
            DispatchQueue.main.asyncAfter(deadline: .now() + 5) { [weak self] in
                guard let self, self.sending == value else { return }
                self.sending = nil
                self.gpu = acerGPURead()
                if self.gpu.requested != value { self.say("驱动未收到请求，请检查 GPU 调节服务") }
            }
        }
        update()
    }

    func batterySettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.Battery-Settings.extension") {
            NSWorkspace.shared.open(url)
        }
    }

    // Reopen the signed session agent. Its own window manages permissions
    // and the keychain, even when launched from the control panel.
    func openUnlockSettings() {
        let agent = Bundle.main.bundleURL.appendingPathComponent("Contents/Library/LoginItems/AcerUnlock.app")
        guard Bundle(url: agent)?.bundleIdentifier == "org.unixnu.acer.screen-unlock" else {
            say("未找到内置指纹组件，请重新安装宏碁控制台")
            return
        }
        close?()
        NSWorkspace.shared.openApplication(at: agent, configuration: .init()) { _, error in
            if let error { DispatchQueue.main.async { NSApp.presentError(error) } }
        }
    }

    func toggleLogin() {
        do {
            if openAtLogin { try SMAppService.mainApp.unregister() } else { try SMAppService.mainApp.register() }
        } catch {
            say("登录启动设置失败：\(error.localizedDescription)")
        }
        openAtLogin = SMAppService.mainApp.status == .enabled
    }

    func say(_ text: String) {
        message = text
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.5) { [weak self] in
            if self?.message == text { self?.message = "" }
        }
    }

    // MARK: Recording

    private static let columns = "时间,整机功耗W,充电功率W,CPU活动量%,CPU占用%,C0_GHz,C0%,C0°C,C1_GHz,C1%,C1°C,C2_GHz,C2%,C2°C,"
        + "GPU_MHz,GPU%,GPU°C,SoC°C,风扇RPM,硬解帧每秒,硬编帧每秒,电量%,内存MB,调度,散热档"
    private static let stamp: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd HH:mm:ss"
        return f
    }()
    /// An unavailable value stays empty instead of looking like a measured zero.
    private static func row(_ m: AcerReading) -> String {
        func n(_ v: Double, _ digits: Int = 1) -> String { v < 0 ? "" : String(format: "%.*f", digits, v) }
        var cells = [stamp.string(from: .now), n(m.systemWatts, 2), n(m.chargeWatts, 2), n(m.work), n(m.cpu)]
        for c in [m.c0, m.c1, m.c2] { cells += [n(c.ghz, 3), n(c.percent), n(c.degrees)] }
        cells += [n(Double(m.megahertz), 0), n(m.gpu), n(m.gpuTemp), n(m.soc), n(Double(m.fan), 0),
                  n(m.decodeRate), n(m.encodeRate), n(Double(m.battery), 0),
                  m.ram > 0 ? "\(m.inUse >> 20)" : "", m.mode == 2 ? "省电" : m.mode == 1 ? "正常" : "",
                  coolingName(m.cooling) ?? ""]
        return cells.joined(separator: ",")
    }

    func toggleRecording() {
        guard recording != nil else {
            rows = [Self.columns]
            recording = .now
            schedule()
            return
        }
        recording = nil
        schedule()
        let text = "\u{feff}" + rows.joined(separator: "\n") + "\n"
        rows = []
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "宏碁功耗 " + Self.stamp.string(from: .now).replacingOccurrences(of: ":", with: "-") + ".csv"
        NSApp.activate(ignoringOtherApps: true)
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do { try text.write(to: url, atomically: true, encoding: .utf8); say("已保存") }
        catch { say("保存失败：\(error.localizedDescription)") }
    }

    func copyStats() {
        let m = reading
        let lines = [
            "SFA14-11 · " + Self.stamp.string(from: .now),
            "调度 " + (m.mode == 2 ? "省电" : m.mode == 1 ? "正常" : "其他"),
            m.systemWatts >= 0 ? "整机 \(formatted(m.systemWatts)) W（电池输出）" : "整机功耗 接电源时读不到",
            "CPU 占用 \(pct(m.cpu, 1))，频率加权活动量 \(pct(m.work, 1))",
            [m.c0, m.c1, m.c2].enumerated().map { i, c in
                "C\(i) \(formatted(c.ghz, 2)) GHz \(pct(c.percent, 1)) \(formatted(c.degrees)) °C"
            }.joined(separator: " · "),
            "GPU \(formatted(Double(m.megahertz), 0)) MHz \(pct(m.gpu, 1)) \(formatted(m.gpuTemp)) °C",
            m.videoFault != 0 ? "VPU 异常" : "VPU 硬解 \(videoRate(m.decodeRate))，硬编 \(videoRate(m.encodeRate))",
            "SoC \(formatted(m.soc)) °C，风扇 \(formatted(Double(m.fan), 0)) RPM",
            coolingName(m.cooling).map { "散热策略 \($0)（EC \(m.cooling)）" } ?? "散热策略未读到",
            "内存 \(bytes(m.inUse)) / \(bytes(m.ram))，已压缩 \(bytes(m.compressed))，已交换 \(bytes(m.swapped))",
            "电量 \(pct(Double(m.battery)))，\(m.millivolts) mV，\(m.milliamps) mA，\(formatted(m.cellTemp)) °C，"
                + "健康 \(pct(Double(m.health)))，循环 \(m.cycles) 次，停充阈值 \(pct(Double(m.charge)))"
        ]
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(lines.joined(separator: "\n"), forType: .string)
        say("已复制当前读数")
    }
}

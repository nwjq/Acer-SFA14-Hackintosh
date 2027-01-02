// SPDX-License-Identifier: MIT
import SwiftUI

private let blue = Color(red: 0.25, green: 0.56, blue: 1)
private let mint = Color(red: 0.24, green: 0.82, blue: 0.50)
private let teal = Color(red: 0.33, green: 0.78, blue: 0.86)
private let amber = Color(red: 1, green: 0.65, blue: 0.26)
private let soft = Color(white: 0.72)
private let faint = Color(white: 0.52)
let panelBase = Color(red: 0.090, green: 0.100, blue: 0.122)

private let small = Font.system(size: 11, weight: .medium)
private let body13 = Font.system(size: 12.5, weight: .semibold)

private func heat(_ degrees: Double) -> Color {
    degrees < 0 ? soft : degrees >= 85 ? .red : degrees >= 70 ? amber : .white
}

private struct Card<Content: View>: View {
    @ViewBuilder let content: Content
    var body: some View {
        VStack(alignment: .leading, spacing: 8) { content }
            .padding(.horizontal, 12).padding(.vertical, 10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.white.opacity(0.045), in: RoundedRectangle(cornerRadius: 13))
            .overlay(RoundedRectangle(cornerRadius: 13).stroke(.white.opacity(0.075), lineWidth: 0.8))
    }
}

private struct Bar: View {
    let value: Double
    let color: Color
    var height: CGFloat = 4
    var mark: Double = -1
    var body: some View {
        GeometryReader { g in
            Capsule().fill(.white.opacity(0.10))
            Capsule().fill(color).frame(width: g.size.width * min(1, max(0, value / 100)))
            if mark > 0 && mark < 100 {
                Capsule().fill(.white.opacity(0.75)).frame(width: 2, height: height + 4)
                    .offset(x: g.size.width * mark / 100 - 1, y: -2)
            }
        }.frame(height: height)
    }
}

private struct Tag: View {
    let text: String
    let color: Color
    init(_ text: String, _ color: Color) { self.text = text; self.color = color }
    var body: some View {
        Text(text).font(.system(size: 10, weight: .semibold)).foregroundStyle(color)
            .padding(.horizontal, 6).padding(.vertical, 2.5)
            .background(color.opacity(0.14), in: Capsule())
    }
}

private struct Choice<Value: Hashable>: View {
    let items: [(Value, String)]
    let selected: Value
    let pick: (Value) -> Void
    var body: some View {
        HStack(spacing: 2) {
            ForEach(items, id: \.0) { value, title in
                Button { pick(value) } label: {
                    Text(title).font(small).foregroundStyle(value == selected ? .white : soft)
                        .padding(.horizontal, 9).frame(height: 20)
                        .background(value == selected ? Color.white.opacity(0.15) : .clear, in: Capsule())
                        .contentShape(Rectangle())
                }.accessibilityAddTraits(value == selected ? .isSelected : [])
            }
        }.padding(2).background(.white.opacity(0.05), in: Capsule())
    }
}

/// One line over time. The cursor shows the value under the pointer.
struct Trend: View {
    let items: [PointInTime]
    let time: Double
    let period: Int
    let curve: Curve
    let color: Color
    @State private var pointer: CGFloat?

    private func value(_ p: PointInTime) -> Double { curve == .watts ? p.watts : p.work }
    private func text(_ v: Double) -> String { curve == .watts ? formatted(v) + " W" : pct(v, 1) }

    var body: some View {
        let known = items.filter { value($0) >= 0 }
        let peak = known.map(value).max() ?? 0
        let steps: [Double] = curve == .watts ? [5, 10, 20, 30, 40, 60, 80, 120] : [4, 10, 20, 40, 60, 80, 100]
        let top = steps.first { $0 >= peak * 1.08 } ?? steps.last!
        Canvas { ctx, size in
            let width = size.width - 34, height = size.height - 12
            func place(_ p: PointInTime) -> CGPoint {
                CGPoint(x: width * (1 - (time - p.date) / Double(period)), y: 6 + height * (1 - value(p) / top))
            }
            for i in 0...2 {
                let y = 6 + height * CGFloat(i) / 2
                var line = Path()
                line.move(to: CGPoint(x: 0, y: y))
                line.addLine(to: CGPoint(x: width, y: y))
                ctx.stroke(line, with: .color(.white.opacity(0.10)),
                           style: StrokeStyle(lineWidth: 0.8, dash: i == 2 ? [] : [3, 4]))
                let mark = top * Double(2 - i) / 2
                let label = curve == .watts ? formatted(mark, mark == mark.rounded() ? 0 : 1) + "W" : pct(mark)
                ctx.draw(Text(label).font(.system(size: 10)).foregroundColor(faint),
                         at: CGPoint(x: size.width, y: y), anchor: .trailing)
            }
            // Split where samples stopped (sleep, quit) instead of drawing across the gap.
            var runs = [[CGPoint]](), last: PointInTime?
            let stride = max(1, known.count / 300)
            for (i, p) in known.enumerated() where i % stride == 0 || i == known.count - 1 {
                if let last, p.date - last.date <= Double(stride) * 5 + 8 { runs[runs.count - 1].append(place(p)) }
                else { runs.append([place(p)]) }
                last = p
            }
            for run in runs where run.count > 1 {
                var line = Path()
                line.addLines(run)
                var area = line
                area.addLine(to: CGPoint(x: run.last!.x, y: height + 6))
                area.addLine(to: CGPoint(x: run[0].x, y: height + 6))
                area.closeSubpath()
                ctx.fill(area, with: .linearGradient(Gradient(colors: [color.opacity(0.30), color.opacity(0.02)]),
                                                     startPoint: .zero, endPoint: CGPoint(x: 0, y: height + 6)))
                ctx.stroke(line, with: .color(color), style: StrokeStyle(lineWidth: 1.8, lineCap: .round, lineJoin: .round))
            }
            func dot(_ p: CGPoint) {
                ctx.fill(Path(ellipseIn: CGRect(x: p.x - 5, y: p.y - 5, width: 10, height: 10)), with: .color(color.opacity(0.25)))
                ctx.fill(Path(ellipseIn: CGRect(x: p.x - 2.7, y: p.y - 2.7, width: 5.4, height: 5.4)), with: .color(.white))
            }
            if let pointer, let hit = known.min(by: { abs(place($0).x - pointer) < abs(place($1).x - pointer) }) {
                let p = place(hit)
                var line = Path()
                line.move(to: CGPoint(x: p.x, y: 6))
                line.addLine(to: CGPoint(x: p.x, y: height + 6))
                ctx.stroke(line, with: .color(.white.opacity(0.35)), lineWidth: 1)
                dot(p)
                let ago = Int(time - hit.date)
                let when = ago < 2 ? "现在" : ago < 60 ? "\(ago) 秒前" : "\(ago / 60) 分 \(ago % 60) 秒前"
                ctx.draw(Text("\(text(value(hit)))  \(when)").font(.system(size: 10.5, weight: .semibold)).foregroundColor(.white),
                         at: CGPoint(x: min(width - 58, max(58, p.x)), y: 12))
            } else if let p = known.last, time - p.date < 8 {
                dot(place(p))
            }
        }
        .onContinuousHover { phase in
            if case .active(let at) = phase { pointer = at.x } else { pointer = nil }
        }
        .overlay {
            if known.isEmpty {
                Text(curve == .watts ? "接电源时读不到整机功耗，拔掉电源后开始记录" : "正在采样")
                    .font(small).foregroundStyle(faint).padding(.trailing, 34)
            }
        }
        .accessibilityLabel(curve == .watts ? "整机功耗曲线" : "CPU 活动量曲线")
    }
}

struct Panel: View {
    @ObservedObject var model: Monitor

    private func icon(_ name: String, _ color: Color = soft, _ size: CGFloat = 13) -> some View {
        Image(systemName: name).font(.system(size: size, weight: .semibold)).foregroundStyle(color)
    }
    private func title(_ symbol: String, _ text: String, _ color: Color = soft) -> some View {
        HStack(spacing: 6) {
            icon(symbol, color, 12).frame(width: 16)
            Text(text).font(body13)
        }
    }
    private func tool(_ name: String, _ help: String, on: Bool = false, _ action: @escaping () -> Void) -> some View {
        Button(action: action) {
            icon(name, on ? blue : soft, 12).frame(width: 27, height: 27)
                .background(on ? blue.opacity(0.18) : .white.opacity(0.06), in: RoundedRectangle(cornerRadius: 8))
                .contentShape(Rectangle())
        }.help(help).accessibilityLabel(help)
    }

    private var header: some View {
        HStack(spacing: 10) {
            icon("cpu", .white, 17).frame(width: 34, height: 34)
                .background(LinearGradient(colors: [blue, teal], startPoint: .topLeading, endPoint: .bottomTrailing),
                            in: RoundedRectangle(cornerRadius: 9))
            VStack(alignment: .leading, spacing: 1) {
                Text("宏碁控制台").font(.system(size: 15, weight: .bold))
                Text(model.reading.mode < 0 ? "当前系统未提供宏碁调度接口" : "非凡 Pro AI · 骁龙 X Elite")
                    .font(small).foregroundStyle(model.reading.mode < 0 ? amber : soft)
            }
            Spacer()
            tool(model.pinned ? "pin.fill" : "pin", model.pinned ? "取消置顶" : "置顶，点别处也不收起", on: model.pinned) { model.pinned.toggle() }
            tool("xmark", "收起") { model.close?() }
        }
    }

    private var tabs: some View {
        HStack(spacing: 3) {
            ForEach(Tab.allCases, id: \.self) { tab in
                let on = model.tab == tab
                Button { model.tab = tab } label: {
                    HStack(spacing: 5) {
                        icon(tab.symbol, on ? .white : soft, 11)
                        Text(tab.title).font(body13).foregroundStyle(on ? .white : soft)
                        if tab == .readings && model.recording != nil { Circle().fill(.red).frame(width: 6, height: 6) }
                    }
                    .frame(maxWidth: .infinity).frame(height: 27)
                    .background(on ? blue.opacity(0.42) : .clear, in: RoundedRectangle(cornerRadius: 8))
                    .contentShape(Rectangle())
                }.accessibilityAddTraits(on ? .isSelected : [])
            }
        }.padding(3).background(.white.opacity(0.055), in: RoundedRectangle(cornerRadius: 11))
    }

    private func toggle(_ name: String, _ isOn: Bool, _ set: @escaping (Bool) -> Void) -> some View {
        Toggle(name, isOn: Binding(get: { isOn }, set: set)).labelsHidden().toggleStyle(.switch).controlSize(.small)
    }

    private func modeButton(_ mode: Int32, _ text: String, _ symbol: String, _ color: Color, _ help: String) -> some View {
        let on = model.reading.mode == mode
        return Button { model.choose(mode) } label: {
            HStack(spacing: 6) {
                icon(symbol, on ? color : soft, 12)
                Text(text).font(body13).foregroundStyle(on ? color : soft)
            }
            .frame(maxWidth: .infinity).frame(height: 32)
            .background(on ? color.opacity(0.16) : .white.opacity(0.04), in: RoundedRectangle(cornerRadius: 9))
            .overlay(RoundedRectangle(cornerRadius: 9).stroke(on ? color.opacity(0.65) : .clear, lineWidth: 1.2))
            .contentShape(Rectangle())
        }
        .disabled(model.reading.mode < 0).help(help).accessibilityAddTraits(on ? .isSelected : [])
    }

    private var modes: some View {
        Card {
            HStack(spacing: 8) {
                modeButton(1, "正常", "bolt.fill", blue, "按负载动态提速，优先流畅")
                modeButton(2, "省电", "leaf.fill", mint, "优先降低 CPU 和 GPU 频率，风扇策略改为节能，同时打开系统的低电量模式")
            }
            if model.threadClock >= 0 {
                HStack(spacing: 8) {
                    icon("cpu", blue, 14).frame(width: 22)
                    Text("处理器调频").font(body13)
                    Spacer()
                    Choice(items: [(Int32(1), "一加"), (Int32(0), "原来")], selected: model.threadClock, pick: model.setThreadClock)
                }.padding(.horizontal, 3)
                    .help("一加：线程换核后，用量记录跟着走，提频更准。原来：只看每个核有多忙。点一下立即生效，正常和省电两种模式都适用。")
            }
            if model.keyLight >= 0 {
                HStack(spacing: 8) {
                    icon("keyboard", model.keyLight == 1 ? blue : soft, 14).frame(width: 22)
                    Text("键盘背光").font(body13)
                    Spacer()
                    Text("Fn + 空格").font(small).foregroundStyle(faint)
                    toggle("键盘背光", model.keyLight == 1, model.setKeyLight).disabled(model.settingLight)
                }.padding(.horizontal, 3)
            }
            if model.topRow >= 0 {
                HStack(spacing: 8) {
                    icon("sun.max", model.topRow == 1 ? blue : soft, 14).frame(width: 22)
                    Text("F1–F12 用作功能键").font(body13)
                    Spacer()
                    toggle("F1–F12 用作功能键", model.topRow == 1, model.setTopRow).disabled(model.settingTopRow)
                }.padding(.horizontal, 3)
                    .help("打开后直接按是键帽上的功能：F3 调度中心，F7 开关触控板，F12 截屏；按住 Fn 才是 F1 到 F12。F8 到 F11 没有图标，一直是普通功能键。")
            }
        }
    }

    private func stat(_ name: String, _ value: String, _ color: Color = .white) -> some View {
        VStack(alignment: .trailing, spacing: 1) {
            Text(name).font(.system(size: 10, weight: .medium)).foregroundStyle(faint)
            Text(value).font(.system(size: 12.5, weight: .bold, design: .rounded)).foregroundStyle(color)
        }
        .padding(.horizontal, 9).padding(.vertical, 5)
        .background(.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 8))
    }

    private func cluster(_ name: String, _ c: AcerCluster) -> some View {
        VStack(spacing: 5) {
            HStack {
                Text(name).foregroundStyle(soft)
                Spacer()
                Text(pct(c.percent))
            }.font(.system(size: 11.5, weight: .bold))
            Bar(value: c.percent, color: c.percent >= 70 ? amber : c.percent >= 35 ? blue : mint)
            HStack {
                Text(formatted(c.ghz, 2) + "G")
                Spacer()
                Text(formatted(c.degrees, 0) + "°").foregroundStyle(heat(c.degrees) == .white ? soft : heat(c.degrees))
            }.font(small).foregroundStyle(soft)
        }
        .padding(8).background(.white.opacity(0.045), in: RoundedRectangle(cornerRadius: 9))
    }

    private var performance: some View {
        let r = model.reading, curve = model.shownCurve, watts = curve == .watts
        let color = watts ? blue : teal
        let values = model.recent.map { watts ? $0.watts : $0.work }.filter { $0 >= 0 }
        let mean = values.isEmpty ? -1 : values.reduce(0, +) / Double(values.count)
        let now = curve.value(in: r)
        return Card {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 7) {
                        title(curve.symbol, curve.title, color)
                        Tag(watts ? "电池实测" : "频率加权", watts ? mint : teal)
                    }
                    HStack(alignment: .firstTextBaseline, spacing: 4) {
                        Text(formatted(now)).font(.system(size: 30, weight: .bold, design: .rounded)).foregroundStyle(color)
                        Text(watts ? "W" : "%").font(.system(size: 15, weight: .semibold)).foregroundStyle(soft)
                    }
                }
                Spacer()
                stat("均值", curve.label(for: mean))
                stat("峰值", curve.label(for: values.max() ?? -1), amber)
            }
            HStack {
                Choice(items: [(60, "1 分钟"), (300, "5 分钟"), (1800, "30 分钟")], selected: model.period) { model.period = $0 }
                Spacer()
                Choice(items: [(Curve.watts, "功耗"), (.work, "活动量")], selected: curve) { model.curve = $0 }
            }
            Trend(items: model.recent, time: r.time, period: model.period, curve: curve, color: color).frame(height: 60)
            HStack(spacing: 7) {
                cluster("C0", r.c0)
                cluster("C1", r.c1)
                cluster("C2", r.c2)
            }.help("每簇 4 核：占用、区间平均频率和簇内最高温度")
            VStack(spacing: 5) {
                line("CPU 占用", pct(r.cpu, 1))
                gpuLine
                if r.videoFault != 0 {
                    line("视频引擎", "异常", amber)
                } else {
                    line("视频引擎", r.decodeRate <= 0 && r.encodeRate <= 0 ? "空闲"
                         : "硬解 \(videoRate(r.decodeRate))" + (r.encodeRate > 0 ? " · 硬编 \(videoRate(r.encodeRate))" : ""),
                         r.decodeRate > 0 || r.encodeRate > 0 ? teal : soft)
                }
            }
        }
    }

    private var gpuLine: some View {
        let r = model.reading
        return line("GPU", r.asleep > 0 ? "休眠" : "\(pct(r.gpu, 1)) · \(formatted(Double(r.megahertz), 0)) MHz · \(formatted(r.gpuTemp, 0))°")
    }

    // Representative PMIC medians for GX sources 4...11 on this SFA14-11.
    // The driver acknowledges source indices, not live millivolts.
    private var gpuMV: [Int] { [620, 636, 648, 696, 740, 784, 800, 820] }
    private var gpuMHz: [Int] { [744, 800, 925, 1000, 1100, 1175, 1250] }

    private func source(_ curve: Int32, _ target: Int) -> Int {
        let vote = (Int(curve) >> (4 * (target - 5))) & 15
        return vote == 0 ? target : vote
    }

    private func voltage(_ curve: Int32, _ target: Int) -> String {
        let index = source(curve, target) - 4
        return curve >= 0 && gpuMV.indices.contains(index) ? String(gpuMV[index]) : "—"
    }

    private func offset(_ curve: Int32, _ target: Int) -> String {
        let index = source(curve, target) - 4
        guard curve >= 0, gpuMV.indices.contains(index) else { return "—" }
        let drop = gpuMV[target - 4] - gpuMV[index]
        return drop == 0 ? "0" : "−\(drop)"
    }

    private func step(_ target: Int, _ change: Int) -> some View {
        let next = source(model.draft, target) + change
        let allowed = (4...target).contains(next)
        let hint = allowed ? "调整至 \(gpuMV[next - 4]) mV" : "已到边界"
        return Button {
            let shift = 4 * (target - 5)
            let digit = next == target ? 0 : next
            model.draft = (model.draft & ~(15 << shift)) | (Int32(digit) << shift)
        } label: {
            icon(change < 0 ? "minus" : "plus", allowed ? .white : faint, 10)
                .frame(width: 24, height: 23).background(.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 6))
        }.disabled(!allowed)
        .help(hint).accessibilityLabel("\(gpuMHz[target - 5]) MHz " + hint)
    }

    private func gpuRow(_ target: Int) -> some View {
        let mhz = gpuMHz[target - 5]
        let active = Int(model.reading.megahertz) == mhz && model.reading.asleep == 0
        let state = model.gpu
        let requested = model.sending ?? state.requested
        return HStack(spacing: 0) {
            Text(String(mhz)).foregroundStyle(active ? mint : .white).frame(width: 38, alignment: .leading)
            Text(voltage(0, target)).foregroundStyle(soft).frame(width: 39)
            Text(voltage(state.applied, target)).foregroundStyle(teal).frame(width: 39)
            Text(voltage(requested, target)).foregroundStyle(soft).frame(width: 39)
            Text(voltage(state.startup, target)).foregroundStyle(soft).frame(width: 39)
            Spacer()
            step(target, -1)
            Text(voltage(model.draft, target)).font(body13).frame(width: 39)
            Text(offset(model.draft, target)).foregroundStyle(mint).frame(width: 39)
            step(target, 1)
        }.font(small)
    }

    private func gpuButton(_ label: String, _ color: Color, enabled: Bool = true, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(label).font(small).frame(maxWidth: .infinity).frame(height: 27)
                .foregroundStyle(color).background(color.opacity(0.14), in: RoundedRectangle(cornerRadius: 7))
                .contentShape(Rectangle())
        }.disabled(!enabled).opacity(enabled ? 1 : 0.42)
    }

    private var gpuControls: some View {
        let state = model.gpu
        let ready = state.requested >= 0 && state.applied >= 0 && state.startup >= 0
        let valid = acerGPUValid(model.draft) != 0
        let pending = model.sending != nil || state.requested != state.applied
        return VStack(alignment: .leading, spacing: 7) {
            HStack {
                title("slider.horizontal.3", "GPU 供电", teal)
                Spacer()
                if ready {
                    Tag(model.sending != nil ? "发送中" : pending ? "等待 GPU 唤醒" : "已确认", pending ? amber : mint)
                }
            }
            if ready {
                HStack {
                    Text("1250 MHz").foregroundStyle(soft)
                    Choice(items: [Int32(0), 0xa987654, 0x9876554, acerGPUDaily()].map {
                        ($0, $0 == 0 ? "原厂" : offset($0, 11))
                    }, selected: model.draft) { model.draft = $0 }
                        .help("按最高频降压值选择整条曲线，单位 mV")
                    Spacer()
                    Button("载入开机值") { model.draft = state.startup }.foregroundStyle(teal)
                }.font(small)
                HStack(spacing: 0) {
                    Text("MHz").frame(width: 38, alignment: .leading)
                    Text("原厂").frame(width: 39)
                    Text("生效").frame(width: 39)
                    Text("请求").frame(width: 39)
                    Text("开机").frame(width: 39)
                    Spacer()
                    Text("目标 / 偏移 (mV)").frame(width: 126)
                }.font(small).foregroundStyle(faint)
                ForEach(5...11, id: \.self) { gpuRow($0) }
                Text(valid ? "电压单位为 mV，取自本机历史读数。绿字为相对原厂的偏移。电压过低可能引发 GPU 复位。" : "频率升高时电压不能降低。请调整相邻频点。")
                    .font(small).foregroundStyle(valid ? soft : amber).fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 6) {
                    gpuButton("本次应用", teal, enabled: valid && model.sending == nil && (pending || state.requested != model.draft)) {
                        model.setGPU(model.draft, live: true, startup: false)
                    }
                    gpuButton("保存到开机", mint, enabled: valid && state.startup != model.draft && model.sending == nil) {
                        model.setGPU(model.draft, live: false, startup: true)
                    }
                    gpuButton("全部恢复原厂", amber, enabled: model.sending == nil) {
                        model.setGPU(0, live: true, startup: true)
                    }.help("立即恢复 GPU 原表，同时清除开机降压")
                }
            } else {
                Text(state.requested < 0 ? "当前驱动未开启 GPU 曲线调节。" : "请安装 GPU 调节服务。")
                    .font(small).foregroundStyle(amber)
            }
        }
    }

    private func line(_ name: String, _ value: String, _ color: Color = Color(white: 0.9)) -> some View {
        HStack {
            Text(name).foregroundStyle(faint)
            Spacer()
            Text(value).foregroundStyle(color)
        }.font(small)
    }

    private func box<Content: View>(_ name: String, @ViewBuilder _ content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(name).font(small).foregroundStyle(faint)
            content()
        }
        .frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 10).padding(.vertical, 8)
        .background(.white.opacity(0.045), in: RoundedRectangle(cornerRadius: 9))
    }

    private var thermal: some View {
        let r = model.reading
        let hottest = [("C0", r.c0.degrees), ("C1", r.c1.degrees), ("C2", r.c2.degrees), ("GPU", r.gpuTemp)].max { $0.1 < $1.1 }
        return Card {
            HStack {
                title("fan.fill", "散热", teal)
                Spacer()
                if r.throttle > 0 { Tag("正在限频", amber) }
                if let name = coolingName(r.cooling) {
                    Tag("EC " + name, r.cooling == 1 ? mint : blue)
                        .help("固件实际采用的档位 \(r.cooling)。由调度模式和是否接电决定，风扇随温度起停。")
                }
            }
            HStack(spacing: 8) {
                box("风扇转速") {
                    HStack(alignment: .firstTextBaseline, spacing: 4) {
                        Text(formatted(Double(r.fan), 0)).font(.system(size: 23, weight: .bold, design: .rounded))
                            .foregroundStyle(r.fan == 0 ? mint : r.fan > 3500 ? amber : .white)
                        Text("RPM").font(small).foregroundStyle(soft)
                    }
                    Text(r.fan < 0 ? "未读到" : r.fan == 0 ? "停转，静音" : r.fan < 2600 ? "低速" : r.fan < 3500 ? "中速" : "高速")
                        .font(small).foregroundStyle(r.fan == 0 ? mint : soft)
                }
                box("芯片最高温") {
                    HStack(alignment: .firstTextBaseline, spacing: 3) {
                        Text(formatted(r.soc)).font(.system(size: 23, weight: .bold, design: .rounded)).foregroundStyle(heat(r.soc))
                        Text("°C").font(small).foregroundStyle(soft)
                    }
                    Text(hottest.map { $0.1 < 0 ? "未读到" : "最热 \($0.0)" } ?? "").font(small).foregroundStyle(soft)
                }
            }
        }
    }

    private var battery: some View {
        let r = model.reading
        let state = r.connected < 0 ? "未读到" : r.onBattery ? "使用电池" : r.charging == 1 ? "正在充电" : "接电，未充电"
        let color = r.onBattery ? (r.battery <= 20 && r.battery >= 0 ? .red : amber) : mint
        return Card {
            HStack {
                title("battery.75percent", "电池", mint)
                Spacer()
                Button(action: model.batterySettings) {
                    HStack(spacing: 3) {
                        Text(r.charge > 0 && r.charge < 100 ? "充电上限 \(r.charge)%" : "充电上限").font(small)
                        icon("chevron.right", blue, 9)
                    }.foregroundStyle(blue).contentShape(Rectangle())
                }.help("上限由 macOS 管理，在系统设置中修改")
            }
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(pct(Double(r.battery))).font(.system(size: 25, weight: .bold, design: .rounded))
                Tag(state, color)
                Spacer()
                if r.systemWatts >= 0 {
                    Text("−\(formatted(r.systemWatts)) W").font(body13).foregroundStyle(soft)
                } else if r.chargeWatts >= 0 {
                    Text("+\(formatted(r.chargeWatts)) W").font(body13).foregroundStyle(mint)
                }
            }
            Bar(value: Double(r.battery), color: r.battery <= 20 ? .red : mint, height: 7, mark: Double(r.charge))
            HStack {
                if r.onBattery, let left = duration(r.minutes) { Text("约可用 " + left) }
                else if r.charging == 1, let left = duration(r.minutes) { Text("约 " + left + "充满") }
                Spacer()
                Text(["\(formatted(Double(r.millivolts) / 1000, 2)) V", "\(formatted(r.cellTemp)) °C",
                      "健康 \(pct(Double(r.health)))", "循环 \(r.cycles) 次"].joined(separator: " · "))
            }.font(small).foregroundStyle(faint)
        }
    }

    private var memory: some View {
        let r = model.reading
        let status = r.pressure == 1 ? "压力正常" : r.pressure == 2 ? "压力偏高" : r.pressure >= 4 ? "压力高" : "未知"
        return Card {
            HStack {
                title("memorychip", "内存")
                Tag(status, r.pressure == 1 ? mint : r.pressure < 1 ? soft : amber)
                Spacer()
                Text(r.ram > 0 ? "\(formatted(Double(r.inUse) / 1073741824)) / \(r.ram >> 30) GB" : "—").font(body13)
            }
            Bar(value: 100 * Double(r.inUse) / Double(max(1, r.ram)), color: r.pressure <= 1 ? blue : amber, height: 5)
            HStack {
                Text("已压缩 " + (r.ram > 0 ? bytes(r.compressed) : "—"))
                Spacer()
                Text("已交换 " + bytes(r.swapped))
            }.font(small).foregroundStyle(faint)
        }
    }

    private var watch: some View {
        Card {
            HStack {
                VStack(alignment: .leading, spacing: 1) {
                    title("waveform.path.ecg", "定期监测", model.monitoring ? blue : soft)
                    Text(model.monitoring ? "平时每 5 秒读一次，打开面板时每秒一次" : "已关闭，不再定期读数，菜单栏只留图标")
                        .font(.system(size: 10.5)).foregroundStyle(faint)
                }
                Spacer()
                toggle("定期监测", model.monitoring) { model.monitoring = $0 }
            }
        }
    }

    private var record: some View {
        Card {
            HStack {
                VStack(alignment: .leading, spacing: 1) {
                    title("record.circle", "录制读数", model.recording == nil ? soft : .red)
                    Text("每秒一行，停止后选位置存成表格").font(.system(size: 10.5)).foregroundStyle(faint)
                }
                Spacer()
                Button(action: model.toggleRecording) {
                    Text(model.recording == nil ? "开始录制" : "停止并保存").font(small)
                        .foregroundStyle(model.recording == nil ? blue : .red)
                        .padding(.horizontal, 10).frame(height: 24)
                        .background((model.recording == nil ? blue : .red).opacity(0.16), in: RoundedRectangle(cornerRadius: 7))
                        .contentShape(Rectangle())
                }
            }
        }
    }

    private var settings: some View {
        Card {
            HStack {
                title("menubar.rectangle", "菜单栏显示")
                Spacer()
                Picker("", selection: $model.label) {
                    ForEach(BarLabel.allCases, id: \.self) { Text($0.title).tag($0) }
                }.labelsHidden().controlSize(.small).fixedSize().disabled(!model.monitoring)
            }.help(model.monitoring ? "" : "定期监测关闭时只显示图标")
            Divider().opacity(0.5)
            HStack {
                title("power", "登录时打开控制台")
                Spacer()
                toggle("登录时打开控制台", model.openAtLogin) { _ in model.toggleLogin() }
            }
            Divider().opacity(0.5)
            Button(action: model.openUnlockSettings) {
                HStack {
                    title("touchid", "指纹解锁设置", teal)
                    Spacer()
                    icon("chevron.right", faint, 10)
                }.contentShape(Rectangle())
            }
        }
    }

    private var modules: some View {
        Card {
            HStack {
                title("shippingbox.fill", "随控制台启动的模块")
                Spacer()
                Text("开机时自动运行").font(small).foregroundStyle(faint)
            }
            ForEach(model.modules, id: \.id) { module in
                HStack(spacing: 8) {
                    icon(module.symbol, blue, 11).frame(width: 18)
                    Text(module.title).font(small)
                    Spacer()
                    Text(module.detail).font(.system(size: 10.5)).foregroundStyle(faint)
                }
            }
        }
    }

    private var footer: some View {
        HStack {
            if model.tab == .readings && model.monitoring {
                Button(action: model.copyStats) {
                    Label("复制读数", systemImage: "doc.on.doc").contentShape(Rectangle())
                }
            }
            Spacer()
            Button { NSApp.terminate(nil) } label: {
                Label("退出控制台", systemImage: "power").contentShape(Rectangle())
            }
        }.font(small).foregroundStyle(soft).padding(.horizontal, 4)
    }

    @ViewBuilder private var page: some View {
        switch model.tab {
        case .daily:
            modes
            battery
        case .readings:
            watch
            if model.monitoring {
                performance
                thermal
                memory
            }
            record
        case .gpu:
            Card {
                gpuLine
                Divider().opacity(0.5)
                gpuControls
            }
        case .settings:
            settings
            if !model.modules.isEmpty { modules }
        }
    }

    /// `scrolls` is false only when measuring or drawing the full height.
    var scrolls = true
    var body: some View {
        VStack(spacing: 8) {
            header
            tabs
            if scrolls {
                ScrollView(showsIndicators: false) { VStack(spacing: 7) { page } }.id(model.tab)
            } else {
                VStack(spacing: 7) { page }
            }
            footer
        }
        .padding(12).frame(width: 384)
        .monospacedDigit().buttonStyle(.plain).foregroundStyle(Color(white: 0.95))
        .background(panelBase)
        .overlay(alignment: .top) {
            if !model.message.isEmpty {
                Text(model.message).font(small).padding(.horizontal, 13).padding(.vertical, 8)
                    .background(Color(white: 0.24), in: Capsule()).padding(.top, 14)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).strokeBorder(.white.opacity(0.13), lineWidth: 1))
        .environment(\.colorScheme, .dark)
    }
}

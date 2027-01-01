<p align="center">
  <img src="docs/assets/elite-circuit.webp" alt="Snapdragon X Elite" width="100%">
</p>

<h1 align="center">Acer SFA14 Hackintosh</h1>

<p align="center">
  <b>在宏碁 SFA14-11 上，從 UEFI 直接啟動 macOS 27</b><br>
  驍龍 X Elite X1E-78-100 · 32 GB · 1 TB · macOS 27.3（26C62）
</p>

<p align="center">
  <a href="README.md">简体中文</a> · <b>繁體中文</b> · <a href="README.en.md">English</a>
</p>

<p align="center">
  <a href="CHANGELOG.md">更新說明（簡體）</a> ·
  <a href="docs/zh-CN/acer-sfa14-11.md">實測記錄（簡體）</a> ·
  <a href="https://github.com/sqlsec/Snapdragon-Hackintosh">上游（聯想 Yoga Slim 7x）</a>
</p>

---

> [!WARNING]
> 這是實驗性軟體，按現狀提供。安裝會更改分割區表和啟動項，可能導致裝置無法啟動或資料遺失，請先備份，只在備用機上嘗試。本專案由社群獨立開展，開源、非營利，與 Apple、高通、宏碁、聯想均無隸屬關係。儲存庫**只有原始碼**，不含 Apple 系統檔案和廠商韌體，也不提供成品下載。

## 這是什麼

[Snapdragon Hackintosh](https://github.com/sqlsec/Snapdragon-Hackintosh) 讓 macOS 27 直接跑在驍龍 X Elite 筆電上，不用虛擬機，也不借 Linux 宿主。它面向聯想 Yoga Slim 7x。本儲存庫從它分出，專門適配宏碁 SFA14-11，獨立維護，按需引入上游修正。

```
原廠 UEFI → UniXNU 開機選單 → DarwinBoot → XNU（EL1，Gunyah 在 EL2）+ 原生驅動
```

**只在一台 SFA14-11（X1E-78-100，32 GB，1 TB）上驗證過。** 其他機型請用上游。

## 硬體支援

| 功能 | 狀態 | 說明 |
| --- | :---: | --- |
| 處理器 | ✅ | 12 核，按叢集調頻，溫度控制，正常和省電兩種模式 |
| 顯示卡 Adreno X1-85 | ✅ | Metal 3，網格著色，光線追蹤，分塊著色。全量迴歸 5,168 項通過 |
| 內建螢幕 2560×1600 | ✅ | 60 / 120 Hz，四檔 HiDPI，亮度調節 |
| 鍵盤和觸控板 | ✅ | 多指手勢，鍵盤背光可開關 |
| 固態硬碟 | ✅ | 從內建硬碟啟動，APFS 讀寫 |
| 無線網路 | ✅ | 開機自動連線，喚醒後重連 |
| AirDrop | ✅ | 與 Mac 雙向傳輸 |
| 睡眠和喚醒 | ✅ | 整夜待機平均 0.96 W，每小時約掉 2% |
| 電池 | ✅ | 電量、健康度、剩餘時間，系統充電上限 |
| 喇叭和麥克風 | ✅ | 立體聲播放，內建麥克風錄音 |
| 相機 | ✅ | Photo Booth 可用 |
| 影片硬體加速 | ✅ | 硬解 H.264、HEVC、VP9、AV1，含 4K 120 幀，硬體輸出 |
| 外接顯示器 | ✅ | USB-C 和 HDMI，鏡像或延伸，可以邊接螢幕邊充電 |
| 原況文字 | ✅ | 照片裡的中英文可以選取和拷貝 |
| 指紋 | 🔧 | 只能解鎖鎖定畫面。開機登入、鑰匙圈和應用程式授權仍要密碼 |
| 聽寫 | 🔧 | Apple 自帶聽寫不可用。可選裝專案自帶的[普通話離線聽寫](tools/acer-sfa14-11/dictation/) |
| 藍牙周邊、耳機孔、闔蓋睡眠 | ⏳ | 驅動已接通，未完整驗證 |
| Apple 帳號、App Store、FaceTime、接力、並行、iPhone 鏡像輸出 | ⏳ | 未驗證 |
| Thunderbolt / USB4 | ❌ | 沒有驅動。同一連接埠的 USB 和顯示輸出正常 |

✅ 實機驗證過 · 🔧 部分可用 · ⏳ 未完整驗證 · ❌ 不支援

## 已知問題

- **不要升級系統。** 核心只配 27.3（26C62），升到 27.3.1 或別的版本就無法啟動。請關掉自動下載和自動安裝。
- 外接螢幕的 HiDPI 解析度要按顯示器型號手動加入。
- 藍牙鍵盤和滑鼠不能喚醒睡眠中的機器。
- 圖形驅動不支援 Metal 4 和稀疏紋理。
- 12 月 31 日鎖定閒置時自動重新啟動過一次，沒有留下記錄，原因不明。

## 安裝和建置

**目前還沒有宏碁從零安裝的完整步驟**，計畫在 1.0 正式版補齊。熟悉命令列的話，可以參考[簡體中文 README](README.md#安装和构建)。

## 分支

`main` 放發佈過的版本，每個版本有標籤。`dev` 是日常開發，可能不穩定。

## 致謝和授權

首先感謝上游 [sqlsec/Snapdragon-Hackintosh](https://github.com/sqlsec/Snapdragon-Hackintosh) 和它的貢獻者，完整致謝名單見[簡體中文 README](README.md#致谢)。原創程式碼以 [MIT 授權條款](LICENSE)發佈，第三方程式碼說明見 [NOTICE](NOTICE)。

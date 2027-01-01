<p align="center">
  <img src="docs/assets/elite-circuit.webp" alt="Snapdragon X Elite" width="100%">
</p>

<h1 align="center">Acer SFA14 Hackintosh</h1>

<p align="center">
  <b>macOS 27 booting straight from UEFI on the Acer SFA14-11</b><br>
  Snapdragon X Elite X1E-78-100 · 32 GB · 1 TB · macOS 27.3 (26C62)
</p>

<p align="center">
  <a href="README.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <b>English</b>
</p>

<p align="center">
  <a href="CHANGELOG.md">Changelog (Chinese)</a> ·
  <a href="docs/zh-CN/acer-sfa14-11.md">Test log (Chinese)</a> ·
  <a href="https://github.com/sqlsec/Snapdragon-Hackintosh">Upstream (Lenovo Yoga Slim 7x)</a>
</p>

---

> [!WARNING]
> This is experimental software, provided as is. Installing it changes the partition table and boot entries, and can leave your device unbootable or lose data. Back up first and only try it on a spare machine. This is an independent, open-source, non-profit community project with no affiliation to Apple, Qualcomm, Acer or Lenovo. The repository holds **source code only**: no Apple system files, no vendor firmware and no ready-made images.

## What is it

[Snapdragon Hackintosh](https://github.com/sqlsec/Snapdragon-Hackintosh) runs macOS 27 directly on Snapdragon X Elite laptops, with no virtual machine and no Linux host. It targets the Lenovo Yoga Slim 7x. This repository is a fork for the Acer SFA14-11. It is maintained on its own and takes upstream fixes as needed.

```
Stock UEFI → UniXNU boot menu → DarwinBoot → XNU (EL1, Gunyah at EL2) + native drivers
```

**Tested on one SFA14-11 only (X1E-78-100, 32 GB, 1 TB).** The display, keyboard, camera, boot and disk settings are written for that machine. For other models use upstream.

## Hardware support

| Feature | Status | Notes |
| --- | :---: | --- |
| CPU | ✅ | 12 cores, per-cluster frequency scaling, thermal control, normal and low power modes |
| Adreno X1-85 GPU | ✅ | Metal 3, mesh shading, ray tracing, tile shading. All 5,168 regression checks pass |
| Built-in display, 2560×1600 | ✅ | 60 / 120 Hz, four HiDPI sizes, brightness control |
| Keyboard and trackpad | ✅ | Multi-finger gestures, switchable backlight |
| SSD | ✅ | Boots from the internal drive, APFS read and write |
| Wi-Fi | ✅ | Connects at boot and after sleep |
| AirDrop | ✅ | Both directions with a Mac |
| Sleep and wake | ✅ | 0.96 W on average overnight, about 2% per hour |
| Battery | ✅ | Level, health, time remaining, system charge limit |
| Speakers and microphone | ✅ | Stereo output and recording |
| Camera | ✅ | Works in Photo Booth |
| Video acceleration | ✅ | H.264, HEVC, VP9 and AV1 decoding up to 4K 120 fps, hardware export |
| External displays | ✅ | USB-C and HDMI, mirrored or extended, can charge at the same time |
| Live Text | ✅ | Chinese and English text in Photos can be selected and copied |
| Fingerprint reader | 🔧 | Unlocks the lock screen only. Login after boot, the keychain and app authorization need the password |
| Dictation | 🔧 | Apple dictation does not work. The project's own [offline Mandarin dictation](tools/acer-sfa14-11/dictation/) is optional |
| Bluetooth accessories | ⏳ | Bluetooth works, headphones and input devices have not been tested systematically |
| Headphone jack | ⏳ | The driver is in place, sound quality and headset microphones are untested |
| Sleep by closing the lid | ⏳ | Not fully tested |
| Apple Account, App Store, FaceTime, Handoff, Sidecar, iPhone Mirroring | ⏳ | Untested |
| Thunderbolt / USB4 | ❌ | No driver. USB and display output on the same ports work |

✅ tested on the machine · 🔧 works in part · ⏳ not fully tested · ❌ not supported

## Performance

| Item | Result | Conditions |
| --- | ---: | --- |
| Geekbench 7 single / multi-core | 2,226 / 15,423 | December 27 |
| Geekbench 7 Metal | 21,058 | January 1, on battery |
| Idle desktop | about 3.8 W | Lowest brightness, keyboard backlight off |
| Keyboard backlight | about 1.55 W | On top of the above |

## Known issues

- **Do not update macOS.** The kernel only matches 27.3 (26C62). The machine will not boot after an update to 27.3.1 or any other version. Turn off automatic downloads and installs in System Settings.
- HiDPI sizes for an external display have to be added by hand for each monitor model.
- Bluetooth keyboards and mice cannot wake the machine.
- The graphics driver has no Metal 4 and no sparse textures.
- On December 31 the machine restarted once by itself while locked and idle. It left no log and the cause is unknown.

## Install and build

**There is no complete step-by-step install guide for the Acer yet.** It is planned for 1.0. If you know your way around a terminal:

1. Partitioning, IPSW and toolchain: follow the upstream [install guide](docs/en/install.md). The Acer documents take priority for disk layout and boot entries.
2. Boot payload: `tools/acer-sfa14-11/build.sh`, with [config/acer-sfa14-11.toml](config/acer-sfa14-11.toml) as the boot menu. It needs a kernel that is already built. The scripts that build the kernel on a Mac are not in the repository yet.
3. Graphics driver: [development notes (Chinese)](tools/stage4-native-metal/dev/README.md).
4. Control panel and background service: [install and rollback (Chinese)](tools/acer-sfa14-11/helper/README.md).

> [!IMPORTANT]
> Generate your own serial number, MLB and MAC for every machine with `tools/gen-identity.py`. Never commit `config/machine.env`.

## Branches

`main` holds released versions, each with a tag. Development happens on `dev` and may be unstable.

## Credits

Thanks first of all to [sqlsec/Snapdragon-Hackintosh](https://github.com/sqlsec/Snapdragon-Hackintosh) and its contributors, which this repository is built on.

Thanks also to (alphabetical): [UniXNU](https://github.com/UniXNU) (boot, DarwinBoot, driver framework, NativeMetal), [Snapintosh](https://github.com/Snapintosh) (X2 Elite, SnapI2CHID), [macOS-DroidVM](https://github.com/Droid-VM/macOS-DroidVM) (kernel and toolchain), [xnulinux](https://github.com/AFK-surf/xnulinux), [lenzhang/UniXNU-xiaomipad8pro](https://github.com/lenzhang/UniXNU-xiaomipad8pro), [yzddmr6](https://github.com/yzddmr6), [CyberK1911](https://github.com/CyberK1911), [mccding](https://github.com/mccding), [Mesa](https://gitlab.freedesktop.org/mesa/mesa), and Apple's open-source [XNU](https://github.com/apple-oss-distributions/xnu). The full list is in [tools/fetch-refs.sh](tools/fetch-refs.sh).

## License

Original code is released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party code. The license in each file's header applies, and adapted code keeps its original copyright notice. GPL components such as the Ath12k Wi-Fi driver are built as separate components under their own license.

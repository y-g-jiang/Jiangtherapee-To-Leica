# M10-R 白平衡组件

本目录中的 M10R-meter.exe 是独立的 Windows x64 进程，仅读取 2 字节亮度估计和 64 × 64 × 3 个 16 位采样值，输出三项 32 位整数增益。程序使用 40.26.35.51 的默认标定（主程序 0xA8930 至 0xA8960，0x408F0E68 处八个 uint16），对应没有机身个体数据的虚拟相机，不接收用户照片、路径、外部程序或源机身白点。运行时需要同目录的 unicorn.dll。主程序在启动组件前检查两份文件的 SHA-256。

## 数据来源和范围

- 内置白平衡计算程序来自 Leica M10-R 40.26.35.51 的 CA9 固件组件。此处提供的桌面程序用于照片显影。仓库不含相机升级包。
- [SSF 预测表](spectral_estimate.csv)来自 [Solomatov 与 Akkaynak 的 ICCP 2023 项目](https://github.com/COLOR-Lab-Eilat/Spectral-sensitivity-estimation/blob/main/data/predictions/predicted-LEICA-M10-R.csv)。相机模拟、单位和外部曲线格式见[显影说明](../../M9.md)。
- [Unicorn Engine 2.1.4](https://github.com/unicorn-engine/unicorn/tree/2.1.4) 的 Windows x64 DLL 来自同版本 Python 包。见[引擎许可](../../notices/Unicorn-COPYING.txt)和[组件来源](../../notices/Spectral-components.txt)。

## 复编独立程序

日常使用不需要重新编译。若已拥有对应版本的 `ca9_system.bin`，在此目录中使用 Python 3.10、Zig 0.13.0 和 Unicorn 2.1.4 的头文件与动态库。将 `$Image` 设为 158096 字节的 CA9 文件，`$UC` 设为包含 include 和 lib 的 Unicorn 目录，`$Build` 设为独立构建目录。

~~~powershell
python prepare_meter.py "$Image" "$Build"
zig cc -target x86_64-windows-gnu -O2 -s "-I$UC/include" "-I$Build" meter.c "$UC/lib/unicorn.dll" -o "$Build/M10R-meter.exe"
Copy-Item -LiteralPath "$UC/lib/unicorn.dll" -Destination "$Build/unicorn.dll"
~~~

准备脚本校验输入的长度和 SHA-256 后生成 verified_meter.h。复编结果的 PE 时间戳可能不同。以小端有符号 16 位整数 1536 开头，后接 12288 个小端无符号 16 位整数 1000，预期输出三项增益为 642、256、358。在独立环境中验证后再更新自建版本的文件摘要。

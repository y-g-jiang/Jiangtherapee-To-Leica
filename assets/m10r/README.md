# M10-R 白平衡组件

本目录中的 M10R-meter.exe 是独立的 Windows x64 进程，仅读取 2 字节亮度估计和 64 × 64 × 3 个 16 位采样值，输出三项 32 位整数增益。程序使用固定的参考机身标定，不接收用户照片、路径、外部程序或源机身白点。运行时需要同目录的 unicorn.dll。主程序在启动组件前检查两份文件的 SHA-256。

固件主程序在 0xA7D60 读取 AWB.bin。0xA8930 至 0xA8960 写入的八个 uint16 只用于加载失败的情况。更新包中缺少该机身个体文件。按固件 0x1AA470、0x1AB948、0x1ABA60 的复制和写入顺序，从 [Photography Blog 的 M10-R 样片](https://www.photographyblog.com/reviews/leica_m10_r_review) 01–29 的私有字段 9010–9013、9006–9009 读出相同的八个数值。按此顺序写入 CA9 控制块 +0x4C。

| 参考机身 | 前四项 | 后四项 |
|---|---|---|
| PB01–29 | 9328, 11141, 11051, 3675 | 5180, 10620, 10586, 5328 |

这 29 份记录只有一套标定，不能代表全部 M10-R 机身。编译时固定的是八个标定值。每张照片的增益由固件单独推算。见[回放条件与光谱约束](../../M9.md#M10-R-固件双光源标定)。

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

准备脚本校验输入的长度和 SHA-256 后生成 verified_meter.h。复编结果的 PE 时间戳可能不同。以小端有符号 16 位整数 1536 开头，后接 12288 个小端无符号 16 位整数 1000，预期输出三项增益为 923、256、376。在独立环境中验证后再更新自建版本的文件摘要。

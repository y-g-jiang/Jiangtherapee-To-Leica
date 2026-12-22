# Jiangtherapee to Leica 1.3.5 · Windows x64

Windows 建议解压到短路径（如 `E:\JTL-src`），避免路径过长导致部分解压工具报错。

`app.py` 是桌面程序入口。`assets/` 提供原生组件、字体和图标，`assets/*-src/` 提供 LibRaw 桥、darktable 调色和 RawTherapee 高光恢复的 C/C++ 源码。第三方许可在 `notices/` 及各组件目录，开发工具和测试在 `tools/`。

[Windows x64 1.3.4 目录版与单文件版](https://github.com/y-g-jiang/Jiangtherapee-To-Leica/releases/tag/v1.3.4)均已内置模型。从 GitHub 获取源码后，需要另外准备模型。请先解压 1.3.4 便携 ZIP（SHA-256 为 `1471b60b151358862a59f74e3c570e5f25485e99371271880cb6a94b52a8eaef`），从 `_internal/assets/` 复制 `bayer.onnx` 和 `vivid/` 中的 .onnx、.bin 文件到源码对应位置，保留仓库中的 model.json。请保留本分支的 DLL 和 M10-R 测光程序。Windows 依赖版本见 requirements-windows.txt。

```powershell
python -m pip install -r requirements-windows.txt
python tools/prepare_vivid.py
python app.py
```

重复运行准备脚本会检查两份分析图、两份自动曝光控制图和一份 GPU 渲染图，输出 0 表示不必再转换。已备齐并校验过资源时可以跳过下一节。

## 从公开仓库重新准备原始模型

生动与 BayerNet 模型在源码仓库中以校验清单记录。可从 [1.0.3 的 macOS 归档](https://github.com/y-g-jiang/Jiangtherapee-To-Leica/releases/download/v1.0.3-macos-arm64/Jiangtherapee-to-Leica-1.0.3-macOS-arm64.zip) 中的 `*.app/Contents/Resources/assets/` 取出下列跨平台模型。归档 SHA-256 为 `28df8be2b79925969b3a8892d1e857ffc7f99ea0a5416bb7fef8195af382df24`。

1. 将原版 assets/vivid/ 中与本仓库 assets/vivid/model.json 的 models 字段对应的文件放入 assets/vivid/，逐项核对 SHA-256。保留外置权重 paired.bin，使用仓库内的清单。
2. 复制 `assets/bayer.onnx`，核对 SHA-256 为 `0cb885f67d8d1fac3dc1ccc93b748275a7962ef22cd95259c6207a98b9e09e2f`。
3. 在项目根目录激活 64 位 CPython 3.10 虚拟环境，安装依赖并准备生动模型。请在首次运行、测试或打包前完成这一步。

```text
python -m pip install -r requirements-windows.txt
python tools/prepare_vivid.py
```

脚本就地转换横版、竖版和 atlas.onnx。模型清单的 models 记录转换前哈希，four_phase、metering 和 edge_sampling 记录转换后哈希。自动曝光控制图从四相分析图裁去未使用的成片输出分支，保留原始分析权重。

## 光谱显影组件

徕卡生动使用 jtl-libraw-win.dll。M9 和 M10-R 另用 jtl-spectral-raw-win.dll，只有后者提供 jtl_unbalanced。两者的编译方式见 [RAW 桥接说明](assets/raw-core-src/README.md)。保留 assets/m9 和 assets/m10r 下的运行资源。[M10-R 独立白平衡进程](assets/m10r/README.md)随附 Windows x64 二进制文件，不能将测光程序与 unicorn.dll 分开。原始固件更新包、测试照片和本机分析记录不在仓库中。

## 风格处理

徕卡生动使用原有权重。模型在第一次 PixelShuffle 前将四种相位排列合并为一个批次，共享编码器与跳跃连接。四路完成解码后对特征取均值，再生成调色控制网格。预览和全尺寸导出共用这些控制量，已移除原来的生动周期精修。

同侧取样依据全图统一的颜色统计和原尺寸 RGB 同时偏移两层调色网格及局部引导。置信度低时，取样位置趋近原坐标。加速路径使用逐像素二维引导坐标。引导图不兼容或显卡执行失败时，CPU 会重算整个画面。

Windows x64 包含原生取样库。可用 Zig 0.15.2 重新编译，缺少原生库时程序使用 NumPy 和 OpenCV 参考实现。运行测试可比较两条路径并检查色块边缘、分块接缝、平场、纹理保留和中途回退。

~~~text
zig cc -target x86_64-windows-gnu -O3 -s -ffp-contract=off -shared assets/edge-src/edge.c -o assets/jtl-edge-win.dll
python -m unittest discover -s tools -p "test_*.py"
~~~

## 运行、验证和构建

在准备好模型的虚拟环境中执行以下命令。程序默认输出嵌入 sRGB ICC 的 JPEG，质量为 90，色度采样为 4:4:4。可选 16 位 TIFF 或双文件。

```text
python app.py --self-test self-test.json
python app.py
```

高光修订单独提供可重复的原片回归。若持有 Issue #1 附件，在 PowerShell 中设置 `$env:JTL_WINDOW_DNG` 为其中 DNG 的绝对路径，再运行 `python -m unittest discover -s tools -p "test_*.py"`。测试会检查原片哈希、四档预览、全尺寸 TIFF/JPEG 的窗外天空；文件在临时目录生成，不会覆盖原片。未提供附件时只跳过这一项，合成亮度渐变、彩灯、曝光和 Bayer 饱和判断仍会测试。

另可通过环境变量 JTL_R7_CR3 指定用于高光测试的 Canon EOS R7 原片。该用例按 SHA-256 核对输入，使用其他照片无法复现。

### Windows x64 打包

```text
python -m pip install pyinstaller==6.21.0
python -m PyInstaller --noconfirm tools/windows_release.spec
python tools/make_update_signal.py dist
```

成品和更新信号位于 `dist/`。运行 `dist\Jiangtherapee-to-Leica-1.3.5-Windows-x64.exe --self-test exe-test.json`，等待报告写完并确认 `ok` 为 `true`。更新信号记录本次构建的文件大小与 SHA-256，替换 EXE 后需要重新生成。

使用同一配置加上 `-- --portable` 可生成目录版。例如 `python -m PyInstaller --noconfirm tools/windows_release.spec -- --portable`。把 `dist/JTL-1.3.5/` 整个目录压成 ZIP，保留相邻的 `_internal` 文件夹。请分别运行两个 EXE 的自检。发布包使用预先整理的 Qt 和 ONNX Runtime 运行库，常规构建从已安装的依赖收集库，包体和校验值可能不同。

### macOS arm64

本次仅提供 Windows x64 构建。仓库中的旧版 macOS 工作流和说明未适配本版的 M10-R 独立进程。

`SHA256SUMS.txt` 记录版本库中各文件的 SHA-256，清单自身除外。请用 Git 原始文件内容校验，自动换行转换会影响结果。

本项目自有代码按 PolyForm Noncommercial License 1.0.0 授权并附加署名条件；第三方组件按其各自许可。使用、修改或再分发前请先读 `LICENSE.md`。

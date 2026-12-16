from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_all, collect_dynamic_libs, copy_metadata

root = Path(SPECPATH).resolve().parent
sys.path.insert(0, str(root))
from release_info import VERSION, windows_asset
from PyInstaller.utils.win32.versioninfo import (
    VSVersionInfo, FixedFileInfo, StringFileInfo, StringTable, StringStruct, VarFileInfo, VarStruct
)
ver=tuple(map(int,VERSION.split('.')))+(0,)
win_version=VSVersionInfo(
    ffi=FixedFileInfo(filevers=ver,prodvers=ver,mask=0x3f,flags=0,OS=0x40004,fileType=1,subtype=0,date=(0,0)),
    kids=[StringFileInfo([StringTable('040904B0',[
        StringStruct('FileDescription','Jiangtherapee to Leica'),
        StringStruct('FileVersion',VERSION),
        StringStruct('ProductName','Jiangtherapee to Leica'),
        StringStruct('ProductVersion',VERSION),
        StringStruct('OriginalFilename',windows_asset(VERSION)),
    ])]), VarFileInfo([VarStruct('Translation',[1033,1200])])])
assets = root / 'assets'
inputs = ['app.ico', 'bayer.onnx', 'Interface.ttf', 'jtl-darkroom-win.dll',
          'jtl-edge-win.dll', 'jtl-libraw-win.dll', 'jtl-spectral-raw-win.dll', 'rt_highlights.dll']
data = [(str(assets / name), 'assets') for name in inputs]
# Ship only runtime inputs. Earlier fitted responses are for research only.
m9_files = ('cal.bin', 'plane.bin', 'look-body.bin', 'daylight.npy',
            'observer.npz', 'kaf18500_energy.csv')
data += [(str(assets / 'm9' / name), 'assets/m9') for name in m9_files]
data += [(str(assets / 'vivid'), 'assets/vivid'), (str(root / 'notices'), 'notices')]
data += [(str(assets/'m10r'/name),'assets/m10r') for name in
         ('M10R-meter.exe','unicorn.dll','M10R_color.npz','M10R_cc.npz','spectral_estimate.csv')]
codec_data, codec_binaries, codec_imports = collect_all('imagecodecs')
analysis = Analysis([str(root / 'app.py')], pathex=[], binaries=collect_dynamic_libs('onnxruntime')+codec_binaries,
                    datas=data+codec_data+copy_metadata('imagecodecs'), hiddenimports=codec_imports,
                    hookspath=[], hooksconfig={}, runtime_hooks=[],
                    excludes=['rawpy', 'onnx', 'onnxruntime.tools', 'onnxruntime.quantization',
                              'onnxruntime.transformers', 'sympy', 'pytest', 'tkinter', 'IPython'],
                    noarchive=False, optimize=0)
portable = "--portable" in sys.argv[1:]
archive = PYZ(analysis.pure)
inputs = [] if portable else [analysis.binaries, analysis.datas]
exe = EXE(archive, analysis.scripts, *inputs, [],
          exclude_binaries=portable,
          name=Path(windows_asset(VERSION)).stem, version=win_version, debug=False, bootloader_ignore_signals=False,
          strip=False, upx=False, upx_exclude=[], runtime_tmpdir=None, console=False,
          disable_windowed_traceback=False, argv_emulation=False, target_arch=None, codesign_identity=None,
          entitlements_file=None, icon=[str(assets / 'app.ico')])

if portable:
    bundle = COLLECT(exe, analysis.binaries, analysis.datas, strip=False, upx=False,
                     name=f'JTL-{VERSION}')

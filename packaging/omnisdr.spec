# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir build spec for OmniSDR Windows portable release."""

from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
ICON_PATH = ROOT / "assets" / "omnisdr.ico"

datas = []
if ICON_PATH.is_file():
    datas.append((str(ICON_PATH), "assets"))

# Exclude heavy unrelated scientific/GUI packages that may exist in radioconda/conda environments
excludes = [
    "tkinter",
    "pytest",
    "matplotlib",
    "IPython",
    "ipykernel",
    "jupyter",
    "notebook",
    "pandas",
    "PIL",
    "Pillow",
    "PyQt6",
    "PySide2",
    "PySide6",
    "wx",
    "cv2",
    "torch",
    "tensorflow",
    "sklearn",
    "h5py",
    "bokeh",
    "numba",
    "gnuradio",
    "SoapySDR",
    "uhd",
    "OpenGL",
    "pyqtgraph.examples",
    "pyqtgraph.opengl",
    "pyqtgraph.canvas",
    "pyqtgraph.jupyter",
]

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=[
        "scipy.signal",
        "scipy.io.wavfile",
        "pyqtgraph",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)

# Strip unused Qt5 modules & unused conda MKL/MPI backends if built inside conda
_SKIP_BINS = (
    "qt5webengine",
    "qt5qml",
    "qt5quick",
    "qt5multimedia",
    "qt53d",
    "qt5sql",
    "qt5bluetooth",
    "qt5designer",
    "qt5location",
    "qt5positioning",
    "qt5sensors",
    "qt5serialport",
    "qt5test",
    "qt5xml",
    "qt5dbus",
    "qt5network",
    "qt5opengl",
    "opengl32sw",
    "d3dcompiler",
    "libegl",
    "libglesv2",
    "mkl_pgi_thread",
    "mkl_tbb_thread",
    "mkl_scalapack",
    "mkl_blacs",
    "mkl_cdft",
    "mkl_sycl",
    "omptarget",
)
a.binaries = [
    b for b in a.binaries
    if not any(tok in b[0].lower() for tok in _SKIP_BINS)
]
a.datas = [
    d for d in a.datas
    if not (
        "qt5/translations/" in d[0].replace("\\", "/").lower()
        and not d[0].lower().endswith(("qtbase_zh_cn.qm", "qt_zh_cn.qm"))
    )
]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="OmniSDR",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="OmniSDR",
)

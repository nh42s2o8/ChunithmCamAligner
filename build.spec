# -*- mode: python ; coding: utf-8 -*-
"""Shared-runtime multi-executable PyInstaller spec for ChunithmCamAligner."""

block_cipher = None

hiddenimports = [
    "websockets",
    "websockets.asyncio",
    "websockets.asyncio.client",
    "websockets.legacy",
    "cv2",
    "numpy",
]

a_gui = Analysis(
    ["entry_gui.py"],
    pathex=["."],
    binaries=[],
    datas=[("app/static", "app/static")],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "scipy", "pandas", "pytest"],
    cipher=block_cipher,
    noarchive=False,
)

a_cli = Analysis(
    ["entry_cli.py"],
    pathex=["."],
    binaries=[],
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "scipy", "pandas", "pytest"],
    cipher=block_cipher,
    noarchive=False,
)

MERGE(
    (a_gui, "中二节奏手台自动对齐", "中二节奏手台自动对齐"),
    (a_cli, "一键静默对齐", "一键静默对齐"),
)

pyz_gui = PYZ(a_gui.pure, a_gui.zipped_data, cipher=block_cipher)
exe_gui = EXE(
    pyz_gui,
    a_gui.scripts,
    [],
    exclude_binaries=True,
    name="中二节奏手台自动对齐",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)

pyz_cli = PYZ(a_cli.pure, a_cli.zipped_data, cipher=block_cipher)
exe_cli = EXE(
    pyz_cli,
    a_cli.scripts,
    [],
    exclude_binaries=True,
    name="一键静默对齐",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)

coll = COLLECT(
    exe_gui,
    a_gui.binaries,
    a_gui.datas,
    exe_cli,
    a_cli.binaries,
    a_cli.datas,
    strip=False,
    upx=False,
    name="ChunithmCamAligner",
)

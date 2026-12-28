# -*- mode: python ; coding: utf-8 -*-
import shutil
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, copy_metadata

block_cipher = None

datas = [
    ("app.py", "."),
    ("src", "src"),
]
binaries = []
hiddenimports = [
    "src",
    "src.ai_analyzer",
    "src.api_errors",
    "src.database",
    "src.models",
    "src.scan_job",
    "src.video_utils",
    "openpyxl",
    "pandas",
    "pydantic",
    "dotenv",
    "google.genai",
    "openai",
]

for pkg in ("streamlit", "altair", "pydeck", "tzdata"):
    pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_bins
    hiddenimports += pkg_hidden

for meta_pkg in ("google-genai", "openai", "pydantic", "pandas", "openpyxl", "python-dotenv"):
    try:
        datas += copy_metadata(meta_pkg)
    except Exception:
        pass

for bin_name in ("ffmpeg", "ffprobe"):
    found = shutil.which(bin_name)
    if found:
        binaries.append((found, "bin"))

a = Analysis(
    ["launcher.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VideoAdsSpyAnalyzer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="VideoAdsSpyAnalyzer",
)

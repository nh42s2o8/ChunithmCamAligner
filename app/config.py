"""Configuration management and Chunithm alignment presets."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config.json"

# Empirically measured from the user's actual Chunithm 16:9 stream clips:
# - Game capture on 1920x1080 canvas: x=74..1375 (w=1302), y=59..791 (h=733)
# - Track bottom inner edges (y=game_bottom): xL=0.1743, xR=0.8272 (w=0.6529)
# - Golden judgment line (y=0.925):           xL=0.1950, xR=0.8050 (w=0.6100)
# - Physical slider top edge sits ~20px below game_bottom (2.8% of game height)
# - Camera crop margins around slider in clips:
#   left ~14% of slider width, right ~13%, top ~18% of slider height, bottom ~55%
ALIGNMENT_PRESETS: dict[str, dict[str, float | str]] = {
    "track_bottom": {
        "label": "轨道底边对齐（推荐 · 紧贴游戏下边缘）",
        "norm_left": 0.1743,
        "norm_right": 0.8272,
        "norm_y_gap": 0.0,
    },
    "judgment_line": {
        "label": "判定线严格对齐（金色判定线宽度）",
        "norm_left": 0.1950,
        "norm_right": 0.8050,
        "norm_y_gap": 0.0,
    },
    "custom": {
        "label": "自定义比例",
        "norm_left": 0.1743,
        "norm_right": 0.8272,
        "norm_y_gap": 0.0,
    },
}

DEFAULT_CONFIG: dict[str, Any] = {
    "obs": {
        "host": "127.0.0.1",
        "port": 4455,
        "password": "",
        "scene_name": "",
        "game_source": "",
        "camera_source": "",
    },
    "alignment": {
        "preset": "track_bottom",
        "norm_left": 0.1743,
        "norm_right": 0.8272,
        "norm_y_gap": 0.0,
        "offset_x_px": 0.0,
        "offset_y_px": 0.0,
        "width_scale_pct": 100.0,
        "anchor_mode": "top",  # "top" or "center" of luminous slider
        "auto_crop": True,
        "crop_pad_left_pct": 14.0,
        "crop_pad_right_pct": 13.0,
        "crop_pad_top_pct": 5.0,
        "crop_pad_bottom_pct": 45.0,
        "lock_aspect_ratio": True,
        "height_scale_pct": 100.0,
        "flip_180": True,
        "keep_camera_below_game": True,
    },
    "detection": {
        "capture_frames": 3,
        "capture_interval_ms": 90,
        "brightness_threshold": 0,  # 0 = auto
        "exclude_chevron_bezel": True,
        "auto_detect_game_line": False,
    },
    "server": {
        "host": "127.0.0.1",
        "port": 18765,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = val
    return result


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        save_config(DEFAULT_CONFIG)
        return json.loads(json.dumps(DEFAULT_CONFIG))
    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return _deep_merge(DEFAULT_CONFIG, data)
    except Exception:
        return json.loads(json.dumps(DEFAULT_CONFIG))


def save_config(cfg: dict[str, Any]) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CONFIG_PATH.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

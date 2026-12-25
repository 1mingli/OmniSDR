# -*- coding: utf-8 -*-
"""Persistent JSON settings store for OmniSDR (saves & restores receiver, display, and ADS-B preferences)."""

import json
from pathlib import Path
from typing import Any

from .paths import APP_DIR

SETTINGS_PATH = APP_DIR / "settings.json"

DEFAULT_SETTINGS: dict[str, Any] = {
    "app_mode": "RADIO",
    "window_w": 1420,
    "window_h": 880,
    "sidebar_visible": True,
    # Radio Source & Audio
    "freq_hz": 438_475_000,
    "sample_rate": 1_152_000,
    "gain_db": 32.8,
    "agc": False,
    "ppm": 14,
    "volume": 75,
    "muted": False,
    "audio_device_id": -1,
    # Radio Demodulator & Bandwidth
    "mode_req": "AUTO",
    "bw_per_mode_hz": {
        "WFM": 170_000.0,
        "NFM": 13_000.0,
        "AM": 10_000.0,
        "USB": 2_800.0,
        "LSB": 2_800.0,
        "CW": 800.0,
    },
    "squelch_db": 8.5,
    "cw_bfo_hz": 700,
    "deemp_mode": "50us",
    "dnr_level": 0,
    "audio_hp": True,
    "audio_lp": False,
    "if_nb": False,
    # Scanner
    "scan_mode": "OFF",
    "scan_lo_mhz": 438.0,
    "scan_hi_mhz": 440.0,
    "ignore_spurs": True,
    "blacklist_mhz": [],
    # Recorder
    "record_format": "AUDIO",
    "auto_trigger_rec": False,
    "bg_multi_rec": False,
    # Spectrum & Waterfall Display
    "spec_min_db": -88,
    "spec_max_db": -14,
    "show_bandplan": True,
    "show_bookmarks": True,
    "max_hold": False,
    "fft_smooth_pct": 25,
    "snap_hz": -1,  # -1=Auto by mode, 0=Off, or exact Hz (1000/5000/6250/12500/25000/100000)
    "wf_cmap": "CLASSIC",
    "wf_offset_db": -2,
    "wf_range_db": 28,
    # ADS-B Mode
    "adsb_gain_db": 48.0,
    "adsb_agc": False,
    "adsb_map_style": "AMAP_DARK",
    "adsb_show_rings": True,
    "adsb_show_trails": True,
    "adsb_show_labels": True,
    "adsb_show_airports": True,
    "adsb_follow_selected": False,
    "adsb_home_lat": 39.9042,
    "adsb_home_lon": 116.4074,
    "adsb_map_zoom": 9,
    "adsb_max_age_sec": 300.0,
    "adsb_pos_only": False,
}


def load_settings(path: Path | None = None) -> dict[str, Any]:
    """Load persisted settings merged cleanly on top of DEFAULT_SETTINGS."""
    p = Path(path) if path is not None else SETTINGS_PATH
    merged = json.loads(json.dumps(DEFAULT_SETTINGS))
    if not p.exists():
        return merged
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for k, v in raw.items():
                if k == "bw_per_mode_hz" and isinstance(v, dict):
                    merged["bw_per_mode_hz"].update(v)
                elif k in merged:
                    merged[k] = v
    except Exception:
        pass
    return merged


def save_settings(data: dict[str, Any], path: Path | None = None) -> bool:
    """Atomically persist settings dictionary to JSON."""
    p = Path(path) if path is not None else SETTINGS_PATH
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(p)
        return True
    except Exception:
        return False

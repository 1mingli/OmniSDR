# -*- coding: utf-8 -*-
"""Dual-mode frequency scanner: In-band Auto-Cruise, Wideband Frequency-Hop, and User Favorites Scan."""

import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

from .paths import APP_DIR

FAVORITES_PATH = APP_DIR / "favorites.json"


@dataclass
class FavoriteChannel:
    freq_mhz: float
    mode: str = "AUTO"
    label: str = ""


class ScannerController:
    """State machine managing in-band auto-cruise, wideband hop scanning, and user favorites polling."""

    def __init__(self, favorites_path: Path | None = None):
        self.mode = "OFF"  # OFF | INBAND | RANGE | FAVORITES
        self.range_start_mhz = 438.0
        self.range_stop_mhz = 440.0
        self.dwell_sec = 0.45
        self.hang_sec = 2.2
        self.max_hold_sec = 45.0
        self.blacklist_mhz: list[float] = []
        self._favorites_path = Path(favorites_path) if favorites_path is not None else FAVORITES_PATH
        self._lock = threading.Lock()
        self.favorites: list[FavoriteChannel] = []

        self._state = "IDLE"  # IDLE | SWEEPING | LOCKED
        self._last_hop_t = 0.0
        self._lock_start_t = 0.0
        self._last_active_t = 0.0
        self._hop_center_mhz = 438.5
        self._fav_idx = 0
        self._locked_freq_mhz = 0.0
        self.status_text = "扫频已关闭"

        self.load_favorites()

    # =========================================================================
    # Persistent User Favorites Management (Thread-safe)
    # =========================================================================

    def load_favorites(self):
        """Load user-saved favorites from JSON (starts clean/empty if not created yet)."""
        loaded: list[FavoriteChannel] = []
        if self._favorites_path.exists():
            try:
                raw = json.loads(self._favorites_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    for item in raw:
                        if not isinstance(item, dict) or "freq_mhz" not in item:
                            continue
                        f = round(float(item["freq_mhz"]), 4)
                        if not (24.0 <= f <= 1764.0):
                            continue
                        m = str(item.get("mode", "AUTO")).upper()
                        if m not in ("AUTO", "WFM", "NFM", "AM", "USB", "LSB", "CW", "DMR"):
                            m = "AUTO"
                        lbl = str(item.get("label", "")).strip()
                        loaded.append(FavoriteChannel(freq_mhz=f, mode=m, label=lbl))
            except Exception:
                loaded = []
        with self._lock:
            self.favorites = loaded
            self._fav_idx = 0

    def _save_favorites_locked(self):
        try:
            self._favorites_path.parent.mkdir(parents=True, exist_ok=True)
            data = [asdict(f) for f in self.favorites]
            self._favorites_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def get_favorites(self) -> list[FavoriteChannel]:
        with self._lock:
            return [FavoriteChannel(f.freq_mhz, f.mode, f.label) for f in self.favorites]

    def has_favorite(self, freq_mhz: float, tol_mhz: float = 0.002) -> bool:
        with self._lock:
            return any(abs(f.freq_mhz - freq_mhz) <= tol_mhz for f in self.favorites)

    def add_favorite(self, freq_mhz: float, mode: str = "AUTO", label: str = "") -> tuple[bool, FavoriteChannel]:
        """Add a new favorite or update an existing one within ±2 kHz. Returns (is_new, channel)."""
        f = round(float(max(24.0, min(1764.0, freq_mhz))), 4)
        m = str(mode or "AUTO").upper()
        if m not in ("AUTO", "WFM", "NFM", "AM", "USB", "LSB", "CW", "DMR"):
            m = "AUTO"
        lbl = str(label or "").strip()

        with self._lock:
            for existing in self.favorites:
                if abs(existing.freq_mhz - f) <= 0.002:
                    existing.freq_mhz = f
                    existing.mode = m
                    if lbl:
                        existing.label = lbl
                    self._save_favorites_locked()
                    return False, FavoriteChannel(existing.freq_mhz, existing.mode, existing.label)
            ch = FavoriteChannel(freq_mhz=f, mode=m, label=lbl)
            self.favorites.insert(0, ch)
            self._save_favorites_locked()
            return True, FavoriteChannel(ch.freq_mhz, ch.mode, ch.label)

    def update_favorite_label(self, freq_mhz: float, label: str) -> bool:
        lbl = str(label or "").strip()
        with self._lock:
            for ch in self.favorites:
                if abs(ch.freq_mhz - freq_mhz) <= 0.0005:
                    ch.label = lbl
                    self._save_favorites_locked()
                    return True
        return False

    def remove_favorites_by_freqs(self, freqs_mhz: list[float], tol_mhz: float = 0.002) -> int:
        """Batch-delete favorites matching any frequency in `freqs_mhz`."""
        if not freqs_mhz:
            return 0
        targets = [float(x) for x in freqs_mhz]
        with self._lock:
            before = len(self.favorites)
            self.favorites = [
                ch for ch in self.favorites
                if not any(abs(ch.freq_mhz - tf) <= tol_mhz for tf in targets)
            ]
            removed = before - len(self.favorites)
            if removed > 0:
                self._fav_idx = 0
                self._save_favorites_locked()
            return removed

    def clear_favorites(self) -> int:
        with self._lock:
            n = len(self.favorites)
            self.favorites.clear()
            self._fav_idx = 0
            if n > 0:
                self._save_favorites_locked()
            return n

    # =========================================================================
    # Blacklist & Scanner State Machine
    # =========================================================================

    def is_blacklisted(self, freq_mhz: float) -> bool:
        return any(abs(freq_mhz - b) <= 0.012 for b in self.blacklist_mhz)

    def add_blacklist(self, freq_mhz: float):
        if not self.is_blacklisted(freq_mhz):
            self.blacklist_mhz.append(round(freq_mhz, 4))

    def clear_blacklist(self):
        self.blacklist_mhz.clear()

    def set_mode(self, mode: str, start_mhz: float | None = None, stop_mhz: float | None = None):
        self.mode = mode.upper()
        if start_mhz is not None:
            self.range_start_mhz = float(start_mhz)
        if stop_mhz is not None:
            self.range_stop_mhz = float(stop_mhz)
        self._state = "SWEEPING" if self.mode != "OFF" else "IDLE"
        self._hop_center_mhz = self.range_start_mhz
        self._last_hop_t = 0.0
        self._fav_idx = 0
        self.status_text = f"扫频模式: {self.mode}" if self.mode != "OFF" else "扫频已关闭"

    def force_resume(self):
        """Immediately skip current locked channel and resume scanning."""
        if self.mode != "OFF":
            self._state = "SWEEPING"
            self._last_hop_t = 0.0

    def step(
        self,
        now: float,
        peaks: list[dict],
        vfo_freq_mhz: float,
        vfo_snr_db: float,
        squelch_snr_db: float,
        sample_rate: int,
    ) -> dict | None:
        """Evaluate current peaks and return an optional action dict:
           {'set_center_mhz': float?, 'set_vfo_mhz': float?, 'set_mode': str?}
        """
        if self.mode == "OFF":
            self.status_text = "扫频关闭"
            return None

        # Check if we are currently locked onto an active transmission
        if self._state == "LOCKED":
            if vfo_snr_db >= (squelch_snr_db - 2.0):
                self._last_active_t = now
            idle_t = now - self._last_active_t
            held_t = now - self._lock_start_t
            if idle_t < self.hang_sec and held_t < self.max_hold_sec and not self.is_blacklisted(vfo_freq_mhz):
                self.status_text = f"锁定监听 {vfo_freq_mhz:.4f} MHz (+{vfo_snr_db:.1f} dB)"
                return None
            # Transmission finished -> resume sweeping
            self._state = "SWEEPING"
            self._last_hop_t = now - self.dwell_sec * 0.5

        # Filter valid peaks above squelch & not blacklisted
        valid_peaks = [p for p in peaks if p["snr_db"] >= squelch_snr_db and not self.is_blacklisted(p["freq_mhz"])]

        if self.mode == "INBAND":
            if valid_peaks:
                best = valid_peaks[0]
                self._state = "LOCKED"
                self._lock_start_t = now
                self._last_active_t = now
                self._locked_freq_mhz = best["freq_mhz"]
                self.status_text = f"带内捕获 {best['freq_mhz']:.4f} MHz (+{best['snr_db']:.1f} dB)"
                return {"set_vfo_mhz": best["freq_mhz"]}
            self.status_text = "带内巡航中 (等待信号...)"
            return None

        if self.mode == "RANGE":
            in_range = [p for p in valid_peaks if self.range_start_mhz <= p["freq_mhz"] <= self.range_stop_mhz]
            if in_range and (now - self._last_hop_t) >= 0.18:
                best = in_range[0]
                self._state = "LOCKED"
                self._lock_start_t = now
                self._last_active_t = now
                self._locked_freq_mhz = best["freq_mhz"]
                self.status_text = f"扫频捕获 {best['freq_mhz']:.4f} MHz (+{best['snr_db']:.1f} dB)"
                return {"set_vfo_mhz": best["freq_mhz"]}

            if (now - self._last_hop_t) >= self.dwell_sec:
                step_mhz = max(0.20, (sample_rate * 0.72) / 1e6)
                if self._last_hop_t == 0.0:
                    nxt = self.range_start_mhz + step_mhz * 0.5
                else:
                    nxt = self._hop_center_mhz + step_mhz
                if nxt - step_mhz * 0.45 > self.range_stop_mhz:
                    nxt = self.range_start_mhz + step_mhz * 0.5
                nxt = min(nxt, max(self.range_start_mhz, self.range_stop_mhz))
                self._hop_center_mhz = nxt
                self._last_hop_t = now
                self.status_text = f"跳频扫描 {self.range_start_mhz:.2f}-{self.range_stop_mhz:.2f} MHz (当前 {nxt:.3f})"
                return {"set_center_mhz": nxt, "set_vfo_mhz": nxt - 0.05}
            return None

        if self.mode == "FAVORITES":
            with self._lock:
                favs = list(self.favorites)
            if not favs:
                self.status_text = "收藏列表为空"
                return None

            if (now - self._last_hop_t) >= 0.22 and vfo_snr_db >= squelch_snr_db and not self.is_blacklisted(vfo_freq_mhz):
                self._state = "LOCKED"
                self._lock_start_t = now
                self._last_active_t = now
                self.status_text = f"收藏命中 {vfo_freq_mhz:.4f} MHz (+{vfo_snr_db:.1f} dB)"
                return None

            if (now - self._last_hop_t) >= self.dwell_sec:
                fav = favs[self._fav_idx % len(favs)]
                self._fav_idx = (self._fav_idx + 1) % len(favs)
                self._last_hop_t = now
                lbl_s = f" ({fav.label})" if fav.label else ""
                self.status_text = f"轮询收藏: {fav.freq_mhz:.4f} MHz{lbl_s}"
                # Avoid resetting filters repeatedly when only 1 favorite exists and we are already on it
                if len(favs) == 1 and abs(vfo_freq_mhz - fav.freq_mhz) <= 0.002:
                    return None
                c_off = 0.12 if (fav.mode == "WFM" or sample_rate >= 1_000_000) else 0.055
                return {
                    "set_center_mhz": round(fav.freq_mhz + c_off, 4),
                    "set_vfo_mhz": fav.freq_mhz,
                    "set_mode": fav.mode,
                }
            return None

        return None

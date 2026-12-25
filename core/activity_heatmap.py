# -*- coding: utf-8 -*-
"""Real-time Active-Frequency Heatmap & Occupancy Statistics Engine.

Tracks every detected RF peak across both single-band monitoring and wideband
frequency-hop scanning with O(peaks) per-frame cost (< 0.1 ms), maintaining:
  1. Per-channel occupancy statistics (channel grid quantized to 12.5 kHz):
     - Active airtime (sec), hit count, duty cycle (%) normalized by actual
       observation time of that frequency slice, peak SNR (dB), typical BW (kHz),
       mode hint, band plan label, and last-seen timestamp.
  2. Rolling 1 Hz sparse Time x Frequency snapshots (up to 15 minutes) that
     rasterize on demand into a crisp 2D thermal activity heatmap + 1D frequency
     activity histogram without allocating large arrays on the DSP thread.
  3. Excel-friendly UTF-8-SIG CSV export of discovered active channels.
"""

from collections import deque
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import threading
from typing import Callable

import numpy as np

from .bandplan import describe_freq_band


@dataclass
class ChannelActivity:
    ch_id: int                  # Quantized channel bin (12.5 kHz -> int(round(f_mhz * 80)))
    freq_mhz: float             # Running weighted / best frequency estimate (MHz)
    hits: int = 0               # Active burst/frame hit count
    active_sec: float = 0.0     # Cumulative active airtime (seconds)
    max_snr_db: float = 0.0     # Peak SNR ever seen (dB)
    last_snr_db: float = 0.0    # Most recent SNR (dB)
    bw_sum_khz: float = 0.0     # Running sum for average BW
    bw_count: int = 0
    first_seen_t: float = 0.0
    last_seen_t: float = 0.0
    mode_hint: str = "-"        # Best observed mode (AUTO/WFM/NFM/DMR/AM/CW)
    band_name: str = ""


class ActivityHeatmapTracker:
    """Thread-safe active frequency tracker & 2D Time-Frequency heatmap builder."""

    GRID_HZ = 12_500.0          # 12.5 kHz channel raster (standard VHF/UHF step)
    GRID_INV_MHZ = 80.0         # 1.0 / 0.0125 MHz
    COV_STEP_MHZ = 0.10         # 100 kHz coverage tracking buckets
    COV_INV_MHZ = 10.0
    MAX_HISTORY_SLOTS = 900     # 15 minutes at 1-second resolution

    def __init__(self):
        self._lock = threading.Lock()
        self._channels: dict[int, ChannelActivity] = {}
        self._cov_sec: dict[int, float] = {}
        self._start_t: float = 0.0
        self._last_update_t: float = 0.0
        self._total_monitored_sec: float = 0.0

        # 1 Hz sparse Time x Frequency history: deque of (slot_sec: int, dict[ch_id, snr_db])
        self._history: deque[tuple[int, dict[int, float]]] = deque(maxlen=self.MAX_HISTORY_SLOTS)
        self._cur_slot_sec: int = -1
        self._cur_slot_map: dict[int, float] = {}

        # Observed frequency extents for auto-framing
        self._min_obs_mhz: float = 0.0
        self._max_obs_mhz: float = 0.0
        self._last_center_mhz: float = 438.475

    def reset(self):
        with self._lock:
            self._channels.clear()
            self._cov_sec.clear()
            self._history.clear()
            self._cur_slot_sec = -1
            self._cur_slot_map = {}
            self._start_t = 0.0
            self._last_update_t = 0.0
            self._total_monitored_sec = 0.0
            self._min_obs_mhz = 0.0
            self._max_obs_mhz = 0.0

    def update(
        self,
        now: float,
        f_lo_mhz: float,
        f_hi_mhz: float,
        peaks: list[dict],
        min_snr_db: float,
        vfo_mhz: float = 0.0,
        active_mode: str = "",
        is_blacklisted: Callable[[float], bool] | None = None,
    ):
        """Record one DSP PSD frame of detected peaks (O(peaks), lock-light, < 0.1 ms)."""
        if f_hi_mhz <= f_lo_mhz:
            return

        with self._lock:
            if self._start_t == 0.0:
                self._start_t = now
                self._last_update_t = now
                dt = 0.04
            else:
                dt = now - self._last_update_t
                if dt < 0.005:
                    dt = 0.005
                elif dt > 1.0:
                    dt = 0.05  # Gap after pause/restart
                self._last_update_t = now

            self._total_monitored_sec += dt
            self._last_center_mhz = 0.5 * (f_lo_mhz + f_hi_mhz)
            if self._min_obs_mhz == 0.0 or f_lo_mhz < self._min_obs_mhz:
                self._min_obs_mhz = float(f_lo_mhz)
            if f_hi_mhz > self._max_obs_mhz:
                self._max_obs_mhz = float(f_hi_mhz)

            # 1. Update 100 kHz spectrum coverage map so duty cycle works even during RANGE hopping
            c0 = int(np.floor(f_lo_mhz * self.COV_INV_MHZ))
            c1 = int(np.ceil(f_hi_mhz * self.COV_INV_MHZ))
            for cid in range(c0, c1 + 1):
                self._cov_sec[cid] = self._cov_sec.get(cid, 0.0) + dt

            # 2. Roll over 1-second time-slot bucket if needed
            slot_sec = int(now)
            if self._cur_slot_sec < 0:
                self._cur_slot_sec = slot_sec
            elif slot_sec != self._cur_slot_sec:
                self._history.append((self._cur_slot_sec, self._cur_slot_map))
                self._cur_slot_sec = slot_sec
                self._cur_slot_map = {}

            # 3. Record active peaks above threshold
            for pk in peaks:
                snr = float(pk.get("snr_db", 0.0))
                if snr < min_snr_db:
                    continue
                f = float(pk.get("freq_mhz", 0.0))
                if f < 24.0 or f > 1764.0:
                    continue
                if is_blacklisted is not None and is_blacklisted(f):
                    continue
                bw_khz = float(pk.get("bw_khz", 0.0))

                # Quantize to 12.5 kHz channel raster (WFM broadcast uses 100 kHz raster)
                if 87.0 <= f <= 108.0 and bw_khz >= 60.0:
                    ch_id = int(round(f * 10.0)) * 8  # Align to 100 kHz on 12.5 kHz index
                    q_freq = round(f, 1)
                else:
                    ch_id = int(round(f * self.GRID_INV_MHZ))
                    q_freq = ch_id / self.GRID_INV_MHZ

                rec = self._channels.get(ch_id)
                if rec is None:
                    rec = ChannelActivity(
                        ch_id=ch_id,
                        freq_mhz=q_freq,
                        first_seen_t=now,
                        last_seen_t=now,
                        band_name=describe_freq_band(q_freq),
                    )
                    self._channels[ch_id] = rec

                rec.hits += 1
                rec.active_sec += dt
                rec.last_snr_db = snr
                if snr > rec.max_snr_db:
                    rec.max_snr_db = snr
                    # Keep slightly refined freq when strongest peak hits (within channel bin)
                    if abs(f - q_freq) <= 0.0065:
                        rec.freq_mhz = round(q_freq, 4)
                if bw_khz > 0.0:
                    rec.bw_sum_khz += bw_khz
                    rec.bw_count += 1
                rec.last_seen_t = now

                # Update mode hint: prefer live VFO active_mode if tuned right on this peak
                if active_mode and abs(f - vfo_mhz) <= 0.015:
                    rec.mode_hint = active_mode
                elif rec.mode_hint == "-":
                    if 87.0 <= q_freq <= 108.0 and bw_khz >= 50.0:
                        rec.mode_hint = "WFM"
                    elif 118.0 <= q_freq <= 137.0:
                        rec.mode_hint = "AM"
                    elif bw_khz > 0.0 and bw_khz <= 1.8:
                        rec.mode_hint = "CW"

                # Record max SNR in current 1-second history slot
                prev_slot_snr = self._cur_slot_map.get(ch_id, 0.0)
                if snr > prev_slot_snr:
                    self._cur_slot_map[ch_id] = snr

    def _compute_duty_pct_locked(self, rec: ChannelActivity) -> float:
        cid = int(round(rec.freq_mhz * self.COV_INV_MHZ))
        obs = self._cov_sec.get(cid, 0.0)
        denom = max(obs, rec.active_sec, 0.25)
        return float(min(100.0, (rec.active_sec / denom) * 100.0))

    def _pick_auto_span_locked(self, ref_center_mhz: float, scan_lo: float | None, scan_hi: float | None) -> tuple[float, float]:
        """Choose a clean frequency window avoiding empty multi-hundred-MHz gaps across disjoint bands."""
        if scan_lo is not None and scan_hi is not None and scan_hi > scan_lo + 0.05:
            return float(scan_lo), float(scan_hi)

        # Group observed 100 kHz coverage chunks within +-35 MHz of reference center
        if not self._cov_sec:
            return ref_center_mhz - 1.0, ref_center_mhz + 1.0

        near_chunks = [cid / self.COV_INV_MHZ for cid in self._cov_sec if abs((cid / self.COV_INV_MHZ) - ref_center_mhz) <= 35.0]
        if near_chunks:
            lo = min(near_chunks)
            hi = max(near_chunks)
            if hi - lo < 0.4:
                mid = 0.5 * (lo + hi)
                return mid - 0.5, mid + 0.5
            return lo, hi

        if self._max_obs_mhz > self._min_obs_mhz + 0.05:
            return self._min_obs_mhz, self._max_obs_mhz
        return ref_center_mhz - 1.0, ref_center_mhz + 1.0

    def get_top_channels(
        self,
        limit: int = 40,
        sort_by: str = "duty",
        freq_range: tuple[float, float] | None = None,
    ) -> list[dict]:
        """Return ranked active frequency channels for UI table & CSV export."""
        with self._lock:
            rows = []
            for rec in self._channels.values():
                if freq_range is not None and not (freq_range[0] <= rec.freq_mhz <= freq_range[1]):
                    continue
                duty = self._compute_duty_pct_locked(rec)
                avg_bw = (rec.bw_sum_khz / rec.bw_count) if rec.bw_count > 0 else 0.0
                # Composite heat score combining occupancy, airtime, and SNR
                heat_score = min(100.0, duty * 0.65 + min(35.0, rec.max_snr_db) * 1.0)
                rows.append({
                    "ch_id": rec.ch_id,
                    "freq_mhz": rec.freq_mhz,
                    "hits": rec.hits,
                    "active_sec": round(rec.active_sec, 1),
                    "duty_pct": round(duty, 1),
                    "max_snr_db": round(rec.max_snr_db, 1),
                    "last_snr_db": round(rec.last_snr_db, 1),
                    "avg_bw_khz": round(avg_bw, 1),
                    "mode_hint": rec.mode_hint,
                    "band_name": rec.band_name,
                    "last_seen_t": rec.last_seen_t,
                    "last_seen_str": datetime.fromtimestamp(rec.last_seen_t).strftime("%H:%M:%S") if rec.last_seen_t > 0 else "-",
                    "heat_score": round(heat_score, 1),
                })

        if sort_by == "snr":
            rows.sort(key=lambda r: (r["max_snr_db"], r["active_sec"]), reverse=True)
        elif sort_by == "airtime":
            rows.sort(key=lambda r: (r["active_sec"], r["max_snr_db"]), reverse=True)
        else:  # "duty"
            rows.sort(key=lambda r: (r["duty_pct"], r["active_sec"], r["max_snr_db"]), reverse=True)

        return rows[:limit] if limit > 0 else rows

    def get_heatmap_payload(
        self,
        scope: str = "AUTO",            # "AUTO" | "ALL"
        metric: str = "duty",           # "duty" | "snr" | "airtime"
        ref_center_mhz: float = 438.475,
        scan_lo: float | None = None,
        scan_hi: float | None = None,
        n_freq_bins: int = 360,
        max_time_rows: int = 180,
    ) -> dict:
        """Build 2D Time x Frequency thermal image + 1D channel heat bars + summary stats."""
        with self._lock:
            if scope == "ALL" and self._max_obs_mhz > self._min_obs_mhz + 0.05:
                f_lo, f_hi = self._min_obs_mhz, self._max_obs_mhz
            else:
                f_lo, f_hi = self._pick_auto_span_locked(ref_center_mhz, scan_lo, scan_hi)

            span = max(f_hi - f_lo, 0.20)
            # Snap number of frequency bins reasonably so single channels stay crisp & visible
            n_fb = int(max(120, min(n_freq_bins, 480)))

            # Collect history slices (most recent max_time_rows seconds)
            all_slots = list(self._history)
            if self._cur_slot_sec >= 0:
                all_slots.append((self._cur_slot_sec, dict(self._cur_slot_map)))
            if len(all_slots) > max_time_rows:
                all_slots = all_slots[-max_time_rows:]

            n_t = max(len(all_slots), 1)
            img = np.zeros((n_t, n_fb), dtype=np.float32)

            # Rasterize sparse 1-second (ch_id -> snr_db) records into 2D grid (row 0 = newest!)
            if all_slots:
                for row_i, (_ts, smap) in enumerate(reversed(all_slots)):
                    for ch_id, snr_val in smap.items():
                        f_mhz = ch_id / self.GRID_INV_MHZ
                        if f_lo <= f_mhz <= f_hi:
                            bi = int((f_mhz - f_lo) / span * (n_fb - 1))
                            if 0 <= bi < n_fb and snr_val > img[row_i, bi]:
                                img[row_i, bi] = snr_val

            # Build 1D channel vectors inside [f_lo, f_hi]
            ch_freqs = []
            ch_vals = []
            ch_snrs = []
            ch_duties = []
            ch_airtimes = []
            ch_hits = []
            in_span_count = 0
            for rec in self._channels.values():
                if f_lo <= rec.freq_mhz <= f_hi:
                    in_span_count += 1
                    duty = self._compute_duty_pct_locked(rec)
                    ch_freqs.append(rec.freq_mhz)
                    ch_duties.append(duty)
                    ch_snrs.append(rec.max_snr_db)
                    ch_airtimes.append(rec.active_sec)
                    ch_hits.append(rec.hits)
                    if metric == "snr":
                        ch_vals.append(rec.max_snr_db)
                    elif metric == "airtime":
                        ch_vals.append(rec.active_sec)
                    else:
                        ch_vals.append(duty)

            total_channels = len(self._channels)
            monitored_sec = float(self._total_monitored_sec)

        return {
            "f_lo_mhz": float(f_lo),
            "f_hi_mhz": float(f_hi),
            "img_2d": img,                                      # shape (n_t, n_fb), values = SNR dB
            "n_time_rows": n_t,
            "ch_freqs": np.asarray(ch_freqs, dtype=np.float64),
            "ch_vals": np.asarray(ch_vals, dtype=np.float32),
            "ch_duties": np.asarray(ch_duties, dtype=np.float32),
            "ch_snrs": np.asarray(ch_snrs, dtype=np.float32),
            "ch_airtimes": np.asarray(ch_airtimes, dtype=np.float32),
            "ch_hits": np.asarray(ch_hits, dtype=np.int32),
            "in_span_count": in_span_count,
            "total_channels": total_channels,
            "monitored_sec": monitored_sec,
            "metric": metric,
        }

    def export_csv(self, out_path: Path, sort_by: str = "duty") -> int:
        """Export all discovered active frequencies to an Excel-compatible UTF-8-SIG CSV."""
        rows = self.get_top_channels(limit=0, sort_by=sort_by)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow([
                "频率(MHz)", "活跃占比(%)", "累计活跃时长(s)", "命中次数",
                "峰值SNR(dB)", "典型带宽(kHz)", "推测制式", "波段用途", "最近活跃时间",
            ])
            for r in rows:
                w.writerow([
                    f"{r['freq_mhz']:.4f}",
                    f"{r['duty_pct']:.1f}",
                    f"{r['active_sec']:.1f}",
                    r["hits"],
                    f"{r['max_snr_db']:.1f}",
                    f"{r['avg_bw_khz']:.1f}",
                    r["mode_hint"],
                    r["band_name"],
                    r["last_seen_str"],
                ])
        return len(rows)

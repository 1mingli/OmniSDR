# -*- coding: utf-8 -*-
"""Offline IQ Source-Data Playback Engine (.cu8 RTL-SDR uint8 & .cf32 complex64).

Allows replaying recorded or merged IQ files through the exact same OmniSDR live spectrum,
waterfall, AMR, analog/SSB/DMR demodulator, and audio clarity filter pipeline with loop & seek.
"""

import json
import re
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np


def inspect_iq_file(path: Path) -> dict:
    """Read companion .json metadata or infer format, sample rate, center frequency, and duration."""
    p = Path(path)
    ext = p.suffix.lower()
    is_cf32 = ext in (".cf32", ".fc32", ".cfile")
    bytes_per_sample = 8 if is_cf32 else 2
    file_bytes = p.stat().st_size if p.exists() else 0

    meta: dict = {}
    jp = p.with_suffix(".json")
    if jp.exists():
        try:
            meta = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    if meta.get("dtype") == "complex64":
        is_cf32 = True
        bytes_per_sample = 8
    elif meta.get("dtype") == "uint8_iq_interleaved":
        is_cf32 = False
        bytes_per_sample = 2

    # Sample rate from JSON -> filename hint -> sensible default
    sr = int(meta.get("sample_rate") or 0)
    if sr <= 0:
        m_sr = re.search(r"_(\d+)k(?:_|\.)", p.name, flags=re.IGNORECASE)
        if m_sr:
            sr = int(m_sr.group(1)) * 1000
    if sr <= 0:
        sr = 48_000 if is_cf32 else 1_152_000

    # Center frequency from JSON -> filename hint -> default
    center_hz = int(meta.get("center_hz") or 0)
    if center_hz <= 0 and meta.get("freq_mhz"):
        center_hz = int(round(float(meta["freq_mhz"]) * 1e6))
    if center_hz <= 0:
        m_f = re.search(r"(\d+\.\d+)\s*MHz", p.name, flags=re.IGNORECASE)
        if m_f:
            center_hz = int(round(float(m_f.group(1)) * 1e6))
    if center_hz <= 0:
        center_hz = 438_825_000

    vfo_mhz = float(meta.get("vfo_mhz") or (center_hz / 1e6))
    total_samples = file_bytes // bytes_per_sample
    dur_s = total_samples / float(max(sr, 1))
    return {
        "path": p,
        "is_cf32": is_cf32,
        "bytes_per_sample": bytes_per_sample,
        "sample_rate": sr,
        "center_hz": center_hz,
        "center_mhz": center_hz / 1e6,
        "vfo_mhz": vfo_mhz,
        "total_samples": total_samples,
        "dur_s": round(dur_s, 2),
        "file_bytes": file_bytes,
    }


class IqFileSource:
    """Real-time paced offline IQ file player supporting seek, pause, and seamless looping."""

    def __init__(self):
        self.path: Path | None = None
        self.is_cf32 = False
        self.bytes_per_sample = 2
        self.sample_rate = 1_152_000
        self.center_hz = 438_825_000
        self.total_samples = 0
        self.dur_s = 0.0
        self.loop = True
        self.paused = False

        self._running = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._pos_samples = 0
        self._seek_req: int | None = None
        self._on_chunk: Callable[[bytes | np.ndarray, int, int, bool], None] | None = None
        self.last_error = ""
        self.device_name = "离线 IQ 文件"

    @property
    def is_running(self) -> bool:
        return self._running

    def get_progress(self) -> tuple[float, float, float]:
        with self._lock:
            cur = self._pos_samples
            tot = max(1, self.total_samples)
            sr = max(1, self.sample_rate)
        cur_s = cur / float(sr)
        tot_s = tot / float(sr)
        return cur_s, tot_s, min(1.0, max(0.0, cur / float(tot)))

    def seek_ratio(self, ratio_0_1: float):
        r = float(max(0.0, min(1.0, ratio_0_1)))
        with self._lock:
            self._seek_req = int(round(r * max(0, self.total_samples - 1)))

    def start(
        self,
        path: Path,
        on_chunk: Callable[[bytes | np.ndarray, int, int, bool], None],
        override_sr: int | None = None,
        override_center_hz: int | None = None,
    ) -> tuple[bool, dict]:
        p = Path(path)
        if not p.exists() or not p.is_file():
            self.last_error = f"IQ 文件不存在: {p}"
            return False, {}

        info = inspect_iq_file(p)
        if info["total_samples"] < 64:
            self.last_error = "IQ 文件为空或采样点数过少。"
            return False, info

        self.stop()
        with self._lock:
            self.path = p
            self.is_cf32 = bool(info["is_cf32"])
            self.bytes_per_sample = int(info["bytes_per_sample"])
            self.sample_rate = int(override_sr or info["sample_rate"])
            self.center_hz = int(override_center_hz or info["center_hz"])
            self.total_samples = int(info["total_samples"])
            self.dur_s = self.total_samples / float(max(self.sample_rate, 1))
            self._pos_samples = 0
            self._seek_req = None
            self._on_chunk = on_chunk
            self.paused = False
            self.last_error = ""
            self.device_name = f"IQ回放: {p.name}"
            self._running = True

        self._thread = threading.Thread(target=self._read_loop, name="IqFilePlayer", daemon=True)
        self._thread.start()
        return True, info

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _read_loop(self):
        assert self.path is not None
        # Target ~45 ms chunks (~22 chunks/sec) aligned cleanly to 64 samples
        chunk_samples = max(1024, int(round(self.sample_rate * 0.045)))
        chunk_samples = (chunk_samples // 64) * 64
        chunk_bytes = chunk_samples * self.bytes_per_sample
        chunk_dt = chunk_samples / float(max(self.sample_rate, 1))

        try:
            with self.path.open("rb") as fh:
                next_t = time.monotonic()
                while self._running:
                    if self.paused:
                        time.sleep(0.03)
                        next_t = time.monotonic()
                        continue

                    with self._lock:
                        sq = self._seek_req
                        self._seek_req = None
                    if sq is not None:
                        byte_off = max(0, min(self.total_samples - 1, sq)) * self.bytes_per_sample
                        fh.seek(byte_off)
                        with self._lock:
                            self._pos_samples = byte_off // self.bytes_per_sample
                        next_t = time.monotonic()

                    raw = fh.read(chunk_bytes)
                    if not raw or len(raw) < self.bytes_per_sample * 16:
                        if self.loop:
                            fh.seek(0)
                            with self._lock:
                                self._pos_samples = 0
                            continue
                        else:
                            break

                    # Align partial tail cleanly to whole samples
                    usable = (len(raw) // self.bytes_per_sample) * self.bytes_per_sample
                    if usable < len(raw):
                        raw = raw[:usable]
                    n_s = usable // self.bytes_per_sample

                    with self._lock:
                        self._pos_samples += n_s

                    if self._on_chunk is not None:
                        if self.is_cf32:
                            iq = np.frombuffer(raw, dtype=np.complex64).copy()
                            self._on_chunk(iq, self.center_hz, self.sample_rate, True)
                        else:
                            self._on_chunk(raw, self.center_hz, self.sample_rate, False)

                    next_t += chunk_dt
                    sleep_s = next_t - time.monotonic()
                    if sleep_s > 0.001:
                        time.sleep(min(sleep_s, 0.25))
                    elif sleep_s < -0.25:
                        next_t = time.monotonic()
        except Exception as exc:
            self.last_error = str(exc)
        finally:
            self._running = False

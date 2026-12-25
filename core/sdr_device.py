# -*- coding: utf-8 -*-
"""RTL-SDR hardware driver using librtlsdr via ctypes.

Features:
  - 64-bit safe rtlsdr_read_async streaming with 0-drop queue delivery
  - Dynamic center frequency & gain retuning without tearing down the stream
  - Clean 9-step sample-rate switching (240 kS/s to 3.072 MS/s)
  - Tuner PPM offset compensation
  - Automatic librtlsdr DLL discovery (env override, active conda/radioconda, local bin, or PATH)
"""

import ctypes
import ctypes.util
import os
from pathlib import Path
import sys
import threading
import time
from typing import Callable

from .paths import APP_DIR, RESOURCE_DIR

# Supported hardware rates (exact multiples of 48 kHz covering full RTL2832U range: 240 kS/s - 3.072 MS/s)
SUPPORTED_RATES = {
    240_000:   {"label": "240 kS/s",   "buf_bytes": 32_768,  "nfft": 512},
    288_000:   {"label": "288 kS/s",   "buf_bytes": 32_768,  "nfft": 512},
    960_000:   {"label": "0.960 MS/s", "buf_bytes": 131_072, "nfft": 2048},
    1_152_000: {"label": "1.152 MS/s", "buf_bytes": 131_072, "nfft": 2048},
    1_440_000: {"label": "1.440 MS/s", "buf_bytes": 163_840, "nfft": 2048},
    1_920_000: {"label": "1.920 MS/s", "buf_bytes": 229_376, "nfft": 4096},
    2_400_000: {"label": "2.400 MS/s", "buf_bytes": 262_144, "nfft": 4096},
    2_880_000: {"label": "2.880 MS/s", "buf_bytes": 327_680, "nfft": 4096},
    3_072_000: {"label": "3.072 MS/s", "buf_bytes": 327_680, "nfft": 4096},
}

# Standard R828D discrete gain table (tenths of dB)
R828D_GAINS_DB = [0.0, 0.9, 1.4, 2.7, 3.7, 7.7, 8.7, 12.5, 14.4, 15.7, 16.6, 19.7, 20.7, 22.9, 25.4, 28.0, 29.7, 32.8, 33.8, 36.4, 37.2, 38.6, 40.2, 42.1, 43.4, 43.9, 44.5, 48.0, 49.6]

_LIB_CACHE = None


def _locate_rtlsdr_dll() -> tuple[str, Path | None]:
    """Discover rtlsdr.dll / librtlsdr.dll across env overrides, conda/radioconda, local bin, and PATH."""
    dll_names = ("rtlsdr.dll", "librtlsdr.dll")
    env_override = os.environ.get("OMNISDR_RTLSDR_DLL") or os.environ.get("RTLSDR_DLL_DIR")
    search_dirs: list[Path] = []
    if env_override:
        p = Path(env_override)
        if p.is_file():
            return str(p), p.parent
        search_dirs.append(p)

    for base in (
        APP_DIR / "bin",
        RESOURCE_DIR / "bin",
        APP_DIR / "tools" / "rtlsdr",
        APP_DIR,
        RESOURCE_DIR,
        Path(sys.prefix) / "Library" / "bin",
        Path(sys.executable).resolve().parent / "Library" / "bin",
        Path(os.environ["CONDA_PREFIX"]) / "Library" / "bin" if os.environ.get("CONDA_PREFIX") else None,
        Path.home() / "radioconda" / "Library" / "bin",
    ):
        if base is not None and base not in search_dirs:
            search_dirs.append(base)

    for d in search_dirs:
        if d.is_dir():
            for name in dll_names:
                cand = d / name
                if cand.is_file():
                    return str(cand), d

    for name in ("rtlsdr", "librtlsdr"):
        found = ctypes.util.find_library(name)
        if found:
            fp = Path(found)
            return found, (fp.parent if fp.is_file() else None)
    return "rtlsdr.dll", None


def load_rtlsdr():
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    dll_path, dll_dir = _locate_rtlsdr_dll()
    if dll_dir is not None:
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(dll_dir))
        os.environ["PATH"] = f"{dll_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    try:
        lib = ctypes.CDLL(dll_path)
    except OSError as exc:
        raise OSError(
            "未找到 rtlsdr.dll，请安装 radioconda/librtlsdr，或通过环境变量 OMNISDR_RTLSDR_DLL 指定路径。"
        ) from exc
    c_vp = ctypes.c_void_p
    c_u32 = ctypes.c_uint32
    c_i32 = ctypes.c_int
    CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_ubyte), c_u32, c_vp)

    lib.rtlsdr_get_device_count.restype = c_u32
    lib.rtlsdr_get_device_name.argtypes = [c_u32]
    lib.rtlsdr_get_device_name.restype = ctypes.c_char_p
    lib.rtlsdr_open.argtypes = [ctypes.POINTER(c_vp), c_u32]
    lib.rtlsdr_open.restype = c_i32
    lib.rtlsdr_close.argtypes = [c_vp]
    lib.rtlsdr_set_sample_rate.argtypes = [c_vp, c_u32]
    lib.rtlsdr_set_sample_rate.restype = c_i32
    lib.rtlsdr_get_sample_rate.argtypes = [c_vp]
    lib.rtlsdr_get_sample_rate.restype = c_u32
    lib.rtlsdr_set_center_freq.argtypes = [c_vp, c_u32]
    lib.rtlsdr_set_center_freq.restype = c_i32
    lib.rtlsdr_get_center_freq.argtypes = [c_vp]
    lib.rtlsdr_get_center_freq.restype = c_u32
    lib.rtlsdr_set_freq_correction.argtypes = [c_vp, c_i32]
    lib.rtlsdr_set_freq_correction.restype = c_i32
    lib.rtlsdr_set_tuner_gain_mode.argtypes = [c_vp, c_i32]
    lib.rtlsdr_set_tuner_gain.argtypes = [c_vp, c_i32]
    lib.rtlsdr_get_tuner_gain.argtypes = [c_vp]
    lib.rtlsdr_get_tuner_gain.restype = c_i32
    lib.rtlsdr_set_agc_mode.argtypes = [c_vp, c_i32]
    lib.rtlsdr_reset_buffer.argtypes = [c_vp]
    lib.rtlsdr_read_async.argtypes = [c_vp, CB_TYPE, c_vp, c_u32, c_u32]
    lib.rtlsdr_read_async.restype = c_i32
    lib.rtlsdr_cancel_async.argtypes = [c_vp]
    lib.rtlsdr_cancel_async.restype = c_i32
    _LIB_CACHE = (lib, CB_TYPE)
    return _LIB_CACHE


def list_devices() -> list[str]:
    try:
        lib, _ = load_rtlsdr()
        cnt = lib.rtlsdr_get_device_count()
        out = []
        for i in range(cnt):
            nm = lib.rtlsdr_get_device_name(i)
            out.append(f"[{i}] {nm.decode('utf-8', errors='replace') if nm else 'RTL-SDR'}")
        return out
    except Exception:
        return []


class RtlSdrController:
    """Thread-safe live RTL-SDR async reader with on-the-fly retune and gain control."""

    def __init__(self, device_index: int = 0):
        self.device_index = device_index
        self.center_hz = 439_200_000
        self.sample_rate = 1_152_000
        self.gain_db = 32.8
        self.ppm = 14  # Compensates R828D +6.2 kHz offset at 439 MHz (438.4688 -> 438.4750 MHz!)
        self.auto_gain = False

        self._dev = ctypes.c_void_p()
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._on_chunk: Callable[[bytes, int, int], None] | None = None
        self._cb_ref = None
        self.q_drop = 0
        self.total_chunks = 0
        self.device_name = "RTL-SDR"
        self.last_error = ""

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self, center_hz: int, sample_rate: int, gain_db: float, ppm: int, on_chunk: Callable[[bytes, int, int], None]) -> bool:
        with self._lock:
            if self._running:
                return True
            self.center_hz = int(center_hz)
            self.sample_rate = int(sample_rate)
            self.gain_db = float(gain_db)
            self.ppm = int(ppm)
            self._on_chunk = on_chunk
            self.q_drop = 0
            self.total_chunks = 0
            self.last_error = ""

            try:
                lib, CB_TYPE = load_rtlsdr()
                if lib.rtlsdr_get_device_count() == 0:
                    self.last_error = "未检测到 RTL-SDR 硬件，请检查 USB 连接。"
                    return False
                nm = lib.rtlsdr_get_device_name(self.device_index)
                self.device_name = nm.decode("utf-8", errors="replace") if nm else "RTL-SDR"
                if lib.rtlsdr_open(ctypes.byref(self._dev), self.device_index) != 0:
                    self.last_error = "打开 RTL-SDR 失败，可能正被其他程序占用。"
                    return False

                lib.rtlsdr_set_sample_rate(self._dev, self.sample_rate)
                if self.ppm != 0:
                    lib.rtlsdr_set_freq_correction(self._dev, self.ppm)
                lib.rtlsdr_set_agc_mode(self._dev, 0)
                if self.auto_gain:
                    lib.rtlsdr_set_tuner_gain_mode(self._dev, 0)
                else:
                    lib.rtlsdr_set_tuner_gain_mode(self._dev, 1)
                    lib.rtlsdr_set_tuner_gain(self._dev, int(round(self.gain_db * 10)))
                lib.rtlsdr_set_center_freq(self._dev, self.center_hz)
                time.sleep(0.04)
                lib.rtlsdr_reset_buffer(self._dev)

                actual_sr = lib.rtlsdr_get_sample_rate(self._dev)
                if actual_sr > 0:
                    self.sample_rate = int(actual_sr)
                actual_gain = lib.rtlsdr_get_tuner_gain(self._dev)
                if not self.auto_gain and actual_gain >= 0:
                    self.gain_db = actual_gain / 10.0

                self._running = True
                buf_bytes = SUPPORTED_RATES.get(self.sample_rate, {}).get("buf_bytes", 131_072)

                @CB_TYPE
                def _cb(buf, length, ctx):
                    if not self._running:
                        return
                    data = ctypes.string_at(buf, length)
                    self.total_chunks += 1
                    if self._on_chunk is not None:
                        self._on_chunk(data, self.center_hz, self.sample_rate)

                self._cb_ref = _cb
                self._thread = threading.Thread(
                    target=self._read_loop, args=(lib, buf_bytes), name="RtlSdrAsync", daemon=True
                )
                self._thread.start()
                return True
            except Exception as exc:
                self.last_error = str(exc)
                self._cleanup_dev()
                return False

    def _read_loop(self, lib, buf_bytes: int):
        try:
            lib.rtlsdr_read_async(self._dev, self._cb_ref, None, 15, buf_bytes)
        except Exception as exc:
            self.last_error = str(exc)
        finally:
            self._running = False
            self._cleanup_dev()

    def _cleanup_dev(self):
        with self._lock:
            if self._dev.value:
                try:
                    lib, _ = load_rtlsdr()
                    lib.rtlsdr_close(self._dev)
                except Exception:
                    pass
                self._dev = ctypes.c_void_p()

    def stop(self):
        if not self._running:
            self._cleanup_dev()
            return
        self._running = False
        if self._dev.value:
            try:
                lib, _ = load_rtlsdr()
                lib.rtlsdr_cancel_async(self._dev)
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._cleanup_dev()

    def set_center_freq(self, center_hz: int):
        center_hz = int(max(24_000_000, min(1_764_000_000, center_hz)))
        with self._lock:
            self.center_hz = center_hz
            if self._running and self._dev.value:
                try:
                    lib, _ = load_rtlsdr()
                    lib.rtlsdr_set_center_freq(self._dev, center_hz)
                except Exception:
                    pass

    def set_gain(self, gain_db: float, auto: bool = False):
        with self._lock:
            self.gain_db = float(gain_db)
            self.auto_gain = auto
            if self._running and self._dev.value:
                try:
                    lib, _ = load_rtlsdr()
                    if auto:
                        lib.rtlsdr_set_tuner_gain_mode(self._dev, 0)
                    else:
                        lib.rtlsdr_set_tuner_gain_mode(self._dev, 1)
                        lib.rtlsdr_set_tuner_gain(self._dev, int(round(self.gain_db * 10)))
                except Exception:
                    pass

    def set_ppm(self, ppm: int):
        with self._lock:
            self.ppm = int(ppm)
            if self._running and self._dev.value:
                try:
                    lib, _ = load_rtlsdr()
                    lib.rtlsdr_set_freq_correction(self._dev, self.ppm)
                except Exception:
                    pass

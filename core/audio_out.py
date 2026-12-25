# -*- coding: utf-8 -*-
"""Zero-dependency Windows low-latency streaming audio output via winmm.dll (waveOut).

Plays 48 kHz mono 16-bit signed PCM continuously using a ring of prepared WAVEHDR buffers.
Completely avoids PyAudio/PortAudio/QtMultimedia DLL issues on Windows.
"""

import ctypes
import queue
import threading
import time
from pathlib import Path

import numpy as np

WINMM = ctypes.windll.winmm
WAVE_MAPPER = 0xFFFFFFFF
WHDR_DONE = 0x00000001
WHDR_PREPARED = 0x00000002


class WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", ctypes.c_ushort),
        ("nChannels", ctypes.c_ushort),
        ("nSamplesPerSec", ctypes.c_uint32),
        ("nAvgBytesPerSec", ctypes.c_uint32),
        ("nBlockAlign", ctypes.c_ushort),
        ("wBitsPerSample", ctypes.c_ushort),
        ("cbSize", ctypes.c_ushort),
    ]


class WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_void_p),
        ("dwBufferLength", ctypes.c_uint32),
        ("dwBytesRecorded", ctypes.c_uint32),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", ctypes.c_uint32),
        ("dwLoops", ctypes.c_uint32),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


class WAVEOUTCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", ctypes.c_ushort),
        ("wPid", ctypes.c_ushort),
        ("vDriverVersion", ctypes.c_uint32),
        ("szPname", ctypes.c_wchar * 32),
        ("dwFormats", ctypes.c_uint32),
        ("wChannels", ctypes.c_ushort),
        ("wReserved1", ctypes.c_ushort),
        ("dwSupport", ctypes.c_uint32),
    ]


WINMM.waveOutGetNumDevs.restype = ctypes.c_uint32
WINMM.waveOutGetDevCapsW.argtypes = [ctypes.c_size_t, ctypes.POINTER(WAVEOUTCAPSW), ctypes.c_uint32]
WINMM.waveOutGetDevCapsW.restype = ctypes.c_uint32


def list_audio_output_devices() -> list[tuple[int, str]]:
    """Return available Windows waveOut playback devices as [(device_id, display_name), ...]."""
    devices: list[tuple[int, str]] = [(-1, "系统默认输出")]
    try:
        cnt = int(WINMM.waveOutGetNumDevs())
        caps = WAVEOUTCAPSW()
        sz = ctypes.sizeof(WAVEOUTCAPSW)
        for dev_id in range(cnt):
            if WINMM.waveOutGetDevCapsW(dev_id, ctypes.byref(caps), sz) == 0:
                name = caps.szPname.strip() or f"音频设备 #{dev_id}"
                devices.append((dev_id, name))
    except Exception:
        pass
    return devices


WINMM.waveOutOpen.argtypes = [
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_uint32,
    ctypes.POINTER(WAVEFORMATEX),
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_uint32,
]
WINMM.waveOutOpen.restype = ctypes.c_uint32
WINMM.waveOutPrepareHeader.argtypes = [ctypes.c_void_p, ctypes.POINTER(WAVEHDR), ctypes.c_uint32]
WINMM.waveOutPrepareHeader.restype = ctypes.c_uint32
WINMM.waveOutUnprepareHeader.argtypes = [ctypes.c_void_p, ctypes.POINTER(WAVEHDR), ctypes.c_uint32]
WINMM.waveOutUnprepareHeader.restype = ctypes.c_uint32
WINMM.waveOutWrite.argtypes = [ctypes.c_void_p, ctypes.POINTER(WAVEHDR), ctypes.c_uint32]
WINMM.waveOutWrite.restype = ctypes.c_uint32
WINMM.waveOutReset.argtypes = [ctypes.c_void_p]
WINMM.waveOutReset.restype = ctypes.c_uint32
WINMM.waveOutClose.argtypes = [ctypes.c_void_p]
WINMM.waveOutClose.restype = ctypes.c_uint32


class WaveOutPlayer:
    """Thread-safe streaming 48 kHz mono int16 audio player using Windows winmm."""

    def __init__(self, sample_rate: int = 48000, n_buffers: int = 16):
        self.sample_rate = sample_rate
        self.n_buffers = n_buffers
        self.volume = 0.75
        self.muted = False
        self.device_id = -1  # -1 = WAVE_MAPPER (Windows default device)
        self._q: queue.Queue = queue.Queue(maxsize=64)
        self.underruns = 0
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._hwo = ctypes.c_void_p()
        self._running = False
        self._lock = threading.Lock()

    def set_device(self, device_id: int) -> bool:
        dev = int(device_id)
        if dev == self.device_id:
            return True
        was_running = self._running
        if was_running:
            self.stop()
        self.device_id = dev
        if was_running:
            return self.start()
        return True

    def start(self) -> bool:
        with self._lock:
            if self._running:
                return True
            wfx = WAVEFORMATEX(1, 1, self.sample_rate, self.sample_rate * 2, 2, 16, 0)
            dev_arg = WAVE_MAPPER if self.device_id < 0 else ctypes.c_uint32(self.device_id).value
            res = WINMM.waveOutOpen(ctypes.byref(self._hwo), dev_arg, ctypes.byref(wfx), 0, 0, 0)
            if res != 0 and dev_arg != WAVE_MAPPER:
                # Fallback gracefully to system default if saved device was unplugged
                self.device_id = -1
                res = WINMM.waveOutOpen(ctypes.byref(self._hwo), WAVE_MAPPER, ctypes.byref(wfx), 0, 0, 0)
            if res != 0:
                return False
            self._stop_evt.clear()
            self._running = True
            self._thread = threading.Thread(target=self._loop, name="AudioOut", daemon=True)
            self._thread.start()
            return True

    def stop(self):
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._stop_evt.set()
            try:
                self._q.put_nowait(None)
            except queue.Full:
                pass
        if self._thread:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._hwo.value:
            WINMM.waveOutReset(self._hwo)
            WINMM.waveOutClose(self._hwo)
            self._hwo = ctypes.c_void_p()

    def flush(self):
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def write_float(self, samples: np.ndarray):
        """Queue float32 samples in [-1, 1] for playback."""
        if not self._running or len(samples) == 0:
            return
        if self.muted or self.volume <= 0.001:
            pcm = np.zeros(len(samples), dtype=np.int16)
        else:
            scaled = np.clip(samples * (self.volume * 32000.0), -32767.0, 32767.0)
            pcm = scaled.astype(np.int16)
        raw = pcm.tobytes()
        try:
            self._q.put_nowait(raw)
        except queue.Full:
            # Drop oldest packet to preserve low latency
            try:
                self._q.get_nowait()
                self._q.put_nowait(raw)
            except Exception:
                pass

    def write_int16(self, pcm: np.ndarray):
        if not self._running or len(pcm) == 0:
            return
        if self.muted or self.volume <= 0.001:
            raw = bytes(len(pcm) * 2)
        else:
            scaled = np.clip(pcm.astype(np.float32) * self.volume, -32767.0, 32767.0).astype(np.int16)
            raw = scaled.tobytes()
        try:
            self._q.put_nowait(raw)
        except queue.Full:
            try:
                self._q.get_nowait()
                self._q.put_nowait(raw)
            except Exception:
                pass

    def _loop(self):
        active_hdrs: list[tuple[WAVEHDR, ctypes.Array]] = []
        hdr_size = ctypes.sizeof(WAVEHDR)

        def reap_done():
            still = []
            for hdr, buf in active_hdrs:
                if hdr.dwFlags & WHDR_DONE:
                    WINMM.waveOutUnprepareHeader(self._hwo, ctypes.byref(hdr), hdr_size)
                else:
                    still.append((hdr, buf))
            active_hdrs[:] = still

        had_audio = False
        while not self._stop_evt.is_set():
            try:
                raw = self._q.get(timeout=0.05)
            except queue.Empty:
                reap_done()
                if had_audio and len(active_hdrs) == 0:
                    had_audio = False
                continue
            if raw is None:
                break
            reap_done()
            if had_audio and len(active_hdrs) == 0:
                self.underruns += 1
            while len(active_hdrs) >= self.n_buffers and not self._stop_evt.is_set():
                time.sleep(0.004)
                reap_done()
            if self._stop_evt.is_set():
                break
            buf = ctypes.create_string_buffer(raw, len(raw))
            hdr = WAVEHDR()
            hdr.lpData = ctypes.addressof(buf)
            hdr.dwBufferLength = len(raw)
            if WINMM.waveOutPrepareHeader(self._hwo, ctypes.byref(hdr), hdr_size) == 0:
                if WINMM.waveOutWrite(self._hwo, ctypes.byref(hdr), hdr_size) == 0:
                    active_hdrs.append((hdr, buf))
                    had_audio = True
                else:
                    WINMM.waveOutUnprepareHeader(self._hwo, ctypes.byref(hdr), hdr_size)

        # Clean up remaining buffers
        WINMM.waveOutReset(self._hwo)
        for hdr, _ in active_hdrs:
            WINMM.waveOutUnprepareHeader(self._hwo, ctypes.byref(hdr), hdr_size)


def play_wav_file_async(wav_path: Path):
    """Play a saved WAV file in a background thread via Windows PlaySound."""
    SND_FILENAME = 0x00020000
    SND_ASYNC = 0x0001
    WINMM.PlaySoundW(str(wav_path), None, SND_FILENAME | SND_ASYNC)


def stop_wav_file_playback():
    WINMM.PlaySoundW(None, None, 0)

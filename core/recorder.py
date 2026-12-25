# -*- coding: utf-8 -*-
"""Squelch-triggered audio recorder + background multi-channel IQ episode recorder + conversation merger."""

import json
import queue
import threading
import time
import wave
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .amr_classifier import detect_ctcss
from .demod_dmr import decode_dmr_episode_offline
from .dsp_pipeline import StreamingChannelizer
from .paths import APP_DIR

RECORD_BASE = APP_DIR / "recordings"
RECORD_BASE.mkdir(parents=True, exist_ok=True)


class TriggeredRecorder:
    """Manages VFO squelch-triggered recording, manual recording, and optional background multi-channel capture."""

    def __init__(self, on_clip_saved: Callable[[dict], None] | None = None):
        self.on_clip_saved = on_clip_saved
        self.session_name = f"omnisdr_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.session_dir = RECORD_BASE / self.session_name
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.session_dir / "session_log.json"

        self.auto_trigger_enabled = False
        self.manual_rec_enabled = False
        self.bg_multi_enabled = False
        # Recording format: "AUDIO" (.wav) | "IQ_CH" (channel .cf32) | "IQ_RAW" (wideband .cu8) | "BOTH" (.wav + .cf32)
        self.record_format = "AUDIO"
        self.hang_sec = 2.0
        self.min_clip_sec = 0.5

        # Live VFO audio pre-roll (~1.0s @ 48kHz -> ~20 chunks of ~2400 samples)
        self._preroll = deque(maxlen=20)
        self._vfo_active = False
        self._vfo_buf: list[np.ndarray] = []
        self._vfo_meta: dict = {}
        self._vfo_last_open_t = 0.0

        # Non-blocking streaming IQ source-data writer (Channel .cf32 + Wideband .cu8)
        self._iq_ch_preroll = deque(maxlen=18)   # ~1.0s of channel IQ chunks
        self._iq_ch_active = False
        self._iq_ch_last_open_t = 0.0
        self._iq_ch_meta: dict = {}
        self._iq_ch_samples = 0

        self._iq_raw_preroll = deque(maxlen=18)  # ~1.0s of raw uint8 USB chunks
        self._iq_raw_active = False
        self._iq_raw_last_open_t = 0.0
        self._iq_raw_meta: dict = {}
        self._iq_raw_bytes = 0

        self._io_q: queue.Queue = queue.Queue(maxsize=128)
        self._io_stop = threading.Event()
        self._io_thread = threading.Thread(target=self._iq_io_worker, name="IqDiskWriter", daemon=True)
        self._io_thread.start()

        self._ep_counter = 0
        self._lock = threading.Lock()
        self.clips: list[dict] = []

        # Background multi-channel narrowband capture
        self._bg_channels: dict[int, dict] = {}
        self._bg_preroll = deque(maxlen=9)
        self._bg_decode_q: queue.Queue = queue.Queue(maxsize=32)
        self._bg_stop = threading.Event()
        self._bg_thread = threading.Thread(target=self._bg_worker, name="BgRecorderDecode", daemon=True)
        self._bg_thread.start()

    @property
    def is_vfo_recording(self) -> bool:
        return self._vfo_active or self._iq_ch_active or self._iq_raw_active

    def set_record_format(self, fmt: str):
        fmt = fmt.upper()
        if fmt not in ("AUDIO", "IQ_CH", "IQ_RAW", "BOTH"):
            fmt = "AUDIO"
        if fmt != self.record_format:
            self.flush_vfo()
            self.record_format = fmt

    def start_new_session(self):
        self.flush_vfo()
        self.session_name = f"omnisdr_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.session_dir = RECORD_BASE / self.session_name
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.session_dir / "session_log.json"
        self.clips.clear()
        self._ep_counter = 0

    def push_vfo_audio(
        self,
        aud48: np.ndarray,
        squelch_open: bool,
        freq_mhz: float,
        mode: str,
        snr_db: float,
        extra_tag: str = "",
    ):
        """Feed 48 kHz float32 audio from active VFO demodulator (including live DMR UDP output)."""
        if self.record_format not in ("AUDIO", "BOTH"):
            return
        if len(aud48) == 0:
            return
        now = time.time()
        should_rec = self.manual_rec_enabled or (self.auto_trigger_enabled and squelch_open)

        with self._lock:
            if should_rec:
                if not self._vfo_active:
                    self._ep_counter += 1
                    self._vfo_active = True
                    self._vfo_buf = list(self._preroll) if self.auto_trigger_enabled and not self.manual_rec_enabled else []
                    self._vfo_meta = {
                        "ep_id": self._ep_counter,
                        "start_wall": datetime.now().strftime("%H:%M:%S"),
                        "freq_mhz": round(freq_mhz, 5),
                        "mode": mode,
                        "peak_snr_db": round(snr_db, 1),
                        "tag": extra_tag,
                    }
                else:
                    # If frequency changed significantly mid-recording, split cleanly
                    if abs(freq_mhz - self._vfo_meta["freq_mhz"]) > 0.015:
                        self._finalize_vfo_locked()
                        self._ep_counter += 1
                        self._vfo_active = True
                        self._vfo_buf = []
                        self._vfo_meta = {
                            "ep_id": self._ep_counter,
                            "start_wall": datetime.now().strftime("%H:%M:%S"),
                            "freq_mhz": round(freq_mhz, 5),
                            "mode": mode,
                            "peak_snr_db": round(snr_db, 1),
                            "tag": extra_tag,
                        }
                    else:
                        if snr_db > self._vfo_meta["peak_snr_db"]:
                            self._vfo_meta["peak_snr_db"] = round(snr_db, 1)
                        if extra_tag and not self._vfo_meta["tag"]:
                            self._vfo_meta["tag"] = extra_tag
                self._vfo_buf.append(aud48.copy())
                self._vfo_last_open_t = now
                # Split if single recording exceeds 120s
                tot_s = sum(len(x) for x in self._vfo_buf) / 48_000.0
                if tot_s >= 120.0:
                    self._finalize_vfo_locked()
            else:
                if self._vfo_active:
                    # Keep brief hang-time tail unless manual record was explicitly stopped
                    if (not self.auto_trigger_enabled) or (now - self._vfo_last_open_t >= self.hang_sec):
                        self._finalize_vfo_locked()
                    else:
                        self._vfo_buf.append(aud48.copy())
                else:
                    self._preroll.append(aud48.copy())

    def flush_vfo(self):
        with self._lock:
            if self._vfo_active:
                self._finalize_vfo_locked()
            if self._iq_ch_active:
                self._close_iq_ch_locked()
            if self._iq_raw_active:
                self._close_iq_raw_locked()

    def push_vfo_iq(
        self,
        iq_ch: np.ndarray,
        iq_sr: int,
        squelch_open: bool,
        freq_mhz: float,
        mode: str,
        snr_db: float,
    ):
        """Stream lossless VFO channel complex64 IQ (.cf32) + metadata when format is IQ_CH or BOTH."""
        if self.record_format not in ("IQ_CH", "BOTH"):
            return
        if len(iq_ch) == 0:
            return
        now = time.time()
        should_rec = self.manual_rec_enabled or (self.auto_trigger_enabled and squelch_open)

        with self._lock:
            if should_rec:
                need_new = (not self._iq_ch_active) or (
                    abs(freq_mhz - self._iq_ch_meta.get("freq_mhz", 0.0)) > 0.015
                    or iq_sr != self._iq_ch_meta.get("sample_rate", 0)
                )
                if need_new:
                    if self._iq_ch_active:
                        self._close_iq_ch_locked()
                    self._ep_counter += 1
                    ts = datetime.now().strftime("%H%M%S")
                    wall = datetime.now().strftime("%H:%M:%S")
                    ch_dir = self.session_dir / f"{freq_mhz:.4f}MHz_{mode}_IQ"
                    ch_dir.mkdir(parents=True, exist_ok=True)
                    iq_path = ch_dir / f"ep{self._ep_counter:03d}_{ts}_{freq_mhz:.4f}MHz_{iq_sr // 1000}k_cf32.cf32"
                    self._iq_ch_active = True
                    self._iq_ch_samples = 0
                    self._iq_ch_meta = {
                        "ep_id": self._ep_counter,
                        "start_wall": wall,
                        "freq_mhz": round(freq_mhz, 5),
                        "mode": f"{mode}·IQ",
                        "base_mode": mode,
                        "sample_rate": int(iq_sr),
                        "dtype": "complex64",
                        "peak_snr_db": round(snr_db, 1),
                        "path": str(iq_path),
                    }
                    self._enqueue_io(("OPEN", "ch", str(iq_path)))
                    # Write 1s pre-roll if triggered by squelch
                    if self.auto_trigger_enabled and not self.manual_rec_enabled:
                        for old_iq, old_sr, old_f in self._iq_ch_preroll:
                            if old_sr == iq_sr and abs(old_f - freq_mhz) <= 0.015:
                                self._enqueue_io(("WRITE", "ch", old_iq.astype(np.complex64, copy=False).tobytes()))
                                self._iq_ch_samples += len(old_iq)
                else:
                    if snr_db > self._iq_ch_meta["peak_snr_db"]:
                        self._iq_ch_meta["peak_snr_db"] = round(snr_db, 1)

                raw_b = iq_ch.astype(np.complex64, copy=False).tobytes()
                self._enqueue_io(("WRITE", "ch", raw_b))
                self._iq_ch_samples += len(iq_ch)
                self._iq_ch_last_open_t = now
                # Split squelch-triggered IQ clips at 180s to avoid giant files (manual stays continuous)
                if (not self.manual_rec_enabled) and (self._iq_ch_samples / max(iq_sr, 1) >= 180.0):
                    self._close_iq_ch_locked()
            else:
                if self._iq_ch_active:
                    if (not self.auto_trigger_enabled) or (now - self._iq_ch_last_open_t >= self.hang_sec):
                        self._close_iq_ch_locked()
                    else:
                        self._enqueue_io(("WRITE", "ch", iq_ch.astype(np.complex64, copy=False).tobytes()))
                        self._iq_ch_samples += len(iq_ch)
                else:
                    self._iq_ch_preroll.append((iq_ch.copy(), int(iq_sr), float(freq_mhz)))

    def _close_iq_ch_locked(self):
        self._iq_ch_active = False
        meta = dict(self._iq_ch_meta)
        n_samp = self._iq_ch_samples
        self._iq_ch_samples = 0
        sr = max(1, int(meta.get("sample_rate", 48_000)))
        dur_s = round(n_samp / sr, 2)
        p = Path(meta.get("path", ""))
        self._enqueue_io(("CLOSE", "ch", str(p), meta, dur_s, n_samp * 8))

    def push_raw_iq(
        self,
        raw_bytes: bytes,
        center_hz: int,
        sample_rate: int,
        vfo_mhz: float,
        gain_db: float,
        ppm: int,
        squelch_open: bool,
        snr_db: float,
    ):
        """Stream wideband raw RTL-SDR uint8 IQ (.cu8) + metadata when format is IQ_RAW."""
        if self.record_format != "IQ_RAW":
            return
        if not raw_bytes:
            return
        now = time.time()
        should_rec = self.manual_rec_enabled or (self.auto_trigger_enabled and squelch_open)

        with self._lock:
            if should_rec:
                need_new = (not self._iq_raw_active) or (
                    center_hz != self._iq_raw_meta.get("center_hz", 0)
                    or sample_rate != self._iq_raw_meta.get("sample_rate", 0)
                )
                if need_new:
                    if self._iq_raw_active:
                        self._close_iq_raw_locked()
                    self._ep_counter += 1
                    ts = datetime.now().strftime("%H%M%S")
                    wall = datetime.now().strftime("%H:%M:%S")
                    c_mhz = center_hz / 1e6
                    raw_dir = self.session_dir / f"{c_mhz:.3f}MHz_RAW_IQ"
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    iq_path = raw_dir / f"ep{self._ep_counter:03d}_{ts}_{c_mhz:.4f}MHz_{sample_rate // 1000}k_cu8.cu8"
                    self._iq_raw_active = True
                    self._iq_raw_bytes = 0
                    self._iq_raw_meta = {
                        "ep_id": self._ep_counter,
                        "start_wall": wall,
                        "freq_mhz": round(c_mhz, 5),
                        "center_hz": int(center_hz),
                        "vfo_mhz": round(vfo_mhz, 5),
                        "mode": "RAW·IQ",
                        "sample_rate": int(sample_rate),
                        "gain_db": round(gain_db, 1),
                        "ppm": int(ppm),
                        "dtype": "uint8_iq_interleaved",
                        "peak_snr_db": round(snr_db, 1),
                        "path": str(iq_path),
                    }
                    self._enqueue_io(("OPEN", "raw", str(iq_path)))
                    if self.auto_trigger_enabled and not self.manual_rec_enabled:
                        for old_b, old_fc, old_sr in self._iq_raw_preroll:
                            if old_fc == center_hz and old_sr == sample_rate:
                                self._enqueue_io(("WRITE", "raw", old_b))
                                self._iq_raw_bytes += len(old_b)
                else:
                    if snr_db > self._iq_raw_meta["peak_snr_db"]:
                        self._iq_raw_meta["peak_snr_db"] = round(snr_db, 1)

                self._enqueue_io(("WRITE", "raw", raw_bytes))
                self._iq_raw_bytes += len(raw_bytes)
                self._iq_raw_last_open_t = now
            else:
                if self._iq_raw_active:
                    if (not self.auto_trigger_enabled) or (now - self._iq_raw_last_open_t >= self.hang_sec):
                        self._close_iq_raw_locked()
                    else:
                        self._enqueue_io(("WRITE", "raw", raw_bytes))
                        self._iq_raw_bytes += len(raw_bytes)
                else:
                    self._iq_raw_preroll.append((raw_bytes, int(center_hz), int(sample_rate)))

    def _close_iq_raw_locked(self):
        self._iq_raw_active = False
        meta = dict(self._iq_raw_meta)
        n_bytes = self._iq_raw_bytes
        self._iq_raw_bytes = 0
        sr = max(1, int(meta.get("sample_rate", 1_152_000)))
        dur_s = round((n_bytes / 2.0) / sr, 2)
        p = Path(meta.get("path", ""))
        self._enqueue_io(("CLOSE", "raw", str(p), meta, dur_s, n_bytes))

    def _enqueue_io(self, item: tuple):
        try:
            self._io_q.put_nowait(item)
        except queue.Full:
            # Never stall DSP; only drop a WRITE packet if disk stalls
            if item[0] != "WRITE":
                try:
                    self._io_q.put(item, timeout=0.5)
                except Exception:
                    pass

    def _iq_io_worker(self):
        """Dedicated disk streaming thread for lossless .cf32 / .cu8 source-data files."""
        handles: dict[str, object] = {}
        while not self._io_stop.is_set() or not self._io_q.empty():
            try:
                cmd = self._io_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if cmd is None:
                break
            op = cmd[0]
            slot = cmd[1]
            try:
                if op == "OPEN":
                    if slot in handles:
                        try:
                            handles[slot].close()
                        except Exception:
                            pass
                    handles[slot] = open(cmd[2], "wb")
                elif op == "WRITE":
                    fh = handles.get(slot)
                    if fh is not None:
                        fh.write(cmd[2])
                elif op == "CLOSE":
                    fh = handles.pop(slot, None)
                    if fh is not None:
                        fh.flush()
                        fh.close()
                    p = Path(cmd[2])
                    meta, dur_s, n_bytes = cmd[3], float(cmd[4]), int(cmd[5])
                    if dur_s < self.min_clip_sec or n_bytes <= 0:
                        if p.exists():
                            try:
                                p.unlink()
                            except Exception:
                                pass
                        continue
                    meta_out = dict(meta)
                    meta_out["dur_s"] = dur_s
                    meta_out["size_mb"] = round(n_bytes / (1024 * 1024), 2)
                    meta_p = p.with_suffix(".json")
                    meta_p.write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
                    self._record_clip({
                        "ep_id": meta["ep_id"],
                        "time": meta["start_wall"],
                        "freq_mhz": meta["freq_mhz"],
                        "mode": meta["mode"],
                        "snr_db": meta["peak_snr_db"],
                        "dur_s": dur_s,
                        "tag": f"{meta_out['size_mb']:.1f}MB · {meta['dtype']}",
                        "source": "IQ",
                        "wav": "",
                        "iq_file": str(p),
                    })
            except Exception:
                pass
        for fh in handles.values():
            try:
                fh.close()
            except Exception:
                pass

    def _finalize_vfo_locked(self):
        self._vfo_active = False
        if not self._vfo_buf:
            return
        arr = np.concatenate(self._vfo_buf)
        self._vfo_buf = []
        meta = dict(self._vfo_meta)
        dur_s = len(arr) / 48_000.0
        if dur_s < self.min_clip_sec:
            return
        # Numerical non-silent verification!
        pk = float(np.max(np.abs(arr)))
        rms = float(np.sqrt(np.mean(arr ** 2)))
        if pk < 0.008 or rms < 0.001:
            return

        # Downsample 48 kHz -> 16 kHz for speech modes (3x smaller WAV!) or keep 48 kHz for WFM
        if meta["mode"] == "WFM":
            out_sr = 48_000
            out_arr = arr
        else:
            out_sr = 16_000
            out_arr = arr[::3]

        ch_folder = self.session_dir / f"{meta['freq_mhz']:.4f}MHz_{meta['mode']}"
        ch_folder.mkdir(parents=True, exist_ok=True)
        ts = meta["start_wall"].replace(":", "")
        tag_s = f"_{meta['tag']}" if meta.get("tag") else ""
        # Sanitize filename tag
        tag_s = "".join(c for c in tag_s if c.isalnum() or c in "_-")[:24]
        wav_p = ch_folder / f"ep{meta['ep_id']:03d}_{ts}_{meta['freq_mhz']:.4f}MHz_{meta['mode']}{tag_s}.wav"
        pcm16 = np.clip(out_arr * 32000.0, -32767.0, 32767.0).astype(np.int16)
        wavfile.write(wav_p, out_sr, pcm16)

        rec = {
            "ep_id": meta["ep_id"],
            "time": meta["start_wall"],
            "freq_mhz": meta["freq_mhz"],
            "mode": meta["mode"],
            "snr_db": meta["peak_snr_db"],
            "dur_s": round(len(out_arr) / out_sr, 2),
            "tag": meta.get("tag", ""),
            "source": "VFO",
            "wav": str(wav_p),
        }
        self._record_clip(rec)

    def push_wideband_bg(
        self,
        iq: np.ndarray,
        center_hz: int,
        sample_rate: int,
        peaks: list[dict],
        vfo_freq_mhz: float,
        squelch_snr_db: float,
    ):
        """Optional background multi-channel capture for OTHER active signals in visible band."""
        if not self.bg_multi_enabled:
            if self._bg_channels:
                self._flush_all_bg()
            return
        now = time.time()
        center_mhz = center_hz / 1e6
        active_keys = set()

        for pk in peaks:
            fmhz = pk["freq_mhz"]
            # Skip main VFO channel (handled by VFO recorder) & WFM broadcast
            if abs(fmhz - vfo_freq_mhz) <= 0.015 or pk.get("bw_khz", 0) > 40.0:
                continue
            key = int(round(fmhz * 10_000))
            merged = None
            for ok in self._bg_channels:
                if abs(ok - key) <= 150:
                    merged = ok
                    break
            tk = merged if merged is not None else key
            if pk["snr_db"] >= squelch_snr_db:
                active_keys.add(tk)
                if tk in self._bg_channels:
                    ch = self._bg_channels[tk]
                    ch["last_t"] = now
                    ch["peak_snr"] = max(ch["peak_snr"], pk["snr_db"])
                elif len(self._bg_channels) < 3:
                    self._ep_counter += 1
                    chan = StreamingChannelizer(sample_rate, 48_000, fmhz * 1e6 - center_hz)
                    bufs = []
                    for old_iq, old_fc, old_sr in self._bg_preroll:
                        if old_fc == center_hz and old_sr == sample_rate:
                            bufs.append(chan.process(old_iq))
                    self._bg_channels[tk] = {
                        "ep_id": self._ep_counter,
                        "freq_mhz": fmhz,
                        "start_wall": datetime.now().strftime("%H:%M:%S"),
                        "start_t": now,
                        "last_t": now,
                        "peak_snr": pk["snr_db"],
                        "chan": chan,
                        "bufs": bufs,
                        "fc": center_hz,
                        "sr": sample_rate,
                    }

        for k in list(self._bg_channels.keys()):
            ch = self._bg_channels[k]
            if ch["fc"] != center_hz or ch["sr"] != sample_rate:
                self._close_bg(k)
                continue
            ch["bufs"].append(ch["chan"].process(iq))
            if (now - ch["last_t"]) >= self.hang_sec or (now - ch["start_t"]) >= 55.0:
                self._close_bg(k)

        self._bg_preroll.append((iq.copy(), center_hz, sample_rate))

    def _close_bg(self, key: int):
        ch = self._bg_channels.pop(key, None)
        if not ch or not ch["bufs"]:
            return
        iq48 = np.concatenate(ch["bufs"])
        if len(iq48) > 12_000:
            try:
                self._bg_decode_q.put_nowait((iq48[1200:], ch["ep_id"], ch["freq_mhz"], ch["start_wall"], ch["peak_snr"]))
            except queue.Full:
                pass

    def _flush_all_bg(self):
        for k in list(self._bg_channels.keys()):
            self._close_bg(k)

    def _bg_worker(self):
        while not self._bg_stop.is_set():
            try:
                item = self._bg_decode_q.get(timeout=0.3)
            except queue.Empty:
                continue
            if item is None:
                break
            iq48, ep_id, freq_mhz, start_wall, peak_snr = item
            try:
                ts = start_wall.replace(":", "")
                # 1. Try high-precision offline DMR decoder first
                dmr_dir = self.session_dir / f"{freq_mhz:.4f}MHz_DMR"
                dmr_tmp = dmr_dir / f"ep{ep_id:03d}_{ts}_{freq_mhz:.4f}MHz_DMR.wav"
                dmr_dir.mkdir(parents=True, exist_ok=True)
                dres = decode_dmr_episode_offline(iq48, peak_snr, dmr_tmp, f"bg{ep_id}")
                if dres is not None:
                    if dres.get("exported_wav"):
                        # Rename with CC & SRC
                        final_p = dmr_dir / f"ep{ep_id:03d}_{ts}_{freq_mhz:.4f}MHz_CC{dres['cc']}_{dres['src']}.wav"
                        if dmr_tmp.exists():
                            dmr_tmp.replace(final_p)
                        self._record_clip({
                            "ep_id": ep_id, "time": start_wall, "freq_mhz": round(freq_mhz, 5),
                            "mode": "DMR", "snr_db": round(peak_snr, 1), "dur_s": dres["dur_s"],
                            "tag": f"CC{dres['cc']} SRC={dres['src']}", "source": "BG", "wav": str(final_p),
                        })
                    else:
                        if not any(dmr_dir.iterdir()):
                            dmr_dir.rmdir()
                    continue
                if not any(dmr_dir.iterdir()):
                    dmr_dir.rmdir()

                # 2. Try Analog NFM
                taps = signal.firwin(101, 6500.0, fs=48_000).astype(np.float32)
                iq_f = signal.lfilter(taps, 1.0, iq48)[50:]
                disc = np.clip(np.angle(iq_f[1:] * np.conj(iq_f[:-1])) * (48_000.0 / (2 * np.pi)), -7500, 7500).astype(np.float32)
                amp = np.abs(iq_f)
                act = amp > (np.percentile(amp, 95) * 0.30)
                if np.sum(act) < 4000:
                    continue
                env_cv = float(np.std(amp[act]) / (np.mean(amp[act]) + 1e-12))
                tone, ct_snr = detect_ctcss(disc[act[1:]])
                f_a, p_a = signal.welch(disc[act[1:]], fs=48_000, nperseg=min(4096, int(np.sum(act))))
                v_ratio = float(10 * np.log10((np.sum(p_a[(f_a >= 300) & (f_a <= 3000)]) + 1e-12) / (np.sum(p_a[(f_a >= 3500) & (f_a <= 7000)]) + 1e-12)))
                if env_cv < 0.45 and (ct_snr >= 12.0 or v_ratio >= 5.0):
                    sos = signal.butter(4, [300.0, 3000.0], btype="bandpass", fs=48_000, output="sos")
                    aud = signal.sosfilt(sos, disc)
                    b_de, a_de = signal.butter(1, 550.0, btype="lowpass", fs=48_000)
                    aud16 = signal.lfilter(b_de, a_de, aud)[::3]
                    env16 = amp[1::3][: len(aud16)]
                    gate = np.convolve((env16 > np.percentile(env16, 95) * 0.28).astype(np.float32), np.ones(480) / 480.0, mode="same")
                    aud16 = aud16 * gate
                    nz_i = np.where(gate > 0.2)[0]
                    if len(nz_i) > 4800:
                        aud16 = aud16[max(0, int(nz_i[0]) - 2400) : min(len(aud16), int(nz_i[-1]) + 2400)]
                    mx = float(np.percentile(np.abs(aud16), 99.5)) + 1e-6
                    aud16 = np.clip(aud16 / mx * 0.85, -0.98, 0.98)
                    nfm_dir = self.session_dir / f"{freq_mhz:.4f}MHz_NFM"
                    nfm_dir.mkdir(parents=True, exist_ok=True)
                    wav_p = nfm_dir / f"ep{ep_id:03d}_{ts}_{freq_mhz:.4f}MHz_NFM.wav"
                    wavfile.write(wav_p, 16_000, (aud16 * 32767.0).astype(np.int16))
                    ct_tag = f"CTCSS {tone:.1f}Hz" if ct_snr >= 12.0 else ""
                    self._record_clip({
                        "ep_id": ep_id, "time": start_wall, "freq_mhz": round(freq_mhz, 5),
                        "mode": "NFM", "snr_db": round(peak_snr, 1), "dur_s": round(len(aud16) / 16_000.0, 2),
                        "tag": ct_tag, "source": "BG", "wav": str(wav_p),
                    })
            except Exception:
                pass

    def _record_clip(self, rec: dict):
        self.clips.append(rec)
        try:
            self.log_path.write_text(json.dumps(self.clips, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        if self.on_clip_saved is not None:
            self.on_clip_saved(rec)

    def merge_channel_conversations(self) -> list[Path]:
        """Merge all individual clips inside each channel folder into continuous _连续对话_ WAVs."""
        self.flush_vfo()
        self._flush_all_bg()
        out_files = []
        for ch_dir in sorted(self.session_dir.iterdir()):
            if not ch_dir.is_dir():
                continue
            wavs = sorted(p for p in ch_dir.glob("*.wav") if not p.name.startswith("_连续对话_"))
            if len(wavs) < 2:
                continue
            frames = []
            sr0, ch0, sw0 = None, None, None
            for p in wavs:
                try:
                    with wave.open(str(p), "rb") as w:
                        sr, ch, sw, nf = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
                        raw = w.readframes(nf)
                    if sr0 is None:
                        sr0, ch0, sw0 = sr, ch, sw
                    if (sr, ch, sw) != (sr0, ch0, sw0):
                        continue
                    frames.append(raw)
                    frames.append(b"\x00" * (int(sr0 * 0.6) * ch0 * sw0))
                except Exception:
                    continue
            if frames:
                out_p = ch_dir / f"_连续对话_{ch_dir.name}_{len(wavs)}段.wav"
                with wave.open(str(out_p), "wb") as wo:
                    wo.setnchannels(ch0)
                    wo.setsampwidth(sw0)
                    wo.setframerate(sr0)
                    wo.writeframes(b"".join(frames[:-1]))
                out_files.append(out_p)
        return out_files

    @staticmethod
    def _read_wav_float32(path: Path) -> tuple[int, np.ndarray]:
        """Read a WAV file into (sample_rate, float32 array shaped (n_samples, n_channels) in [-1, 1])."""
        sr, data = wavfile.read(str(path))
        arr = np.asarray(data)
        if arr.dtype == np.uint8:
            f = (arr.astype(np.float32) - 128.0) / 128.0
        elif arr.dtype == np.int16:
            f = arr.astype(np.float32) / 32768.0
        elif arr.dtype == np.int32:
            f = arr.astype(np.float32) / 2147483648.0
        else:
            f = arr.astype(np.float32)
            mx = float(np.max(np.abs(f))) if f.size else 1.0
            if mx > 1.0:
                f = f / mx
        if f.ndim == 1:
            f = f[:, np.newaxis]
        return int(sr), np.clip(f, -1.0, 1.0)

    def merge_selected_files(
        self,
        entries: list[dict],
        gap_sec: float = 0.4,
    ) -> dict:
        """Merge user-selected recorded files (WAV audio and/or homogeneous IQ source data).

        Each entry in `entries` (ordered chronologically oldest -> newest) may contain:
          {"path": str|Path, "freq_mhz": float (opt), "mode": str (opt)}
        Returns a summary dict:
          {"outputs": [dict, ...], "skipped": [str, ...], "error": str}
        """
        self.flush_vfo()
        self._flush_all_bg()

        wav_entries: list[tuple[Path, dict]] = []
        iq_groups: dict[str, list[tuple[Path, dict]]] = {".cf32": [], ".cu8": []}
        skipped: list[str] = []

        for ent in entries:
            raw_p = ent.get("path", "")
            if not raw_p:
                continue
            p = Path(raw_p)
            if not p.exists() or not p.is_file():
                skipped.append(f"{p.name}（文件不存在）")
                continue
            ext = p.suffix.lower()
            if ext == ".wav":
                wav_entries.append((p, ent))
            elif ext in iq_groups:
                iq_groups[ext].append((p, ent))
            else:
                skipped.append(f"{p.name}（不支持的格式 {ext}）")

        total_valid = len(wav_entries) + sum(len(v) for v in iq_groups.values())
        if total_valid < 2:
            return {"outputs": [], "skipped": skipped, "error": "有效文件不足 2 个，无法合并。"}

        out_dir = self.session_dir / "_合并文件"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        outputs: list[dict] = []

        # 1. Merge WAV audio clips (auto-align sample rate & channel count)
        if len(wav_entries) >= 2:
            loaded: list[tuple[Path, dict, int, np.ndarray]] = []
            for p, ent in wav_entries:
                try:
                    sr, data = self._read_wav_float32(p)
                    if len(data) > 0:
                        loaded.append((p, ent, sr, data))
                    else:
                        skipped.append(f"{p.name}（空音频）")
                except Exception as exc:
                    skipped.append(f"{p.name}（读取失败: {exc}）")

            if len(loaded) >= 2:
                target_sr = max(item[2] for item in loaded)
                target_ch = max(item[3].shape[1] for item in loaded)
                gap_len = max(0, int(round(target_sr * max(0.0, gap_sec))))
                gap_arr = np.zeros((gap_len, target_ch), dtype=np.float32)

                chunks: list[np.ndarray] = []
                freqs: list[float] = []
                for idx, (p, ent, sr, data) in enumerate(loaded):
                    if ent.get("freq_mhz"):
                        freqs.append(float(ent["freq_mhz"]))
                    cur = data
                    if cur.shape[1] == 1 and target_ch == 2:
                        cur = np.repeat(cur, 2, axis=1)
                    elif cur.shape[1] > target_ch:
                        cur = cur[:, :target_ch]
                    if sr != target_sr:
                        g = int(np.gcd(target_sr, sr))
                        up, down = target_sr // g, sr // g
                        cur = signal.resample_poly(cur, up, down, axis=0).astype(np.float32, copy=False)
                    chunks.append(cur)
                    if idx < len(loaded) - 1 and gap_len > 0:
                        chunks.append(gap_arr)

                merged = np.concatenate(chunks, axis=0)
                pcm16 = np.clip(merged * 32767.0, -32767.0, 32767.0).astype(np.int16)
                if target_ch == 1:
                    pcm16 = pcm16[:, 0]

                out_dir.mkdir(parents=True, exist_ok=True)
                unique_f = {round(f, 3) for f in freqs}
                f_tag = f"_{next(iter(unique_f)):.4f}MHz" if len(unique_f) == 1 else ""
                out_p = out_dir / f"merged_{ts}_{len(loaded)}段{f_tag}.wav"
                wavfile.write(out_p, target_sr, pcm16)
                dur_s = round(len(merged) / float(target_sr), 2)
                rep_freq = freqs[0] if len(unique_f) == 1 else (freqs[0] if freqs else 0.0)
                rec = {
                    "ep_id": 0,
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "freq_mhz": round(rep_freq, 5),
                    "mode": "合并WAV",
                    "snr_db": 0.0,
                    "dur_s": dur_s,
                    "tag": f"合并 {len(loaded)} 段 ({target_sr // 1000}kHz)",
                    "source": "MERGE",
                    "wav": str(out_p),
                    "iq_file": "",
                }
                self.clips.append(rec)
                outputs.append({
                    "path": out_p,
                    "kind": "WAV",
                    "count": len(loaded),
                    "dur_s": dur_s,
                    "sr": target_sr,
                    "rec": rec,
                })
        elif len(wav_entries) == 1:
            skipped.append(f"{wav_entries[0][0].name}（仅选中 1 个 WAV，需至少 2 个同类型文件）")

        # 2. Merge homogeneous IQ source-data files (.cf32 or .cu8) by streaming raw bytes
        for ext, items in iq_groups.items():
            if len(items) == 1:
                skipped.append(f"{items[0][0].name}（仅选中 1 个 {ext}，需至少 2 个同类型文件）")
                continue
            if len(items) < 2:
                continue

            # Check optional sidecar JSON sample_rate compatibility
            metas: list[dict] = []
            for p, _ in items:
                jp = p.with_suffix(".json")
                if jp.exists():
                    try:
                        metas.append(json.loads(jp.read_text(encoding="utf-8")))
                    except Exception:
                        metas.append({})
                else:
                    metas.append({})

            srs = {int(m["sample_rate"]) for m in metas if m.get("sample_rate")}
            if len(srs) > 1:
                skipped.append(f"{ext} 源数据采样率不一致 ({sorted(srs)} Hz)，已跳过合并")
                continue

            sr = next(iter(srs)) if srs else (48_000 if ext == ".cf32" else 1_152_000)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_p = out_dir / f"merged_{ts}_{len(items)}段_{sr // 1000}k{ext}"
            total_bytes = 0
            try:
                with out_p.open("wb") as fout:
                    for p, _ in items:
                        with p.open("rb") as fin:
                            while True:
                                buf = fin.read(1024 * 1024)
                                if not buf:
                                    break
                                fout.write(buf)
                                total_bytes += len(buf)
            except Exception as exc:
                skipped.append(f"{ext} 合并写入失败: {exc}")
                continue

            bytes_per_sample = 8 if ext == ".cf32" else 2
            dur_s = round((total_bytes / float(bytes_per_sample)) / max(sr, 1), 2)
            size_mb = round(total_bytes / (1024 * 1024), 2)
            rep_freq = float(items[0][1].get("freq_mhz") or metas[0].get("freq_mhz") or 0.0)
            meta_out = {
                "merged_at": datetime.now().isoformat(timespec="seconds"),
                "dtype": "complex64" if ext == ".cf32" else "uint8_iq_interleaved",
                "sample_rate": sr,
                "freq_mhz": round(rep_freq, 5),
                "dur_s": dur_s,
                "size_mb": size_mb,
                "sources": [str(p) for p, _ in items],
            }
            out_p.with_suffix(".json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
            rec = {
                "ep_id": 0,
                "time": datetime.now().strftime("%H:%M:%S"),
                "freq_mhz": round(rep_freq, 5),
                "mode": "合并IQ",
                "snr_db": 0.0,
                "dur_s": dur_s,
                "tag": f"合并 {len(items)} 段 · {size_mb:.1f}MB",
                "source": "MERGE",
                "wav": "",
                "iq_file": str(out_p),
            }
            self.clips.append(rec)
            outputs.append({
                "path": out_p,
                "kind": ext.upper().lstrip("."),
                "count": len(items),
                "dur_s": dur_s,
                "sr": sr,
                "rec": rec,
            })

        if outputs:
            try:
                self.log_path.write_text(json.dumps(self.clips, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass
            return {"outputs": outputs, "skipped": skipped, "error": ""}

        err_msg = "未找到至少 2 个可合并的同类型文件。"
        if skipped:
            err_msg += "\n" + "\n".join(f"• {s}" for s in skipped)
        return {"outputs": [], "skipped": skipped, "error": err_msg}

    def stop(self):
        self.flush_vfo()
        self._flush_all_bg()
        self._io_stop.set()
        try:
            self._io_q.put_nowait(None)
        except Exception:
            pass
        self._io_thread.join(timeout=2.0)
        self._bg_stop.set()
        try:
            self._bg_decode_q.put_nowait(None)
        except Exception:
            pass
        self._bg_thread.join(timeout=2.0)

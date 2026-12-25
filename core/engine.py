# -*- coding: utf-8 -*-
"""Headless OmniSDR central coordinator tying together SDR, DSP, AMR, Demods, Scanner, Audio, and Recorder."""

import queue
import threading
import time
from collections import deque

import numpy as np

from .activity_heatmap import ActivityHeatmapTracker
from .adsb_decoder import AdsbDecoder
from .amr_classifier import AutoModulationClassifier
from .audio_dsp import AudioClarityFilter, IfNoiseBlanker
from .audio_out import WaveOutPlayer
from .bandplan import describe_freq_band
from .demod_analog import AmDemod, CwDemod, NfmDemod, SsbDemod, WfmDemod
from .demod_dmr import LiveDmrDecoder
from .dsp_pipeline import StreamingChannelizer, compute_psd_db, detect_band_peaks
from .iq_file_source import IqFileSource
from .recorder import TriggeredRecorder
from .sdr_device import SUPPORTED_RATES, RtlSdrController
from .scanner import ScannerController


DEFAULT_MODE_BW_HZ = {
    "WFM": 170_000.0,
    "NFM": 13_000.0,
    "AM": 10_000.0,
    "USB": 2_800.0,
    "LSB": 2_800.0,
    "CW": 800.0,
    "DMR": 12_500.0,
}


class OmniSdrEngine:
    """Thread-safe real-time SDR receiver engine decoupled from Qt UI."""

    def __init__(self):
        self.sdr = RtlSdrController()
        self.iq_file = IqFileSource()
        self.source_type = "RTLSDR"  # "RTLSDR" | "FILE"
        self.audio = WaveOutPlayer(sample_rate=48_000)
        self.amr = AutoModulationClassifier(history_len=3)
        self.scanner = ScannerController()
        self.heatmap = ActivityHeatmapTracker()
        self.adsb = AdsbDecoder()
        self.recorder = TriggeredRecorder(on_clip_saved=self._on_clip_saved)

        self.wfm = WfmDemod(iq_sr=192_000)
        self.nfm = NfmDemod(bw_hz=6500.0)
        self.am = AmDemod(bw_hz=5000.0)
        self.usb = SsbDemod(sideband="USB", bw_hz=2800.0)
        self.lsb = SsbDemod(sideband="LSB", bw_hz=2800.0)
        self.cw = CwDemod(bw_hz=400.0, bfo_hz=700.0)
        self.dmr = LiveDmrDecoder(on_audio_48k=self._on_dmr_live_audio)
        self.if_nb = IfNoiseBlanker(enabled=False)
        self.audio_filter = AudioClarityFilter()

        # Receiver state
        self.center_mhz = 439.000
        self.vfo_mhz = 438.825
        self.sample_rate = 1_152_000
        self.gain_db = 32.8
        self.ppm = 14
        self.mode_req = "AUTO"       # AUTO | WFM | NFM | AM | CW | DMR
        self.active_mode = "NFM"     # Actual running demodulator
        self.squelch_snr_db = 8.5    # Relative to current band noise floor
        self.ignore_spurs = True

        self._raw_q: queue.Queue = queue.Queue(maxsize=48)
        self._dsp_thread: threading.Thread | None = None
        self._running = False
        self._cfg_lock = threading.Lock()
        self._snap_lock = threading.Lock()
        self._clip_events: deque = deque(maxlen=200)

        self._chan_nb: StreamingChannelizer | None = None
        self._chan_wb: StreamingChannelizer | None = None
        self._need_reset_filters = False
        self._amr_buf = np.zeros(0, dtype=np.complex64)
        self._last_vfo_snr = 0.0
        self._last_vfo_squelch = False
        self._clip_pct = 0.0

        self._snapshot = {
            "running": False,
            "freqs_mhz": np.linspace(438.4, 439.6, 512, dtype=np.float32),
            "psd_db": np.full(512, -70.0, dtype=np.float32),
            "floor_db": -65.0,
            "rms_db": -35.0,
            "vfo_mhz": self.vfo_mhz,
            "center_mhz": self.center_mhz,
            "sample_rate": self.sample_rate,
            "vfo_snr_db": 0.0,
            "vfo_bw_hz": 13_000.0,
            "band_name": describe_freq_band(self.vfo_mhz),
            "squelch_open": False,
            "active_mode": self.active_mode,
            "amr_info": self.amr.last_info,
            "peaks": [],
            "ctcss_hz": 0.0,
            "wfm_pilot": False,
            "rds_info": self.wfm.rds.get_info(),
            "dmr_telem": self.dmr.get_telemetry(),
            "scanner_status": self.scanner.status_text,
            "q_drop": 0,
            "clip_pct": 0.0,
            "vfo_recording": False,
            "wf_seq": 0,
            "source_type": "RTLSDR",
            "file_progress": (0.0, 0.0, 0.0),
        }

    @property
    def is_running(self) -> bool:
        return self._running

    def _on_clip_saved(self, rec: dict):
        self._clip_events.append(rec)

    def pop_new_clips(self) -> list[dict]:
        out = []
        while self._clip_events:
            out.append(self._clip_events.popleft())
        return out

    def _on_dmr_live_audio(self, aud48: np.ndarray):
        """Callback invoked from LiveDmrDecoder UDP thread when dsd-fme synthesizes clear DMR speech."""
        if not self._running or self.active_mode != "DMR":
            return
        self.audio.write_float(aud48)
        telem = self.dmr.get_telemetry()
        tag = f"CC{telem['cc']}_{telem['src']}" if telem["cc"] >= 0 else "DMR"
        self.recorder.push_vfo_audio(aud48, True, self.vfo_mhz, "DMR", self._last_vfo_snr, extra_tag=tag)

    def start(self, center_mhz: float, vfo_mhz: float, sample_rate: int, gain_db: float, ppm: int) -> tuple[bool, str]:
        if self._running:
            return True, "已在运行中"
        self.center_mhz = float(center_mhz)
        self.vfo_mhz = float(vfo_mhz)
        self.sample_rate = int(sample_rate)
        self.gain_db = float(gain_db)
        self.ppm = int(ppm)

        self._rebuild_channelizers()
        self.amr.reset(self.vfo_mhz)
        if self.mode_req == "AUTO":
            self.active_mode = self.amr.current_mode
        else:
            self.active_mode = self.mode_req

        # Start audio (dsd-fme launches asynchronously on demand when DMR activates -> zero startup stall!)
        self.audio.start()
        if self.active_mode == "DMR" and self.dmr.is_available:
            self.dmr.ensure_started_async()

        # Drain old queue
        while not self._raw_q.empty():
            try:
                self._raw_q.get_nowait()
            except queue.Empty:
                break

        def _on_raw(data: bytes, fc_hz: int, sr: int):
            try:
                self._raw_q.put_nowait((data, fc_hz, sr, False))
            except queue.Full:
                self.sdr.q_drop += 1

        self.source_type = "RTLSDR"
        ok = self.sdr.start(int(round(self.center_mhz * 1e6)), self.sample_rate, self.gain_db, self.ppm, _on_raw)
        if not ok:
            self.audio.stop()
            self.dmr.stop()
            return False, self.sdr.last_error or "启动 RTL-SDR 失败"

        self._running = True
        self._dsp_thread = threading.Thread(target=self._dsp_loop, name="OmniDspLoop", daemon=True)
        self._dsp_thread.start()
        return True, f"已启动 ({self.sdr.device_name}, {self.sample_rate/1e6:.3f} MS/s)"

    def start_iq_file(self, path) -> tuple[bool, str, dict]:
        """Start offline IQ file playback (.cu8 / .cf32) through the full live DSP pipeline."""
        if self._running:
            self.stop()

        def _on_file_chunk(data, fc_hz: int, sr: int, is_c64: bool):
            try:
                self._raw_q.put_nowait((data, fc_hz, sr, is_c64))
            except queue.Full:
                pass

        # Drain old queue
        while not self._raw_q.empty():
            try:
                self._raw_q.get_nowait()
            except queue.Empty:
                break

        ok, info = self.iq_file.start(path, _on_file_chunk)
        if not ok:
            return False, self.iq_file.last_error or "打开 IQ 文件失败", info

        self.source_type = "FILE"
        self.center_mhz = float(info["center_mhz"])
        self.vfo_mhz = float(info["vfo_mhz"])
        self.sample_rate = int(info["sample_rate"])
        self._rebuild_channelizers()
        self.amr.reset(self.vfo_mhz)
        if self.mode_req == "AUTO":
            self.active_mode = self.amr.current_mode
        else:
            self.active_mode = self.mode_req

        self.audio.start()
        if self.active_mode == "DMR" and self.dmr.is_available:
            self.dmr.ensure_started_async()

        self._running = True
        self._dsp_thread = threading.Thread(target=self._dsp_loop, name="OmniDspLoop", daemon=True)
        self._dsp_thread.start()
        sr_str = f"{self.sample_rate / 1e6:.3f} MS/s" if self.sample_rate >= 1_000_000 else f"{self.sample_rate / 1000.0:.1f} kS/s"
        return True, f"正在回放 IQ: {info['path'].name} ({sr_str} · {info['dur_s']:.1f}s)", info

    def stop(self):
        if not self._running:
            self.iq_file.stop()
            return
        self._running = False
        self.sdr.stop()
        self.iq_file.stop()
        try:
            self._raw_q.put_nowait(None)
        except Exception:
            pass
        if self._dsp_thread:
            self._dsp_thread.join(timeout=2.0)
            self._dsp_thread = None
        self.recorder.flush_vfo()
        self.dmr.stop()
        self.audio.stop()
        with self._snap_lock:
            self._snapshot["running"] = False

    def shutdown(self):
        self.stop()
        self.recorder.stop()

    def _rebuild_channelizers(self):
        off_hz = (self.vfo_mhz - self.center_mhz) * 1e6
        self._chan_nb = StreamingChannelizer(self.sample_rate, 48_000, off_hz)
        self._chan_wb = StreamingChannelizer(self.sample_rate, 240_000, off_hz)
        self.wfm.reset(iq_sr=self._chan_wb.actual_out_sr)
        self.nfm.reset()
        self.am.reset()
        self.usb.reset()
        self.lsb.reset()
        self.cw.reset()
        self.dmr.reset_dsp()
        self.if_nb.reset()
        self.audio_filter.reset()
        self._amr_buf = np.zeros(0, dtype=np.complex64)

    def tune_vfo(self, vfo_mhz: float, recenter_if_outside: bool = True):
        """Tune listening VFO; auto-recenters hardware if target lies outside usable span."""
        vfo_mhz = float(max(24.0, min(1764.0, vfo_mhz)))
        with self._cfg_lock:
            if self.source_type == "FILE" and self._running:
                half_file = (self.sample_rate * 0.48) / 1e6
                vfo_mhz = float(max(self.center_mhz - half_file, min(self.center_mhz + half_file, vfo_mhz)))
            else:
                half_usable = (self.sample_rate * 0.40) / 1e6
                if recenter_if_outside and (abs(vfo_mhz - self.center_mhz) > half_usable or abs(vfo_mhz - self.center_mhz) < 0.004):
                    new_center = vfo_mhz + (0.055 if self.sample_rate < 1_000_000 else 0.12)
                    self.center_mhz = round(new_center, 4)
                    self.sdr.set_center_freq(int(round(self.center_mhz * 1e6)))
            self.vfo_mhz = vfo_mhz
            off_hz = (self.vfo_mhz - self.center_mhz) * 1e6
            if self._chan_nb:
                self._chan_nb.retune(off_hz)
            if self._chan_wb:
                self._chan_wb.retune(off_hz)
            self._need_reset_filters = True
            if self.mode_req == "AUTO":
                self.amr.reset(vfo_mhz)
                self.active_mode = self.amr.current_mode

    def set_center_freq(self, center_mhz: float):
        center_mhz = float(max(24.0, min(1764.0, center_mhz)))
        with self._cfg_lock:
            self.center_mhz = center_mhz
            self.sdr.set_center_freq(int(round(center_mhz * 1e6)))
            half_usable = (self.sample_rate * 0.42) / 1e6
            if abs(self.vfo_mhz - center_mhz) > half_usable:
                self.vfo_mhz = round(center_mhz - 0.055, 4)
            off_hz = (self.vfo_mhz - self.center_mhz) * 1e6
            if self._chan_nb:
                self._chan_nb.retune(off_hz)
            if self._chan_wb:
                self._chan_wb.retune(off_hz)

    def set_mode(self, mode: str):
        mode = mode.upper()
        with self._cfg_lock:
            self.mode_req = mode
            if mode == "AUTO":
                self.amr.reset(self.vfo_mhz)
                self.active_mode = self.amr.current_mode
            else:
                self.active_mode = mode
            act = self.active_mode
            self.audio.flush()
        if act == "DMR" and self._running:
            self.dmr.reset_dsp()
            self.dmr.ensure_started_async()

    def set_gain(self, gain_db: float, auto: bool = False):
        self.gain_db = float(gain_db)
        self.sdr.set_gain(gain_db, auto=auto)

    def set_ppm(self, ppm: int):
        self.ppm = int(ppm)
        self.sdr.set_ppm(ppm)

    def set_volume(self, vol_0_1: float):
        self.audio.volume = float(max(0.0, min(1.5, vol_0_1)))

    def set_mute(self, muted: bool):
        self.audio.muted = bool(muted)

    def set_cw_bfo(self, bfo_hz: float):
        self.cw.bfo_hz = float(bfo_hz)

    def set_audio_device(self, device_id: int) -> bool:
        return self.audio.set_device(device_id)

    def set_deemp_mode(self, mode: str):
        m = mode if mode in ("50us", "75us", "OFF") else "50us"
        self.wfm.set_deemp(m)
        self.nfm.deemp_enabled = (m != "OFF")

    def set_audio_filters(self, hp: bool, lp: bool, dnr_level: int, if_nb: bool):
        self.audio_filter.hp_enabled = bool(hp)
        self.audio_filter.lp_enabled = bool(lp)
        self.audio_filter.dnr_level = int(max(0, min(3, dnr_level)))
        self.if_nb.enabled = bool(if_nb)

    def get_current_bandwidth_hz(self, mode: str | None = None) -> float:
        """Return total RF reception passband width (Hz) for the given or active mode."""
        m = (mode or self.active_mode).upper()
        if m == "WFM":
            return float(self.wfm.bw_hz * 2.0)
        if m == "NFM":
            return float(self.nfm.bw_hz * 2.0)
        if m == "DMR":
            return 12_500.0
        if m == "AM":
            return float(self.am.bw_hz * 2.0)
        if m == "USB":
            return float(self.usb.bw_hz)
        if m == "LSB":
            return float(self.lsb.bw_hz)
        if m == "CW":
            return float(self.cw.bw_hz * 2.0)
        return 12_500.0

    def set_current_bandwidth_hz(self, total_bw_hz: float):
        """Adjust active demodulator's total RF bandwidth (Hz)."""
        m = self.active_mode.upper()
        half = float(total_bw_hz) * 0.5
        if m == "WFM":
            self.wfm.set_bw(half)
        elif m == "NFM":
            self.nfm.set_bw(half)
        elif m == "AM":
            self.am.set_bw(half)
        elif m == "USB":
            self.usb.set_bw(float(total_bw_hz))
        elif m == "LSB":
            self.lsb.set_bw(float(total_bw_hz))
        elif m == "CW":
            self.cw.set_bw(half)

    def reset_current_bandwidth_hz(self, mode: str | None = None) -> float:
        """Restore active (or specified) mode's demodulation bandwidth to its default value."""
        m = (mode or self.active_mode).upper()
        default_bw = DEFAULT_MODE_BW_HZ.get(m, 12_500.0)
        half = default_bw * 0.5
        if m == "WFM":
            self.wfm.set_bw(half)
        elif m == "NFM":
            self.nfm.set_bw(half)
        elif m == "AM":
            self.am.set_bw(half)
        elif m == "USB":
            self.usb.set_bw(default_bw)
        elif m == "LSB":
            self.lsb.set_bw(default_bw)
        elif m == "CW":
            self.cw.set_bw(half)
        return float(self.get_current_bandwidth_hz(m))

    def get_ui_snapshot(self) -> dict:
        with self._snap_lock:
            return dict(self._snapshot)

    def _dsp_loop(self):
        if self.sample_rate in SUPPORTED_RATES:
            nfft = SUPPORTED_RATES[self.sample_rate]["nfft"]
        elif self.sample_rate >= 1_800_000:
            nfft = 4096
        elif self.sample_rate >= 600_000:
            nfft = 2048
        elif self.sample_rate >= 150_000:
            nfft = 1024
        else:
            nfft = 512
        win = np.hanning(nfft).astype(np.float32)
        cg_sq = float(np.sum(win) ** 2)
        wf_seq = 0
        last_amr_t = 0.0

        while self._running:
            try:
                item = self._raw_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            raw_payload, fc_hz, sr, is_c64 = item
            if is_c64:
                iq = np.asarray(raw_payload, dtype=np.complex64)
                if len(iq) < 64:
                    continue
                clip_p = float(np.mean((np.abs(iq.real[::4]) >= 0.99) | (np.abs(iq.imag[::4]) >= 0.99)) * 100.0)
                raw_bytes = b""
                iq = iq - np.mean(iq)
            else:
                raw_bytes = raw_payload
                raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
                n_u8 = len(raw_u8) & ~1
                if n_u8 < 128:
                    continue
                if n_u8 != len(raw_u8):
                    raw_u8 = raw_u8[:n_u8]
                sub_u8 = raw_u8[::4]
                clip_p = float(np.count_nonzero((sub_u8 == 0) | (sub_u8 == 255)) * (100.0 / len(sub_u8)))
                # Zero-complex128 direct interleaved float32 -> complex64 view + in-place DC removal
                iq_f = raw_u8.astype(np.float32)
                iq_f -= np.float32(127.5)
                iq_f *= np.float32(1.0 / 127.5)
                iq = iq_f.view(np.complex64)
                iq -= np.mean(iq)

            # 0. Optional 1090 MHz ADS-B Mode-S burst demodulator (0 ms when disabled!)
            if self.adsb.enabled:
                self.adsb.process_iq(iq, sr, fc_hz)

            # 1. Wideband PSD & peak detection
            center_mhz = fc_hz / 1e6
            row_db, floor_db, rms_db = compute_psd_db(iq, nfft, win, cg_sq)
            freqs_mhz = (fc_hz + np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / sr))) / 1e6
            peaks = detect_band_peaks(
                row_db, floor_db, freqs_mhz, center_mhz, sr,
                min_snr_db=max(6.5, self.squelch_snr_db - 0.5),
                ignore_spurs=self.ignore_spurs,
            )

            with self._cfg_lock:
                vfo_mhz = self.vfo_mhz
                mode_req = self.mode_req
                act_mode = self.active_mode
                chan_nb = self._chan_nb
                chan_wb = self._chan_wb
                do_reset = self._need_reset_filters
                self._need_reset_filters = False

            if do_reset:
                if chan_nb:
                    chan_nb.reset_filters()
                if chan_wb:
                    chan_wb.reset_filters()
                self.wfm.reset()
                self.nfm.reset()
                self.am.reset()
                self.usb.reset()
                self.lsb.reset()
                self.cw.reset()
                self.dmr.reset_dsp()
                self.if_nb.reset()
                self.audio_filter.reset()
                self._amr_buf = np.zeros(0, dtype=np.complex64)

            # Measure VFO peak SNR inside active channel span — lock-free!
            span_mhz = max(0.008, min(0.085, (self.get_current_bandwidth_hz(act_mode) * 0.42) / 1e6))
            vm = np.abs(freqs_mhz - vfo_mhz) <= span_mhz
            vfo_snr = float(np.max(row_db[vm]) - floor_db) if np.any(vm) else 0.0
            vfo_bw_khz = None
            for pk in peaks:
                if abs(pk["freq_mhz"] - vfo_mhz) <= 0.05:
                    vfo_bw_khz = pk["bw_khz"]
                    break

            squelch_open = (act_mode == "WFM" and vfo_snr >= 4.0) or (vfo_snr >= self.squelch_snr_db)
            self._last_vfo_snr = vfo_snr
            self._last_vfo_squelch = squelch_open

            # 2. Channelize VFO (lock-free -> GUI clicks never contend with DSP!)
            iq48 = chan_nb.process(iq) if chan_nb else np.zeros(0, dtype=np.complex64)
            need_wb = (act_mode == "WFM") or (mode_req == "WFM") or (act_mode == "NFM" and self.nfm.needs_wideband)
            iq_wb = chan_wb.process(iq) if (chan_wb and need_wb) else np.zeros(0, dtype=np.complex64)

            # 3. Automatic Modulation Recognition (every ~220 ms when mode_req == AUTO)
            now = time.time()
            # Update real-time active-frequency heatmap statistics (< 0.1 ms)
            if len(freqs_mhz) > 1:
                self.heatmap.update(
                    now=now,
                    f_lo_mhz=float(freqs_mhz[0]),
                    f_hi_mhz=float(freqs_mhz[-1]),
                    peaks=peaks,
                    min_snr_db=max(6.5, self.squelch_snr_db - 0.5),
                    vfo_mhz=vfo_mhz,
                    active_mode=act_mode,
                    is_blacklisted=self.scanner.is_blacklisted,
                )
            if mode_req == "AUTO":
                # Freeze AMR while dsd-fme holds active DMR sync (zero mid-call chatter + zero AMR GIL cost)
                dmr_locked = (act_mode == "DMR") and self.dmr.get_telemetry()["sync"]
                if dmr_locked:
                    last_amr_t = now
                else:
                    if len(iq48) > 0:
                        self._amr_buf = np.concatenate([self._amr_buf, iq48])
                        if len(self._amr_buf) > 19_200:
                            self._amr_buf = self._amr_buf[-19_200:]
                    if (now - last_amr_t) >= 0.25 and len(self._amr_buf) >= 7200:
                        last_amr_t = now
                        info = self.amr.classify(self._amr_buf, vfo_mhz, wideband_bw_khz=vfo_bw_khz, snr_db=vfo_snr)
                        new_m = info["mode"]
                        if new_m != act_mode:
                            with self._cfg_lock:
                                if self.mode_req == "AUTO":
                                    self.active_mode = new_m
                                    act_mode = new_m
                            self.audio.flush()
                            if new_m == "DMR":
                                self.dmr.reset_dsp()
                                self.dmr.ensure_started_async()

            # 4. Optional IF Noise Blanker + Active Demodulator + Audio Clarity Filter -> live audio & recorder
            iq48_demod = self.if_nb.process(iq48) if (act_mode != "DMR" and self.if_nb.enabled) else iq48
            iq_wb_demod = self.if_nb.process(iq_wb) if (len(iq_wb) > 0 and self.if_nb.enabled) else iq_wb

            if act_mode == "WFM":
                aud = self.wfm.process(iq_wb_demod)
                aud = self.audio_filter.process(aud, mode="WFM")
                self.audio.write_float(aud)
                rds_i = self.wfm.rds.get_info()
                wfm_tag = f"RDS_{rds_i['ps']}" if rds_i["ps"] else ("Stereo" if self.wfm.pilot_detected else "Mono")
                self.recorder.push_vfo_audio(aud, squelch_open, vfo_mhz, "WFM", vfo_snr, extra_tag=wfm_tag)
            elif act_mode == "NFM":
                if self.nfm.needs_wideband and chan_wb is not None and len(iq_wb_demod) > 0:
                    aud = self.nfm.process_wb(iq_wb_demod, chan_wb.actual_out_sr, squelch_open)
                else:
                    aud = self.nfm.process(iq48_demod, squelch_open)
                aud = self.audio_filter.process(aud, mode="NFM")
                self.audio.write_float(aud)
                ct_tag = f"CTCSS{self.nfm.ctcss_hz:.0f}" if self.nfm.ctcss_hz > 0 else ""
                self.recorder.push_vfo_audio(aud, squelch_open, vfo_mhz, "NFM", vfo_snr, extra_tag=ct_tag)
            elif act_mode == "AM":
                aud = self.am.process(iq48_demod, squelch_open)
                aud = self.audio_filter.process(aud, mode="AM")
                self.audio.write_float(aud)
                self.recorder.push_vfo_audio(aud, squelch_open, vfo_mhz, "AM", vfo_snr)
            elif act_mode == "USB":
                # SSB is commonly monitored without hard squelch gate unless threshold is raised
                aud = self.usb.process(iq48_demod, squelch_open=True)
                aud = self.audio_filter.process(aud, mode="USB")
                self.audio.write_float(aud)
                self.recorder.push_vfo_audio(aud, squelch_open, vfo_mhz, "USB", vfo_snr)
            elif act_mode == "LSB":
                aud = self.lsb.process(iq48_demod, squelch_open=True)
                aud = self.audio_filter.process(aud, mode="LSB")
                self.audio.write_float(aud)
                self.recorder.push_vfo_audio(aud, squelch_open, vfo_mhz, "LSB", vfo_snr)
            elif act_mode == "CW":
                aud = self.cw.process(iq48_demod, squelch_open)
                aud = self.audio_filter.process(aud, mode="CW")
                self.audio.write_float(aud)
                self.recorder.push_vfo_audio(aud, squelch_open, vfo_mhz, "CW", vfo_snr)
            elif act_mode == "DMR":
                # Live audio returns asynchronously via _on_dmr_live_audio UDP callback!
                self.dmr.push_iq48(iq48, squelch_open)
                if not squelch_open:
                    # Keep VFO recorder hang-time ticking cleanly when carrier drops
                    self.recorder.push_vfo_audio(np.zeros(len(iq48), dtype=np.float32), False, vfo_mhz, "DMR", vfo_snr)

            # 4b. Optional IQ Source-Data Recording (Channel .cf32 or Wideband Raw .cu8)
            rec_fmt = self.recorder.record_format
            if rec_fmt in ("IQ_CH", "BOTH"):
                if (act_mode == "WFM" or (act_mode == "NFM" and self.nfm.needs_wideband)) and len(iq_wb) > 0 and chan_wb is not None:
                    self.recorder.push_vfo_iq(iq_wb, chan_wb.actual_out_sr, squelch_open, vfo_mhz, act_mode, vfo_snr)
                elif len(iq48) > 0:
                    self.recorder.push_vfo_iq(iq48, 48_000, squelch_open, vfo_mhz, act_mode, vfo_snr)
            elif rec_fmt == "IQ_RAW" and raw_bytes:
                self.recorder.push_raw_iq(raw_bytes, fc_hz, sr, vfo_mhz, self.gain_db, self.ppm, squelch_open, vfo_snr)

            # 5. Optional background multi-channel triggered capture
            self.recorder.push_wideband_bg(iq, fc_hz, sr, peaks, vfo_mhz, self.squelch_snr_db)

            # 6. Scanner state machine step (skip hardware hops in FILE playback mode)
            act = self.scanner.step(time.time(), peaks, vfo_mhz, vfo_snr, self.squelch_snr_db, sr)
            if act and self.source_type == "RTLSDR":
                if "set_center_mhz" in act:
                    self.set_center_freq(act["set_center_mhz"])
                if "set_vfo_mhz" in act:
                    self.tune_vfo(act["set_vfo_mhz"], recenter_if_outside=(self.scanner.mode != "INBAND"))
                if "set_mode" in act:
                    self.set_mode(act["set_mode"])

            # 7. Publish thread-safe UI snapshot
            wf_seq += 1
            f_prog = self.iq_file.get_progress() if self.source_type == "FILE" else (0.0, 0.0, 0.0)
            with self._snap_lock:
                self._snapshot = {
                    "running": True,
                    "freqs_mhz": freqs_mhz,
                    "psd_db": row_db,
                    "floor_db": floor_db,
                    "rms_db": rms_db,
                    "vfo_mhz": self.vfo_mhz,
                    "center_mhz": center_mhz,
                    "sample_rate": sr,
                    "vfo_snr_db": vfo_snr,
                    "vfo_bw_hz": self.get_current_bandwidth_hz(act_mode),
                    "band_name": describe_freq_band(self.vfo_mhz),
                    "squelch_open": squelch_open,
                    "active_mode": act_mode,
                    "amr_info": dict(self.amr.last_info),
                    "peaks": peaks[:16],
                    "ctcss_hz": self.nfm.ctcss_hz,
                    "wfm_pilot": self.wfm.pilot_detected,
                    "rds_info": self.wfm.rds.get_info(),
                    "dmr_telem": self.dmr.get_telemetry(),
                    "scanner_status": self.scanner.status_text,
                    "q_drop": self.sdr.q_drop if self.source_type == "RTLSDR" else 0,
                    "clip_pct": clip_p,
                    "vfo_recording": self.recorder.is_vfo_recording,
                    "wf_seq": wf_seq,
                    "source_type": self.source_type,
                    "file_progress": f_prog,
                }

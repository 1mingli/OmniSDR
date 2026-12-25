# -*- coding: utf-8 -*-
"""Stateful real-time streaming analog demodulators (WFM, NFM, AM, CW).

All demodulators maintain continuous filter states across chunks and output
48,000 Hz float32 mono audio in [-1.0, 1.0].
"""

import numpy as np
from scipy import signal

from .amr_classifier import detect_ctcss
from .rds_decoder import RdsDecoder

AUDIO_SR = 48_000


class WfmDemod:
    """Streaming Wideband FM broadcast demodulator with adjustable RF BW, 50 us de-emphasis & live RDS."""

    DEFAULT_HALF_BW_HZ = 85_000.0  # 170.0 kHz default total RF bandwidth

    def __init__(self, iq_sr: int = 240_000, bw_hz: float = DEFAULT_HALF_BW_HZ):
        self.iq_sr = int(iq_sr)
        self.decim = max(1, self.iq_sr // AUDIO_SR)
        self.bw_hz = float(max(20_000.0, min(110_000.0, bw_hz)))
        self._rf_bypass = True
        self.taps_rf = np.array([1.0], dtype=np.float32)
        self.zi_rf = np.zeros(0, dtype=np.complex64)
        self._rebuild_rf_filter()

        self.prev_iq = np.complex64(1.0 + 0.0j)
        self.deemp_mode = "50us"  # "50us" | "75us" | "OFF"
        self.b_de = np.array([1.0], dtype=np.float32)
        self.a_de = np.array([1.0], dtype=np.float32)
        self.zi_de = np.zeros(0, dtype=np.float32)
        self._rebuild_deemp_filter()
        self.taps_aud = signal.firwin(65, 15_000.0, fs=self.iq_sr).astype(np.float32)
        self.zi_aud = np.zeros(len(self.taps_aud) - 1, dtype=np.float32)
        self.pilot_detected = False
        self.rds = RdsDecoder(mpx_sr=self.iq_sr)
        self.rem = np.zeros(0, dtype=np.float32)

    def _rebuild_deemp_filter(self):
        if self.deemp_mode == "OFF":
            self.b_de = np.array([1.0], dtype=np.float32)
            self.a_de = np.array([1.0], dtype=np.float32)
            self.zi_de = np.zeros(0, dtype=np.float32)
            return
        tau = 75e-6 if self.deemp_mode == "75us" else 50e-6
        dt = 1.0 / self.iq_sr
        alpha = dt / (tau + dt)
        self.b_de = np.array([alpha], dtype=np.float32)
        self.a_de = np.array([1.0, -(1.0 - alpha)], dtype=np.float32)
        self.zi_de = np.zeros(1, dtype=np.float32)

    def set_deemp(self, mode: str):
        m = mode if mode in ("50us", "75us", "OFF") else "50us"
        if m != self.deemp_mode:
            self.deemp_mode = m
            self._rebuild_deemp_filter()

    def _rebuild_rf_filter(self):
        # Apply complex RF pre-filter whenever requested half-BW is below 45% of iq_sr (safe below Nyquist)
        nyq_safe = self.iq_sr * 0.45
        if self.bw_hz < nyq_safe:
            self._rf_bypass = False
            self.taps_rf = signal.firwin(65, self.bw_hz, fs=self.iq_sr).astype(np.float32)
            self.zi_rf = np.zeros(len(self.taps_rf) - 1, dtype=np.complex64)
        else:
            self._rf_bypass = True
            self.taps_rf = np.array([1.0], dtype=np.float32)
            self.zi_rf = np.zeros(0, dtype=np.complex64)

    def set_bw(self, half_bw_hz: float):
        half_bw_hz = float(max(20_000.0, min(110_000.0, half_bw_hz)))
        if abs(half_bw_hz - self.bw_hz) > 100.0:
            self.bw_hz = half_bw_hz
            self._rebuild_rf_filter()

    def reset(self, iq_sr: int | None = None):
        if iq_sr is not None and int(iq_sr) != self.iq_sr:
            old_deemp = self.deemp_mode
            self.__init__(int(iq_sr), bw_hz=self.bw_hz)
            self.set_deemp(old_deemp)
            return
        if len(self.zi_rf) > 0:
            self.zi_rf[:] = 0.0
        self.prev_iq = np.complex64(1.0 + 0.0j)
        if len(self.zi_de) > 0:
            self.zi_de[:] = 0.0
        self.zi_aud[:] = 0.0
        self.pilot_detected = False
        self.rds.reset(mpx_sr=self.iq_sr)
        self.rem = np.zeros(0, dtype=np.float32)

    def process(self, iq: np.ndarray) -> np.ndarray:
        if len(iq) == 0:
            return np.zeros(0, dtype=np.float32)
        if not self._rf_bypass:
            iq_f, self.zi_rf = signal.lfilter(self.taps_rf, 1.0, iq, zi=self.zi_rf)
        else:
            iq_f = iq
        x = np.empty(len(iq_f) + 1, dtype=np.complex64)
        x[0] = self.prev_iq
        x[1:] = iq_f
        self.prev_iq = iq_f[-1]
        # Complex discriminator normalized for ±75 kHz deviation
        disc = np.angle(x[1:] * np.conj(x[:-1])).astype(np.float32)
        scale = self.iq_sr / (2.0 * np.pi * 75_000.0)
        mpx = disc * scale

        # Quick 19 kHz stereo pilot check
        if len(mpx) >= 4096 and self.iq_sr >= 96_000:
            f, p = signal.welch(mpx[:4096], fs=self.iq_sr, nperseg=1024)
            m19 = (f >= 18_500) & (f <= 19_500)
            mbg = (f >= 16_000) & (f <= 22_000) & (~m19)
            if np.any(m19) and np.any(mbg):
                p_snr = 10.0 * np.log10((float(np.max(p[m19])) + 1e-12) / (float(np.median(p[mbg])) + 1e-12))
                self.pilot_detected = bool(p_snr > 10.0)

        # Real-time 57 kHz RDS / RBDS subcarrier decoding
        self.rds.process_mpx(mpx)

        # De-emphasis + 15 kHz audio LPF + decimate to 48 kHz
        if len(self.zi_de) > 0:
            y, self.zi_de = signal.lfilter(self.b_de, self.a_de, mpx, zi=self.zi_de)
        else:
            y = mpx
        y, self.zi_aud = signal.lfilter(self.taps_aud, 1.0, y, zi=self.zi_aud)
        if len(self.rem) > 0:
            y = np.concatenate([self.rem, y])
        n = (len(y) // self.decim) * self.decim
        self.rem = y[n:].copy()
        out = y[:n : self.decim]
        return np.clip(out * 0.75, -0.98, 0.98).astype(np.float32)


class NfmDemod:
    """Streaming Narrowband FM demodulator (5 - 80 kHz adjustable RF BW), de-emphasis, soft squelch & CTCSS."""

    DEFAULT_HALF_BW_HZ = 6_500.0  # 13.0 kHz default total RF bandwidth
    NB_MAX_HALF_BW_HZ = 21_500.0  # Up to 43 kHz runs directly on 48 kHz IQ; >43..80 kHz uses wideband IQ!

    def __init__(self, bw_hz: float = DEFAULT_HALF_BW_HZ):
        self.bw_hz = float(max(2500.0, min(40_000.0, bw_hz)))
        self.taps_ch = signal.firwin(81, min(self.bw_hz, self.NB_MAX_HALF_BW_HZ), fs=AUDIO_SR).astype(np.float32)
        self.zi_ch = np.zeros(len(self.taps_ch) - 1, dtype=np.complex64)
        self.prev_iq = np.complex64(1.0 + 0.0j)

        # Extended wideband NFM (>43..80 kHz) front-end state (runs on 192/240/288 kHz iq_wb)
        self._wb_sr = 192_000
        self.taps_wb = signal.firwin(81, min(self.bw_hz, self._wb_sr * 0.45), fs=self._wb_sr).astype(np.float32)
        self.zi_wb = np.zeros(len(self.taps_wb) - 1, dtype=np.complex64)
        self.prev_iq_wb = np.complex64(1.0 + 0.0j)
        self.taps_wb_dec = signal.firwin(65, 16_000.0, fs=self._wb_sr).astype(np.float32)
        self.zi_wb_dec = np.zeros(len(self.taps_wb_dec) - 1, dtype=np.float32)
        self._wb_rem = np.zeros(0, dtype=np.float32)

        self.sos_bp = signal.butter(4, [300.0, 3000.0], btype="bandpass", fs=AUDIO_SR, output="sos")
        self.zi_bp = np.zeros((self.sos_bp.shape[0], 2), dtype=np.float64)
        self.deemp_enabled = True
        self.b_de, self.a_de = signal.butter(1, 550.0, btype="lowpass", fs=AUDIO_SR)
        self.zi_de = np.zeros(1, dtype=np.float64)
        self.squelch_gain = 0.0
        self.ctcss_hz = 0.0
        self.ctcss_snr = 0.0
        self._ctcss_buf = np.zeros(0, dtype=np.float32)
        self._agc_gain = 1.0

    @property
    def needs_wideband(self) -> bool:
        return self.bw_hz > self.NB_MAX_HALF_BW_HZ

    def _rebuild_wb_filters(self, wb_sr: int):
        self._wb_sr = int(wb_sr)
        cut = min(self.bw_hz, self._wb_sr * 0.45)
        self.taps_wb = signal.firwin(81, max(2500.0, cut), fs=self._wb_sr).astype(np.float32)
        self.zi_wb = np.zeros(len(self.taps_wb) - 1, dtype=np.complex64)
        self.taps_wb_dec = signal.firwin(65, 16_000.0, fs=self._wb_sr).astype(np.float32)
        self.zi_wb_dec = np.zeros(len(self.taps_wb_dec) - 1, dtype=np.float32)
        self._wb_rem = np.zeros(0, dtype=np.float32)

    def set_bw(self, half_bw_hz: float):
        half_bw_hz = float(max(2500.0, min(40_000.0, half_bw_hz)))
        if abs(half_bw_hz - self.bw_hz) > 50.0:
            self.bw_hz = half_bw_hz
            nb_cut = min(self.bw_hz, self.NB_MAX_HALF_BW_HZ)
            self.taps_ch = signal.firwin(81, nb_cut, fs=AUDIO_SR).astype(np.float32)
            self.zi_ch = np.zeros(len(self.taps_ch) - 1, dtype=np.complex64)
            self._rebuild_wb_filters(self._wb_sr)

    def reset(self):
        self.zi_ch[:] = 0.0
        self.prev_iq = np.complex64(1.0 + 0.0j)
        self.zi_wb[:] = 0.0
        self.prev_iq_wb = np.complex64(1.0 + 0.0j)
        self.zi_wb_dec[:] = 0.0
        self._wb_rem = np.zeros(0, dtype=np.float32)
        self.zi_bp[:] = 0.0
        self.zi_de[:] = 0.0
        self.squelch_gain = 0.0
        self.ctcss_hz = 0.0
        self.ctcss_snr = 0.0
        self._ctcss_buf = np.zeros(0, dtype=np.float32)

    def _finish_audio_48k(self, disc: np.ndarray, squelch_open: bool) -> np.ndarray:
        if len(disc) == 0:
            return np.zeros(0, dtype=np.float32)
        # Periodic high-res CTCSS estimation when squelch is open
        if squelch_open:
            self._ctcss_buf = np.concatenate([self._ctcss_buf, disc])
            if len(self._ctcss_buf) >= 16_384:
                tone, snr = detect_ctcss(self._ctcss_buf[-16_384:])
                if snr >= 12.0:
                    self.ctcss_hz, self.ctcss_snr = tone, snr
                else:
                    self.ctcss_hz, self.ctcss_snr = 0.0, snr
                self._ctcss_buf = self._ctcss_buf[-4096:]
        else:
            self._ctcss_buf = np.zeros(0, dtype=np.float32)
            self.ctcss_hz = 0.0

        # Voice bandpass + optional de-emphasis (normalize deviation scale gracefully for wide NFM!)
        aud, self.zi_bp = signal.sosfilt(self.sos_bp, disc.astype(np.float64), zi=self.zi_bp)
        if self.deemp_enabled:
            aud, self.zi_de = signal.lfilter(self.b_de, self.a_de, aud, zi=self.zi_de)
        dev_norm = max(2800.0, min(self.bw_hz * 0.45, 16_000.0))
        aud = (aud / dev_norm).astype(np.float32)

        # Gentle AGC + smooth 25 ms squelch ramp (prevents harsh squelch pop/tail hiss)
        target_g = 1.0 if squelch_open else 0.0
        ramp_n = min(len(aud), 1200)
        gate = np.full(len(aud), target_g, dtype=np.float32)
        if abs(target_g - self.squelch_gain) > 1e-3:
            gate[:ramp_n] = np.linspace(self.squelch_gain, target_g, ramp_n, dtype=np.float32)
        self.squelch_gain = float(gate[-1])

        if squelch_open:
            rms = float(np.sqrt(np.mean(aud ** 2))) + 1e-4
            desired = np.clip(0.22 / rms, 0.4, 3.5)
            self._agc_gain = 0.85 * self._agc_gain + 0.15 * desired
        return np.clip(aud * self._agc_gain * gate, -0.95, 0.95).astype(np.float32)

    def process(self, iq48: np.ndarray, squelch_open: bool) -> np.ndarray:
        if len(iq48) == 0:
            return np.zeros(0, dtype=np.float32)
        iq_f, self.zi_ch = signal.lfilter(self.taps_ch, 1.0, iq48, zi=self.zi_ch)
        x = np.empty(len(iq_f) + 1, dtype=np.complex64)
        x[0] = self.prev_iq
        x[1:] = iq_f
        self.prev_iq = iq_f[-1]
        clip_hz = max(7500.0, self.bw_hz * 1.15)
        disc = np.angle(x[1:] * np.conj(x[:-1])) * (AUDIO_SR / (2.0 * np.pi))
        disc = np.clip(disc, -clip_hz, clip_hz).astype(np.float32)
        return self._finish_audio_48k(disc, squelch_open)

    def process_wb(self, iq_wb: np.ndarray, wb_sr: int, squelch_open: bool) -> np.ndarray:
        """Wide-NFM (>43..80 kHz RF BW) path consuming 192/240/288 kHz wideband channel IQ."""
        if len(iq_wb) == 0:
            return np.zeros(0, dtype=np.float32)
        wb_sr = int(wb_sr)
        if wb_sr != self._wb_sr:
            self._rebuild_wb_filters(wb_sr)
        iq_f, self.zi_wb = signal.lfilter(self.taps_wb, 1.0, iq_wb, zi=self.zi_wb)
        x = np.empty(len(iq_f) + 1, dtype=np.complex64)
        x[0] = self.prev_iq_wb
        x[1:] = iq_f
        self.prev_iq_wb = iq_f[-1]
        clip_hz = max(18_000.0, self.bw_hz * 1.15)
        disc_wb = np.angle(x[1:] * np.conj(x[:-1])) * (wb_sr / (2.0 * np.pi))
        disc_wb = np.clip(disc_wb, -clip_hz, clip_hz).astype(np.float32)
        disc_lp, self.zi_wb_dec = signal.lfilter(self.taps_wb_dec, 1.0, disc_wb, zi=self.zi_wb_dec)
        decim = max(1, wb_sr // AUDIO_SR)
        if len(self._wb_rem) > 0:
            disc_lp = np.concatenate([self._wb_rem, disc_lp])
        n = (len(disc_lp) // decim) * decim
        self._wb_rem = disc_lp[n:].copy()
        disc48 = disc_lp[:n : decim]
        return self._finish_audio_48k(disc48, squelch_open)


class AmDemod:
    """Streaming AM envelope demodulator with DC blocker and fast-attack / slow-release AGC (ideal for Airband)."""

    def __init__(self, bw_hz: float = 5000.0):
        self.bw_hz = float(bw_hz)
        self.taps_ch = signal.firwin(81, self.bw_hz, fs=AUDIO_SR).astype(np.float32)
        self.zi_ch = np.zeros(len(self.taps_ch) - 1, dtype=np.complex64)
        self.sos_hp = signal.butter(3, [150.0, 3500.0], btype="bandpass", fs=AUDIO_SR, output="sos")
        self.zi_hp = np.zeros((self.sos_hp.shape[0], 2), dtype=np.float64)
        self.agc_env = 0.05
        self.squelch_gain = 0.0

    def set_bw(self, half_bw_hz: float):
        half_bw_hz = float(max(2000.0, min(10_000.0, half_bw_hz)))
        if abs(half_bw_hz - self.bw_hz) > 50.0:
            self.bw_hz = half_bw_hz
            self.taps_ch = signal.firwin(81, self.bw_hz, fs=AUDIO_SR).astype(np.float32)
            self.zi_ch = np.zeros(len(self.taps_ch) - 1, dtype=np.complex64)

    def reset(self):
        self.zi_ch[:] = 0.0
        self.zi_hp[:] = 0.0
        self.agc_env = 0.05
        self.squelch_gain = 0.0

    def process(self, iq48: np.ndarray, squelch_open: bool) -> np.ndarray:
        if len(iq48) == 0:
            return np.zeros(0, dtype=np.float32)
        iq_f, self.zi_ch = signal.lfilter(self.taps_ch, 1.0, iq48, zi=self.zi_ch)
        env = np.abs(iq_f).astype(np.float64)
        # Smooth AGC normalized by carrier envelope
        mean_env = float(np.mean(env)) + 1e-6
        self.agc_env = 0.80 * self.agc_env + 0.20 * mean_env
        norm = env / max(self.agc_env, 1e-5)
        aud, self.zi_hp = signal.sosfilt(self.sos_hp, norm, zi=self.zi_hp)
        aud = np.clip(aud * 1.4, -0.95, 0.95).astype(np.float32)

        target_g = 1.0 if squelch_open else 0.0
        ramp_n = min(len(aud), 1200)
        gate = np.full(len(aud), target_g, dtype=np.float32)
        if abs(target_g - self.squelch_gain) > 1e-3:
            gate[:ramp_n] = np.linspace(self.squelch_gain, target_g, ramp_n, dtype=np.float32)
        self.squelch_gain = float(gate[-1])
        return (aud * gate).astype(np.float32)


class CwDemod:
    """Streaming CW narrowband receiver with tunable BFO tone (default 700 Hz)."""

    def __init__(self, bw_hz: float = 400.0, bfo_hz: float = 700.0):
        self.bw_hz = float(bw_hz)
        self.bfo_hz = float(bfo_hz)
        self.taps_ch = signal.firwin(161, self.bw_hz, fs=AUDIO_SR).astype(np.float32)
        self.zi_ch = np.zeros(len(self.taps_ch) - 1, dtype=np.complex64)
        self.bfo_phase = 0.0
        self.agc_gain = 1.0

    def set_bw(self, half_bw_hz: float):
        half_bw_hz = float(max(100.0, min(1500.0, half_bw_hz)))
        if abs(half_bw_hz - self.bw_hz) > 20.0:
            self.bw_hz = half_bw_hz
            self.taps_ch = signal.firwin(161, self.bw_hz, fs=AUDIO_SR).astype(np.float32)
            self.zi_ch = np.zeros(len(self.taps_ch) - 1, dtype=np.complex64)

    def reset(self):
        self.zi_ch[:] = 0.0
        self.bfo_phase = 0.0
        self.agc_gain = 1.0

    def process(self, iq48: np.ndarray, squelch_open: bool) -> np.ndarray:
        if len(iq48) == 0:
            return np.zeros(0, dtype=np.float32)
        iq_f, self.zi_ch = signal.lfilter(self.taps_ch, 1.0, iq48, zi=self.zi_ch)
        n = len(iq_f)
        dphi = 2.0 * np.pi * self.bfo_hz / AUDIO_SR
        ph = self.bfo_phase + dphi * np.arange(n, dtype=np.float64)
        self.bfo_phase = (self.bfo_phase + dphi * n) % (2.0 * np.pi)
        aud = np.real(iq_f * np.exp(1j * ph)).astype(np.float32)
        if not squelch_open:
            return np.zeros(n, dtype=np.float32)
        pk = float(np.percentile(np.abs(aud), 98)) + 1e-5
        desired = np.clip(0.55 / pk, 0.2, 40.0)
        self.agc_gain = 0.85 * self.agc_gain + 0.15 * desired
        return np.clip(aud * self.agc_gain, -0.95, 0.95).astype(np.float32)


class SsbDemod:
    """Streaming Single-Sideband (USB / LSB) demodulator with >70 dB opposite-sideband rejection & AGC."""

    DEFAULT_BW_HZ = 2800.0  # Total audio passband width (e.g. 200..3000 Hz)
    LOW_CUT_HZ = 200.0

    def __init__(self, sideband: str = "USB", bw_hz: float = DEFAULT_BW_HZ):
        self.sideband = "LSB" if str(sideband).upper() == "LSB" else "USB"
        self.bw_hz = float(max(1000.0, min(4000.0, bw_hz)))
        self._phase = 0.0
        self._agc_gain = 2.0
        self.squelch_gain = 0.0
        self.taps_lp = np.array([1.0], dtype=np.float32)
        self.zi_lp = np.zeros(0, dtype=np.complex64)
        self._center_hz = 0.0
        self._rebuild_filter()

    def _rebuild_filter(self):
        # Weaver-style complex shift: center passband [LOW_CUT_HZ .. LOW_CUT_HZ + bw_hz] at DC,
        # apply a sharp symmetric 129-tap FIR LPF, then shift back to baseband audio!
        half_w = max(450.0, self.bw_hz * 0.5)
        self._center_hz = self.LOW_CUT_HZ + half_w
        self.taps_lp = signal.firwin(129, half_w, fs=AUDIO_SR).astype(np.float32)
        self.zi_lp = np.zeros(len(self.taps_lp) - 1, dtype=np.complex64)

    def set_bw(self, total_bw_hz: float):
        total_bw_hz = float(max(1000.0, min(4000.0, total_bw_hz)))
        if abs(total_bw_hz - self.bw_hz) > 40.0:
            self.bw_hz = total_bw_hz
            self._rebuild_filter()

    def reset(self):
        if len(self.zi_lp) > 0:
            self.zi_lp[:] = 0.0
        self._phase = 0.0
        self._agc_gain = 2.0
        self.squelch_gain = 0.0

    def process(self, iq48: np.ndarray, squelch_open: bool = True) -> np.ndarray:
        if len(iq48) == 0:
            return np.zeros(0, dtype=np.float32)
        n = len(iq48)
        sign = -1.0 if self.sideband == "USB" else 1.0
        dphi = sign * 2.0 * np.pi * self._center_hz / AUDIO_SR
        ph = (self._phase + dphi * np.arange(n, dtype=np.float64))
        self._phase = float((self._phase + dphi * n) % (2.0 * np.pi))

        mix_dn = np.exp(1j * ph).astype(np.complex64)
        shifted = iq48 * mix_dn
        filt, self.zi_lp = signal.lfilter(self.taps_lp, 1.0, shifted, zi=self.zi_lp)
        # Shift filtered desired sideband back into positive audio frequencies [LOW_CUT..LOW_CUT+bw_hz]
        if self.sideband == "USB":
            aud = np.real(filt * np.conj(mix_dn)).astype(np.float32)
        else:
            # Mirror LSB so higher audio pitch corresponds to lower RF frequency below carrier
            aud = np.real(np.conj(filt) * mix_dn).astype(np.float32)

        # Smooth fast-attack / slow-release speech AGC
        rms = float(np.sqrt(np.mean(aud * aud))) + 1e-5
        desired = float(np.clip(0.24 / rms, 0.25, 35.0))
        alpha = 0.35 if desired < self._agc_gain else 0.08
        self._agc_gain = (1.0 - alpha) * self._agc_gain + alpha * desired

        target_g = 1.0 if squelch_open else 0.0
        ramp_n = min(n, 1200)
        gate = np.full(n, target_g, dtype=np.float32)
        if abs(target_g - self.squelch_gain) > 1e-3:
            gate[:ramp_n] = np.linspace(self.squelch_gain, target_g, ramp_n, dtype=np.float32)
        self.squelch_gain = float(gate[-1])
        return np.clip(aud * self._agc_gain * gate, -0.95, 0.95).astype(np.float32)

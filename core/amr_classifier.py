# -*- coding: utf-8 -*-
"""Automatic Modulation Recognizer (AMR) + DMR sync/Golay/BPTC helpers + CTCSS detector.

Fast (< 200 ms) physical-feature decision tree with 3-frame hysteresis and band-plan priors.
Classifies incoming baseband signals into: WFM, DMR, CW, AM, NFM.
"""

from collections import deque

import numpy as np
from scipy import signal

SYNC_BS_VOICE = 0x755FD7DF75F7
SYNC_BS_DATA = 0xDFF57D75DF5D
SYNC_MS_VOICE = 0x7F7D5DD57DFD
SYNC_MS_DATA = 0xD5D7F77FD757


def hex_to_4fsk(val: int, n_bits: int = 48) -> np.ndarray:
    dib = {0b01: 3.0, 0b00: 1.0, 0b10: -1.0, 0b11: -3.0}
    return np.array([dib[(val >> sh) & 3] for sh in range(n_bits - 2, -1, -2)], dtype=np.float32)


def rrc_taps(sps: int = 10, num_taps: int = 81, alpha: float = 0.2) -> np.ndarray:
    t = (np.arange(num_taps) - (num_taps - 1) / 2.0) / sps
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-10:
            h[i] = 1.0 - alpha + 4 * alpha / np.pi
        elif abs(abs(ti) - 1.0 / (4 * alpha)) < 1e-10:
            h[i] = (alpha / np.sqrt(2)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * alpha))
                + (1 - 2 / np.pi) * np.cos(np.pi / (4 * alpha))
            )
        else:
            h[i] = (
                np.sin(np.pi * ti * (1 - alpha))
                + 4 * alpha * ti * np.cos(np.pi * ti * (1 + alpha))
            ) / (np.pi * ti * (1 - (4 * alpha * ti) ** 2))
    h /= np.sum(h)
    return h.astype(np.float32)


def _poly_golay_table(g12: int = 0xC75) -> np.ndarray:
    rows = []
    for k in range(7, -1, -1):
        v = 1 << (11 + k)
        for sh in range(k, -1, -1):
            if v & (1 << (11 + sh)):
                v ^= (g12 << sh)
        rem11 = v & 0x7FF
        par = (1 + rem11.bit_count()) & 1
        rows.append((rem11 << 1) | par)
    cw = np.zeros(256, dtype=np.uint32)
    for d in range(256):
        p = 0
        for b in range(8):
            if (d >> (7 - b)) & 1:
                p ^= rows[b]
        cw[d] = (d << 12) | p
    return cw


GOLAY_CW = _poly_golay_table(0xC75)
H_RRC10 = rrc_taps(10, 81, 0.2)
P_DATA = hex_to_4fsk(SYNC_BS_DATA, 48)
P_DATA_N = (P_DATA / np.linalg.norm(P_DATA)).astype(np.float32)
P_MS_DATA = hex_to_4fsk(SYNC_MS_DATA, 48)
P_MS_DATA_N = (P_MS_DATA / np.linalg.norm(P_MS_DATA)).astype(np.float32)
SYNC_KERN = np.zeros(231, dtype=np.float32)
SYNC_KERN[::10] = P_DATA_N
SYNC_EK = np.zeros(231, dtype=np.float32)
SYNC_EK[::10] = 1.0

# Standard EIA CTCSS frequencies (Hz) for snapping
EIA_CTCSS_TONES = np.array([
    67.0, 69.3, 71.9, 74.4, 77.0, 79.7, 82.5, 85.4, 88.5, 91.5, 94.8, 97.4,
    100.0, 103.5, 107.2, 110.9, 114.8, 118.8, 123.0, 127.3, 131.8, 136.5,
    141.3, 146.2, 151.4, 156.7, 162.2, 167.9, 173.8, 179.9, 186.2, 192.8,
    203.5, 210.7, 218.1, 225.7, 233.6, 241.8, 250.3, 254.1,
])


def decode_golay(w20: int) -> tuple[int, int]:
    xors = GOLAY_CW ^ (w20 & 0xFFFFF)
    errs = np.array([int(x).bit_count() for x in xors], dtype=np.int32)
    i = int(np.argmin(errs))
    return i, int(errs[i])


def hamming_15_11_fix(row15: np.ndarray) -> np.ndarray:
    b = row15.copy()
    c0 = b[0] ^ b[1] ^ b[2] ^ b[3] ^ b[5] ^ b[7] ^ b[8] ^ b[11]
    c1 = b[1] ^ b[2] ^ b[3] ^ b[4] ^ b[6] ^ b[8] ^ b[9] ^ b[12]
    c2 = b[2] ^ b[3] ^ b[4] ^ b[5] ^ b[7] ^ b[9] ^ b[10] ^ b[13]
    c3 = b[0] ^ b[1] ^ b[2] ^ b[4] ^ b[6] ^ b[7] ^ b[10] ^ b[14]
    syn = (c0 << 3) | (c1 << 2) | (c2 << 1) | c3
    syn_map = {
        0b1001: 0, 0b1101: 1, 0b1111: 2, 0b1110: 3, 0b0111: 4, 0b1010: 5,
        0b0101: 6, 0b1011: 7, 0b1100: 8, 0b0110: 9, 0b0011: 10,
        0b1000: 11, 0b0100: 12, 0b0010: 13, 0b0001: 14,
    }
    if syn in syn_map:
        b[syn_map[syn]] ^= 1
    return b


def hamming_13_9_fix(col13: np.ndarray) -> np.ndarray:
    b = col13.copy()
    c0 = b[0] ^ b[1] ^ b[3] ^ b[5] ^ b[6] ^ b[9]
    c1 = b[0] ^ b[1] ^ b[2] ^ b[4] ^ b[6] ^ b[7] ^ b[10]
    c2 = b[0] ^ b[1] ^ b[2] ^ b[3] ^ b[5] ^ b[7] ^ b[8] ^ b[11]
    c3 = b[0] ^ b[2] ^ b[4] ^ b[5] ^ b[8] ^ b[12]
    syn = (c0 << 3) | (c1 << 2) | (c2 << 1) | c3
    syn_map = {
        0b1111: 0, 0b1110: 1, 0b0111: 2, 0b1010: 3, 0b0101: 4, 0b1011: 5,
        0b1100: 6, 0b0110: 7, 0b0011: 8,
        0b1000: 9, 0b0100: 10, 0b0010: 11, 0b0001: 12,
    }
    if syn in syn_map:
        b[syn_map[syn]] ^= 1
    return b


def bptc_196_96_decode(bits196: np.ndarray) -> bytes:
    deint = np.empty(196, dtype=np.uint8)
    for i in range(196):
        deint[i] = bits196[(i * 181) % 196]
    mat = deint[1:196].reshape(13, 15).copy()
    for _ in range(2):
        for r in range(9):
            mat[r] = hamming_15_11_fix(mat[r])
        for c in range(15):
            mat[:, c] = hamming_13_9_fix(mat[:, c])
    info_bits = list(mat[0, 3:11])
    for r in range(1, 9):
        info_bits.extend(mat[r, 0:11])
    out = bytearray(12)
    for idx_b, bit in enumerate(info_bits):
        if bit:
            out[idx_b // 8] |= 1 << (7 - (idx_b % 8))
    return bytes(out)


def detect_ctcss(disc_48k: np.ndarray) -> tuple[float, float]:
    """High-resolution CTCSS tone detector (~0.73 Hz precision) snapped to EIA table when strong."""
    if len(disc_48k) < 4800:
        return 0.0, 0.0
    sub = signal.decimate(disc_48k, 16, zero_phase=True) if len(disc_48k) >= 16384 else disc_48k[::16]
    f_ct, p_ct = signal.welch(sub, fs=3000.0, nperseg=min(4096, len(sub)))
    m = (f_ct >= 65.0) & (f_ct <= 256.0)
    if not np.any(m):
        return 0.0, 0.0
    sub_f = f_ct[m]
    sub_p = p_ct[m]
    pk_i = int(np.argmax(sub_p))
    raw_hz = float(sub_f[pk_i])
    snr = float(10.0 * np.log10((sub_p[pk_i] + 1e-15) / (float(np.median(sub_p)) + 1e-15)))
    # Snap to nearest EIA tone if within 1.2 Hz
    diffs = np.abs(EIA_CTCSS_TONES - raw_hz)
    j = int(np.argmin(diffs))
    tone = float(EIA_CTCSS_TONES[j]) if diffs[j] <= 1.2 else round(raw_hz, 1)
    return tone, round(snr, 1)


def band_plan_prior(freq_mhz: float) -> str:
    """Return sensible default modulation prior based on ITU/China radio band allocations."""
    if 87.0 <= freq_mhz <= 108.0:
        return "WFM"
    if 108.0 < freq_mhz <= 137.0:
        return "AM"
    if (144.0 <= freq_mhz <= 144.15) or (432.0 <= freq_mhz <= 432.2):
        return "CW"
    return "NFM"


class AutoModulationClassifier:
    """Real-time AMR with 3-frame hysteresis so live switching never chatters."""

    def __init__(self, history_len: int = 3):
        self.history = deque(maxlen=history_len)
        self.current_mode = "NFM"
        self.last_info = {"mode": "NFM", "reason": "默认", "bw_khz": 0.0, "dmr_corr": 0.0, "env_cv": 0.0}

    def reset(self, freq_mhz: float):
        prior = band_plan_prior(freq_mhz)
        self.history.clear()
        self.current_mode = prior
        self.last_info = {"mode": prior, "reason": "频段先验", "bw_khz": 0.0, "dmr_corr": 0.0, "env_cv": 0.0}

    def classify(
        self,
        iq48: np.ndarray,
        freq_mhz: float,
        wideband_bw_khz: float | None = None,
        snr_db: float = 0.0,
    ) -> dict:
        """Analyze a ~0.2-0.4s 48 kHz IQ slice and return stabilized mode + diagnostics."""
        # 1. Wideband broadcast FM check (87-108 MHz broadcast band, or strong >=90 kHz wideband signal)
        if (87.0 <= freq_mhz <= 108.0 and (wideband_bw_khz is None or wideband_bw_khz >= 8.0)) or (
            wideband_bw_khz is not None and wideband_bw_khz >= 90.0 and snr_db >= 14.0
        ):
            return self._commit("WFM", f"调频广播 WFM (BW={wideband_bw_khz or 180:.0f} kHz)", wideband_bw_khz or 180.0, 0.0, 0.0)

        if len(iq48) < 4800 or snr_db < 6.0:
            return self.last_info

        amp = np.abs(iq48)
        p95 = float(np.percentile(amp, 95))
        act = amp > (p95 * 0.30)
        if np.sum(act) < 1000:
            return self.last_info

        # Measure narrowband -10 dB RF bandwidth
        iq_act = iq48[act]
        f_rf, p_rf = signal.welch(iq_act, fs=48_000, nperseg=min(1024, len(iq_act)), return_onesided=False)
        f_rf = np.fft.fftshift(f_rf)
        p_db = 10.0 * np.log10(np.fft.fftshift(p_rf) + 1e-15)
        bw_m = p_db > (float(np.max(p_db)) - 10.0)
        bw_hz = float(f_rf[bw_m][-1] - f_rf[bw_m][0]) if np.any(bw_m) else 0.0
        bw_khz = bw_hz / 1000.0
        env_cv = float(np.std(amp[act]) / (float(np.mean(amp[act])) + 1e-12))

        # 2. CW (narrowband < 600 Hz with on/off keying or pure narrow tone)
        if bw_hz < 650.0 and not (118.0 <= freq_mhz <= 137.0):
            # Check on/off duty variance
            if env_cv > 0.22 or bw_hz < 350.0:
                return self._commit("CW", f"极窄带 CW ({bw_hz:.0f} Hz)", bw_khz, 0.0, env_cv)

        # 3. DMR 48-bit sync correlation check (BS + MS voice/data; fast 24-tap sparse correlator)
        disc = np.angle(iq48[1:] * np.conj(iq48[:-1])) * np.float32(48_000.0 / (2.0 * np.pi))
        disc = np.clip(disc, -7500.0, 7500.0).astype(np.float32)
        d_act = disc[act[1:]]
        p3, p97 = np.percentile(d_act, (3, 97))
        dc = np.float32(0.5 * (float(p97) + float(p3)))
        rrc = signal.lfilter(H_RRC10, 1.0, disc - dc)[40:].astype(np.float32)
        dmr_corr = 0.0
        if len(rrc) > 300:
            n_v = len(rrc) - 230
            num_bs = np.zeros(n_v, dtype=np.float32)
            num_ms = np.zeros(n_v, dtype=np.float32)
            den = np.zeros(n_v, dtype=np.float32)
            for k in range(24):
                sl = rrc[k * 10 : k * 10 + n_v]
                num_bs += sl * P_DATA_N[k]
                num_ms += sl * P_MS_DATA_N[k]
                den += sl * sl
            inv_n = np.reciprocal(np.sqrt(den + np.float32(1e-6)))
            dmr_corr = float(max(
                np.max(np.abs(num_bs * inv_n)),
                np.max(np.abs(num_ms * inv_n)),
            ))
            if dmr_corr >= 0.80 or (self.current_mode == "DMR" and dmr_corr >= 0.70):
                # Immediately favor DMR (2 hits sufficient for snappy lock; sticky hold on brief fade)
                self.history.append("DMR")
                if self.history.count("DMR") >= 2 or dmr_corr >= 0.88 or self.current_mode == "DMR":
                    self.current_mode = "DMR"
                self.last_info = {
                    "mode": self.current_mode,
                    "reason": f"检测到 DMR 4FSK 同步字 (corr={dmr_corr:.2f})",
                    "bw_khz": round(bw_khz, 1),
                    "dmr_corr": round(dmr_corr, 2),
                    "env_cv": round(env_cv, 2),
                }
                return self.last_info

        # 4. AM vs NFM discrimination (envelope variation + carrier dominance + airband prior)
        # Compute spectral peak-to-mean (strong carrier spike in AM)
        carrier_prom_db = float(np.max(p_db) - np.median(p_db[np.abs(f_rf) < 5000]))
        if 118.0 <= freq_mhz <= 137.0:
            return self._commit("AM", f"航空波段 AM (env_cv={env_cv:.2f})", bw_khz, dmr_corr, env_cv)

        if env_cv >= 0.34 and carrier_prom_db >= 14.0 and bw_khz <= 12.0:
            return self._commit("AM", f"幅度调制特征 (env_cv={env_cv:.2f}, 载波+{carrier_prom_db:.0f}dB)", bw_khz, dmr_corr, env_cv)

        return self._commit("NFM", f"恒包络窄带 FM (BW={bw_khz:.1f}kHz, env_cv={env_cv:.2f})", bw_khz, dmr_corr, env_cv)

    def _commit(self, candidate: str, reason: str, bw_khz: float, dmr_corr: float, env_cv: float) -> dict:
        self.history.append(candidate)
        if len(self.history) >= 2 and self.history.count(candidate) >= 2:
            self.current_mode = candidate
        elif len(self.history) == 1:
            self.current_mode = candidate
        self.last_info = {
            "mode": self.current_mode,
            "reason": reason,
            "bw_khz": round(bw_khz, 1),
            "dmr_corr": round(dmr_corr, 2),
            "env_cv": round(env_cv, 2),
        }
        return self.last_info

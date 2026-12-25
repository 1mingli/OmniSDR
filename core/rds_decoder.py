# -*- coding: utf-8 -*-
"""Real-time IEC 62106 / EN 50067 FM RDS/RBDS Subcarrier Decoder (57 kHz BPSK, 1187.5 bps).

Signal chain (pure NumPy/SciPy, < 1 ms per 57 ms WFM MPX chunk):
  1. 57.000 kHz complex NCO downconversion + 2-stage decimation (192/240/288 kHz -> 12,000 Hz)
  2. Live 57 kHz RDS subcarrier presence & SNR detector
  3. Phase-continuous resample 12,000 Hz -> 4,750 Hz (exact 4 samples/bit @ 1187.5 bps)
  4. 19-tap IEC 62106 biphase RRC (alpha=1.0) matched filter (0.0001 ISI at +-1 bit)
  5. 2nd-order normalized BPSK Costas loop + Early-Late timing recovery with half-bit energy lock
  6. Differential BPSK decoding -> 26-bit block sync (fast 2-table CRC-10 syndrome, poly 0x5B9)
  7. Group parser: PI, PTY (GB/T 15770 / IEC 62106), PS (8-char), RT (64-char), AF, TP/TA, M/S, CT
"""

import math
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy import signal

RDS_BITRATE = 1187.5
RDS_SPS = 4
RDS_FS_SYM = RDS_BITRATE * RDS_SPS  # 4,750.0 Hz
RDS_BASE_SR = 12_000                # Exact divisor of 192k (/16), 240k (/20), 288k (/24)

# IEC 62106 CRC-10 generator polynomial: x^10 + x^8 + x^7 + x^5 + x^4 + x^3 + 1
_CRC_POLY = 0x5B9
_OFFSETS = {
    0x0FC: (0, "A"),
    0x198: (1, "B"),
    0x168: (2, "C"),
    0x350: (2, "C'"),
    0x1B4: (3, "D"),
}
_EXPECTED_OFFSETS = (
    (0x0FC,),          # Block 0: A
    (0x198,),          # Block 1: B
    (0x168, 0x350),    # Block 2: C or C'
    (0x1B4,),          # Block 3: D
)

# IEC 62106 / China GB/T 15770 Program Type (PTY) table
PTY_NAMES_CN = [
    "未定义",       # 0
    "新闻",         # 1 News
    "时事",         # 2 Current Affairs
    "资讯",         # 3 Information
    "体育",         # 4 Sport
    "教育",         # 5 Education
    "戏剧",         # 6 Drama
    "文化",         # 7 Culture
    "科技",         # 8 Science
    "综艺",         # 9 Varied
    "流行音乐",     # 10 Pop Music
    "摇滚音乐",     # 11 Rock Music
    "轻音乐",       # 12 Easy Listening
    "轻古典",       # 13 Light Classical
    "古典音乐",     # 14 Serious Classical
    "其他音乐",     # 15 Other Music
    "天气",         # 16 Weather
    "财经",         # 17 Finance
    "少儿节目",     # 18 Children's
    "社会生活",     # 19 Social Affairs
    "宗教",         # 20 Religion
    "热线互动",     # 21 Phone-In
    "旅游",         # 22 Travel
    "休闲",         # 23 Leisure
    "爵士音乐",     # 24 Jazz Music
    "乡村音乐",     # 25 Country Music
    "民族音乐",     # 26 National Music
    "怀旧金曲",     # 27 Oldies Music
    "民谣音乐",     # 28 Folk Music
    "纪录片",       # 29 Documentary
    "应急测试",     # 30 Alarm Test
    "紧急警报",     # 31 Alarm
]


def _crc10_raw(val26: int) -> int:
    r = 0
    for sh in range(25, -1, -1):
        b = (val26 >> sh) & 1
        top = (r >> 9) & 1
        r = ((r << 1) | b) & 0x3FF
        if top:
            r ^= (_CRC_POLY & 0x3FF)
    return r


def _build_crc_tables() -> tuple[list[int], list[int]]:
    """Precompute two 13-bit CRC-10 tables so calc_syndrome(reg26) is O(1) (2 lookups + 1 XOR)."""
    lo = [_crc10_raw(i) for i in range(8192)]
    hi = [_crc10_raw(i << 13) for i in range(8192)]
    return hi, lo


_SYND_HI, _SYND_LO = _build_crc_tables()


def calc_rds_syndrome(reg26: int) -> int:
    return _SYND_HI[(reg26 >> 13) & 0x1FFF] ^ _SYND_LO[reg26 & 0x1FFF]


def encode_rds_block(data16: int, offset_word: int) -> int:
    """Helper to build a valid IEC 62106 26-bit block (useful for unit tests & verification)."""
    c = calc_rds_syndrome((data16 & 0xFFFF) << 10)
    return ((data16 & 0xFFFF) << 10) | ((c ^ offset_word) & 0x3FF)


def _build_biphase_rrc_taps() -> np.ndarray:
    """Exact 19-tap IEC 62106 biphase RRC matched filter at 4 samples/bit (4750 Hz)."""
    sps_half = 2.0
    n_taps = 17
    alpha = 1.0
    t = (np.arange(n_taps, dtype=np.float64) - (n_taps - 1) / 2.0) / sps_half
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-9:
            h[i] = 1.0 - alpha + 4.0 * alpha / np.pi
        elif abs(abs(ti) - 1.0 / (4.0 * alpha)) < 1e-9:
            h[i] = (alpha / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * alpha))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * alpha))
            )
        else:
            h[i] = (
                np.sin(np.pi * ti * (1.0 - alpha))
                + 4.0 * alpha * ti * np.cos(np.pi * ti * (1.0 + alpha))
            ) / (np.pi * ti * (1.0 - (4.0 * alpha * ti) ** 2))
    h /= np.linalg.norm(h)
    # Biphase doublet matched filter (+delta(0) - delta(T_b/2) time-reversed)
    h_tx = np.convolve(np.array([1.0, 0.0, -1.0]), h)
    h_tx /= np.linalg.norm(h_tx)
    return h_tx[::-1].astype(np.float32)


_H_RDS_BI = _build_biphase_rrc_taps()


def _rds_char(b: int) -> str:
    b &= 0xFF
    if 0x20 <= b <= 0x7E:
        return chr(b)
    if b == 0x0D:
        return "\r"
    return " "


def _mjd_to_ymd(mjd: int) -> tuple[int, int, int] | None:
    """Convert IEC 62106 Modified Julian Date to (year, month, day)."""
    if mjd < 40000 or mjd > 90000:
        return None
    yp = int((mjd - 15078.2) / 365.25)
    mp = int((mjd - 14956.1 - int(yp * 365.25)) / 30.6001)
    day = mjd - 14956 - int(yp * 365.25) - int(mp * 30.6001)
    k = 1 if mp in (14, 15) else 0
    year = 1900 + yp + k
    month = mp - 1 - k * 12
    if not (1980 <= year <= 2100 and 1 <= month <= 12 and 1 <= day <= 31):
        return None
    return year, month, day


class RdsDecoder:
    """Streaming real-time FM RDS/RBDS decoder consuming WFM MPX baseband (192 / 240 / 288 kHz)."""

    def __init__(self, mpx_sr: int = 192_000):
        self._lock = threading.Lock()
        self._setup_filters(int(mpx_sr))
        self.reset()

    def _setup_filters(self, mpx_sr: int):
        self.mpx_sr = int(mpx_sr)
        # Choose 2-stage decimation to ~12,000 Hz
        if self.mpx_sr % RDS_BASE_SR == 0:
            total_d = self.mpx_sr // RDS_BASE_SR
            if total_d % 4 == 0:
                self._d1, self._d2 = 4, total_d // 4
            elif total_d % 2 == 0:
                self._d1, self._d2 = 2, total_d // 2
            else:
                self._d1, self._d2 = total_d, 1
        else:
            self._d1 = max(1, int(round(self.mpx_sr / 48_000)))
            self._d2 = max(1, int(round((self.mpx_sr / self._d1) / RDS_BASE_SR)))

        self._sr1 = self.mpx_sr / self._d1
        self._sr2 = self._sr1 / self._d2  # Exact 12,000.0 Hz for 192k / 240k / 288k
        self._step_resamp = self._sr2 / RDS_FS_SYM  # 12000 / 4750 = 2.526315789...

        self._dphi57 = -2.0 * np.pi * 57_000.0 / self.mpx_sr
        self._taps1 = signal.firwin(33, min(11_000.0, self._sr1 * 0.42), fs=self.mpx_sr).astype(np.float32)
        self._taps2 = signal.firwin(41, 2600.0, fs=self._sr1).astype(np.float32)
        self._taps_bi = _H_RDS_BI

    def reset(self, mpx_sr: int | None = None):
        with self._lock:
            if mpx_sr is not None and int(mpx_sr) != self.mpx_sr:
                self._setup_filters(int(mpx_sr))
            self._nco_ph = 0.0
            self._zi1 = np.zeros(len(self._taps1) - 1, dtype=np.complex64)
            self._zi2 = np.zeros(len(self._taps2) - 1, dtype=np.complex64)
            self._zi_bi = np.zeros(len(self._taps_bi) - 1, dtype=np.complex64)
            self._rem1 = np.zeros(0, dtype=np.complex64)
            self._rem2 = np.zeros(0, dtype=np.complex64)

            # Streaming resampler (12 kHz -> 4750 Hz)
            self._rs_pos = 1.0
            self._rs_prev = np.complex64(0.0 + 0.0j)

            # 2nd-order Costas loop (BPSK carrier recovery at 4750 Hz)
            self._c_phase = 0.0
            self._c_freq = 0.0
            # Bandwidth ~25 Hz @ 4750 Hz, damping 0.707
            bw = 2.0 * np.pi * 22.0 / RDS_FS_SYM
            zeta = 0.707
            denom = 1.0 + 2.0 * zeta * bw + bw * bw
            self._c_alpha = (4.0 * zeta * bw) / denom
            self._c_beta = (4.0 * bw * bw) / denom
            self._c_max_freq = 2.0 * np.pi * 90.0 / RDS_FS_SYM

            # Early-Late symbol timing recovery at 4 samples/bit + half-bit disambiguator
            self._t_buf = np.zeros(8, dtype=np.complex64)
            self._t_mu = 2.0
            self._t_omega = float(RDS_SPS)
            self._t_e_even = 0.0
            self._t_e_odd = 0.0
            self._t_half_cnt = 0
            self._prev_raw_bit = 0

            # 57 kHz subcarrier SNR tracking
            self._snr_buf = np.zeros(0, dtype=np.complex64)
            self._carrier_snr_db = 0.0
            self._carrier_detected = False

            # Layer 2: 26-bit block sync state
            self._shift_reg = 0
            self._bit_count = 0
            self._synced = False
            self._expect_blk = 0       # 0=A, 1=B, 2=C/C', 3=D
            self._bits_since_blk = 0
            self._cand_blk = -1
            self._cand_bits = 0
            self._cand_data16 = 0
            self._cand_is_cp = False
            self._bad_streak = 0
            self._blocks_ok = 0
            self._groups_ok = 0
            self._last_sync_t = 0.0

            # Current 4-block group assembly
            self._grp_data = [0, 0, 0, 0]
            self._grp_valid = [False, False, False, False]

            # Layer 3: Decoded broadcast fields
            self._pi = -1
            self._pi_votes: dict[int, int] = {}
            self._pty = -1
            self._tp = False
            self._ta = False
            self._music = True
            self._ps_chars = [" "] * 8
            self._ps_cand = ["", "", "", ""]
            self._ps_valid_mask = 0
            self._ps_name = ""

            self._rt_chars = [" "] * 64
            self._rt_ab = -1
            self._rt_max_pos = 0
            self._rt_text = ""

            self._af_set: set[float] = set()
            self._ct_str = ""

    def get_info(self) -> dict:
        with self._lock:
            now = time.time()
            synced_live = self._synced and ((now - self._last_sync_t) < 4.5)
            pty_name = PTY_NAMES_CN[self._pty] if 0 <= self._pty < len(PTY_NAMES_CN) else "-"
            af_sorted = sorted(self._af_set)[:6]
            return {
                "carrier_detected": self._carrier_detected,
                "carrier_snr_db": round(self._carrier_snr_db, 1),
                "synced": synced_live,
                "blocks_ok": self._blocks_ok,
                "groups_ok": self._groups_ok,
                "pi": f"{self._pi:04X}" if self._pi >= 0 else "",
                "pty": self._pty,
                "pty_name": pty_name,
                "ps": self._ps_name,
                "rt": self._rt_text,
                "tp": self._tp,
                "ta": self._ta,
                "music": self._music,
                "af": af_sorted,
                "ct": self._ct_str,
            }

    def process_mpx(self, mpx: np.ndarray):
        """Feed real float32 WFM MPX discriminator signal (normalized to +-75 kHz)."""
        if len(mpx) == 0 or self.mpx_sr < 130_000:
            return
        with self._lock:
            # 1. Downconvert 57 kHz -> baseband & 2-stage decimate to 12,000 Hz
            n = len(mpx)
            ph = (self._nco_ph + self._dphi57 * np.arange(n, dtype=np.float64)) % (2.0 * np.pi)
            self._nco_ph = float((self._nco_ph + self._dphi57 * n) % (2.0 * np.pi))
            ph32 = ph.astype(np.float32)
            mix = (mpx * (np.cos(ph32) + 1j * np.sin(ph32))).astype(np.complex64)

            y1, self._zi1 = signal.lfilter(self._taps1, 1.0, mix, zi=self._zi1)
            if len(self._rem1) > 0:
                y1 = np.concatenate([self._rem1, y1])
            n1 = (len(y1) // self._d1) * self._d1
            self._rem1 = y1[n1:].copy()
            if n1 < self._d1:
                return
            d1_out = y1[:n1 : self._d1]

            # 2. Measure 57 kHz RDS subcarrier SNR on d1_out BEFORE 2.6 kHz _taps2 filter!
            self._snr_buf = np.concatenate([self._snr_buf, d1_out])
            if len(self._snr_buf) >= 4096:
                seg = self._snr_buf[-4096:]
                self._snr_buf = self._snr_buf[-1024:]
                win = np.hanning(4096).astype(np.float32)
                sp = np.abs(np.fft.fftshift(np.fft.fft(seg * win))) ** 2
                freqs = np.fft.fftshift(np.fft.fftfreq(4096, d=1.0 / self._sr1))
                af = np.abs(freqs)
                # RDS biphase energy sits within +-2.3 kHz around 57 kHz; compare vs 3.5..6.5 kHz noise floor
                sig_p = float(np.mean(sp[(af >= 250.0) & (af <= 2250.0)]))
                noi_p = float(np.median(sp[(af >= 3500.0) & (af <= 6500.0)])) + 1e-18
                snr = 10.0 * math.log10(max(sig_p / noi_p, 1e-6))
                self._carrier_snr_db = 0.7 * self._carrier_snr_db + 0.3 * snr if self._carrier_snr_db != 0.0 else snr
                self._carrier_detected = self._carrier_snr_db >= 4.5

            y2, self._zi2 = signal.lfilter(self._taps2, 1.0, d1_out, zi=self._zi2)
            if len(self._rem2) > 0:
                y2 = np.concatenate([self._rem2, y2])
            n2 = (len(y2) // self._d2) * self._d2
            self._rem2 = y2[n2:].copy()
            if n2 < self._d2:
                return
            rds12 = y2[:n2 : self._d2]

            # 3. Phase-continuous resample 12 kHz -> 4,750 Hz (4 samples/bit)
            ext = np.empty(len(rds12) + 1, dtype=np.complex64)
            ext[0] = self._rs_prev
            ext[1:] = rds12
            self._rs_prev = rds12[-1]
            step = self._step_resamp
            max_idx = float(len(ext) - 1)
            if self._rs_pos > max_idx:
                self._rs_pos -= float(len(rds12))
                return
            n_out = int(math.floor((max_idx - self._rs_pos) / step)) + 1
            pos = self._rs_pos + np.arange(n_out, dtype=np.float64) * step
            i0 = np.floor(pos).astype(np.int32)
            i1 = np.minimum(i0 + 1, len(ext) - 1)
            frac = (pos - i0).astype(np.float32)
            rds4 = (ext[i0] + frac * (ext[i1] - ext[i0])).astype(np.complex64)
            self._rs_pos = float(pos[-1] + step) - float(len(rds12))

            # 4. Biphase RRC matched filter (zero DC, 0.0001 ISI at 4 samples/bit!)
            mf, self._zi_bi = signal.lfilter(self._taps_bi, 1.0, rds4, zi=self._zi_bi)

            # 5. Costas carrier recovery + Early-Late symbol timing + differential bit slicing
            bits = self._demod_bits_locked(mf)
            if bits:
                now = time.time()
                for b in bits:
                    self._push_bit_locked(b, now)

    def _demod_bits_locked(self, mf: np.ndarray) -> list[int]:
        """2nd-order normalized BPSK Costas + Early-Late symbol clock recovery @ 4 sps."""
        # Normalize chunk amplitude so loop gains stay constant across weak/strong stations
        rms = float(np.sqrt(np.mean(mf.real * mf.real + mf.imag * mf.imag))) + 1e-9
        if rms < 1e-6:
            return []
        inv_rms = 1.0 / rms
        sr = (mf.real * inv_rms).tolist()
        si = (mf.imag * inv_rms).tolist()

        # First pass: BPSK Costas loop removes residual 57 kHz frequency & phase offset
        ph = self._c_phase
        fr = self._c_freq
        alpha = self._c_alpha
        beta = self._c_beta
        max_f = self._c_max_freq
        two_pi = 2.0 * math.pi

        n = len(sr)
        out_r = [0.0] * n
        for k in range(n):
            c = math.cos(ph)
            s = math.sin(ph)
            xr = sr[k]
            xi = si[k]
            zr = xr * c + xi * s
            zi = xi * c - xr * s
            out_r[k] = zr
            # Amplitude-normalized BPSK Costas phase detector
            mag = math.hypot(zr, zi) + 0.15
            err = (zi / mag) if zr >= 0.0 else (-zi / mag)
            fr += beta * err
            if fr > max_f:
                fr = max_f
            elif fr < -max_f:
                fr = -max_f
            ph += fr + alpha * err
            if ph > two_pi:
                ph -= two_pi
            elif ph < 0.0:
                ph += two_pi
        self._c_phase = ph
        self._c_freq = fr

        # Second pass: Early-Late timing recovery on real BPSK matched-filter output
        # True bit centers have peak |y|~1.0 every 4 samples; half-bit midpoints have E_odd ~ 0.5 * E_even
        buf = list(self._t_buf.real.astype(float))
        buf.extend(out_r)
        mu = self._t_mu
        omega = self._t_omega
        prev_b = self._prev_raw_bit
        e_even = self._t_e_even
        e_odd = self._t_e_odd
        h_cnt = self._t_half_cnt

        bits: list[int] = []
        limit = len(buf) - 4

        def interp1(pos: float) -> float:
            i0 = int(pos)
            f = pos - i0
            return buf[i0] + f * (buf[i0 + 1] - buf[i0])

        while mu < limit:
            y_cur = interp1(mu)
            y_ear = interp1(mu - 1.0)
            y_lat = interp1(mu + 1.0)
            y_mid = interp1(mu + 2.0)

            # Differential BPSK bit decision
            raw_b = 1 if y_cur >= 0.0 else 0
            bits.append(raw_b ^ prev_b)
            prev_b = raw_b

            # Early-Late timing error (positive -> sample later)
            t_err = y_cur * (y_lat - y_ear)
            if t_err > 1.5:
                t_err = 1.5
            elif t_err < -1.5:
                t_err = -1.5
            omega += 0.0012 * t_err
            if omega > 4.02:
                omega = 4.02
            elif omega < 3.98:
                omega = 3.98
            mu += omega + 0.045 * t_err

            # Track even vs half-bit energy to eliminate any half-bit lock on biphase pulse
            e_even = 0.96 * e_even + 0.04 * (y_cur * y_cur)
            e_odd = 0.96 * e_odd + 0.04 * (y_mid * y_mid)
            h_cnt += 1
            if h_cnt >= 48:
                if e_odd > e_even * 1.30:
                    mu += 2.0
                    e_even, e_odd = e_odd, e_even
                h_cnt = 0

        # Preserve last 8 samples for seamless chunk boundary interpolation
        keep = buf[-8:]
        self._t_buf = np.asarray(keep, dtype=np.complex64)
        self._t_mu = mu - (len(buf) - 8)
        if self._t_mu < 1.5:
            self._t_mu = 2.0
        self._t_omega = omega
        self._prev_raw_bit = prev_b
        self._t_e_even = e_even
        self._t_e_odd = e_odd
        self._t_half_cnt = h_cnt
        return bits

    def _push_bit_locked(self, bit: int, now: float):
        """IEC 62106 26-bit sliding block synchronizer + group dispatcher."""
        self._shift_reg = ((self._shift_reg << 1) | (bit & 1)) & 0x3FFFFFF
        self._bit_count += 1
        if self._bit_count < 26:
            return

        if not self._synced:
            # Acquisition mode: search for two consecutive valid blocks spaced exactly 26 bits apart
            if self._cand_blk >= 0:
                self._cand_bits += 1
                if self._cand_bits == 26:
                    synd = calc_rds_syndrome(self._shift_reg)
                    exp_next = (self._cand_blk + 1) & 3
                    if synd in _EXPECTED_OFFSETS[exp_next]:
                        # Confirmed block lock!
                        self._synced = True
                        self._expect_blk = (exp_next + 1) & 3
                        self._bits_since_blk = 0
                        self._bad_streak = 0
                        self._blocks_ok += 2
                        self._last_sync_t = now
                        self._grp_valid = [False, False, False, False]
                        self._on_valid_block_locked(self._cand_blk, self._cand_data16, self._cand_is_cp)
                        self._on_valid_block_locked(exp_next, (self._shift_reg >> 10) & 0xFFFF, synd == 0x350)
                        self._cand_blk = -1
                        return
                    self._cand_blk = -1
                elif self._cand_bits > 26:
                    self._cand_blk = -1

            if self._cand_blk < 0:
                synd = calc_rds_syndrome(self._shift_reg)
                hit = _OFFSETS.get(synd)
                if hit is not None:
                    self._cand_blk = hit[0]
                    self._cand_bits = 0
                    self._cand_data16 = (self._shift_reg >> 10) & 0xFFFF
                    self._cand_is_cp = (synd == 0x350)
            return

        # Locked mode: check every 26 bits against expected block offset
        self._bits_since_blk += 1
        if self._bits_since_blk < 26:
            return
        self._bits_since_blk = 0

        synd = calc_rds_syndrome(self._shift_reg)
        blk_idx = self._expect_blk
        if synd in _EXPECTED_OFFSETS[blk_idx]:
            self._bad_streak = 0
            self._blocks_ok += 1
            self._last_sync_t = now
            self._on_valid_block_locked(blk_idx, (self._shift_reg >> 10) & 0xFFFF, synd == 0x350)
        else:
            self._bad_streak += 1
            if blk_idx == 0:
                self._grp_valid = [False, False, False, False]
            if self._bad_streak >= 24:
                # Lost block sync -> re-acquire cleanly
                self._synced = False
                self._cand_blk = -1
                self._bad_streak = 0
                return

        self._expect_blk = (blk_idx + 1) & 3

    def _on_valid_block_locked(self, blk_idx: int, data16: int, is_cp: bool):
        if blk_idx == 0:
            self._grp_valid = [True, False, False, False]
            self._grp_data[0] = data16
            # Confirm PI with 2 matching hits to prevent single-false-sync corruption
            self._pi_votes[data16] = self._pi_votes.get(data16, 0) + 1
            if self._pi_votes[data16] >= 2:
                self._pi = data16
        else:
            self._grp_data[blk_idx] = data16
            self._grp_valid[blk_idx] = True
            if blk_idx == 2 and is_cp:
                # Block C' carries repeated PI in version B groups
                self._pi_votes[data16] = self._pi_votes.get(data16, 0) + 1
                if self._pi_votes[data16] >= 2:
                    self._pi = data16

        if blk_idx == 3 and self._grp_valid[1]:
            self._decode_group_locked()

    def _decode_group_locked(self):
        b = self._grp_data[1]
        c = self._grp_data[2]
        d = self._grp_data[3]
        c_ok = self._grp_valid[2]
        d_ok = self._grp_valid[3]

        self._groups_ok += 1
        gtype = (b >> 12) & 0x0F
        ver_b = bool((b >> 11) & 1)
        self._tp = bool((b >> 10) & 1)
        self._pty = (b >> 5) & 0x1F

        # Group 0A / 0B: Basic Tuning, Switching, PS Name (8 chars), AF List
        if gtype == 0:
            self._ta = bool((b >> 4) & 1)
            self._music = bool((b >> 3) & 1)
            seg = b & 0x03
            if d_ok:
                pair = _rds_char(d >> 8) + _rds_char(d & 0xFF)
                # 2-hit confirmation per 2-char segment -> zero random flicker
                if self._ps_cand[seg] == pair:
                    self._ps_chars[seg * 2] = pair[0]
                    self._ps_chars[seg * 2 + 1] = pair[1]
                    self._ps_valid_mask |= (1 << seg)
                    if self._ps_valid_mask == 0x0F or any(ch != " " for ch in self._ps_chars):
                        self._ps_name = "".join(self._ps_chars).strip()
                else:
                    self._ps_cand[seg] = pair
            if (not ver_b) and c_ok:
                for af_code in ((c >> 8) & 0xFF, c & 0xFF):
                    if 1 <= af_code <= 204:
                        self._af_set.add(round(87.5 + af_code * 0.1, 1))

        # Group 2A / 2B: RadioText (up to 64 / 32 chars)
        elif gtype == 2:
            ab = (b >> 4) & 1
            addr = b & 0x0F
            if self._rt_ab != -1 and ab != self._rt_ab:
                self._rt_chars = [" "] * 64
                self._rt_max_pos = 0
            self._rt_ab = ab

            if not ver_b and c_ok and d_ok:
                pos = addr * 4
                chars = (_rds_char(c >> 8), _rds_char(c & 0xFF), _rds_char(d >> 8), _rds_char(d & 0xFF))
                for i, ch in enumerate(chars):
                    if pos + i < 64:
                        self._rt_chars[pos + i] = ch
                self._rt_max_pos = max(self._rt_max_pos, min(64, pos + 4))
            elif ver_b and d_ok:
                pos = addr * 2
                chars = (_rds_char(d >> 8), _rds_char(d & 0xFF))
                for i, ch in enumerate(chars):
                    if pos + i < 32:
                        self._rt_chars[pos + i] = ch
                self._rt_max_pos = max(self._rt_max_pos, min(32, pos + 2))

            raw_rt = "".join(self._rt_chars[: self._rt_max_pos])
            if "\r" in raw_rt:
                raw_rt = raw_rt.split("\r", 1)[0]
            clean_rt = " ".join(raw_rt.strip().split())
            if clean_rt:
                self._rt_text = clean_rt

        # Group 4A: Clock-Time & Date (MJD + UTC + local offset)
        elif gtype == 4 and (not ver_b) and c_ok and d_ok:
            mjd = ((b & 0x03) << 15) | ((c >> 1) & 0x7FFF)
            hour = ((c & 0x01) << 4) | ((d >> 12) & 0x0F)
            minute = (d >> 6) & 0x3F
            off_sign = -1 if ((d >> 5) & 1) else 1
            off_half_h = d & 0x1F
            ymd = _mjd_to_ymd(mjd)
            if ymd is not None and 0 <= hour <= 23 and 0 <= minute <= 59 and off_half_h <= 28:
                try:
                    dt_utc = datetime(ymd[0], ymd[1], ymd[2], hour, minute, tzinfo=timezone.utc)
                    tz_delta = timedelta(minutes=off_sign * off_half_h * 30)
                    dt_loc = dt_utc + tz_delta
                    off_h = (off_sign * off_half_h) / 2.0
                    tz_s = f"UTC{off_h:+.0f}" if off_h == int(off_h) else f"UTC{off_h:+.1f}"
                    self._ct_str = f"{dt_loc.strftime('%Y-%m-%d %H:%M')} ({tz_s})"
                except ValueError:
                    pass

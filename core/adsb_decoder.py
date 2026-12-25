# -*- coding: utf-8 -*-
"""Real-time 1090 MHz Mode-S / ADS-B (DO-260B / ICAO Annex 10) Decoder.

Decodes 1 Mbps PPM Extended Squitter (DF17 / DF18) frames directly from 2.4 MS/s
(or 2.0+ MS/s) complex IQ streams with zero external dependencies:
  - Vectorized 8 us preamble detector + sub-sample linear-interpolated PPM demodulator
  - Fast byte-table ICAO CRC-24 (poly 0xFFF409) + safe 1-bit error correction on known ICAO24
  - Full DO-260B parser:
      * TC 1-4  : Callsign (8-char ICAO), Emitter Category, Airline & Country lookup
      * TC 5-8  : Surface Position & Ground Speed
      * TC 9-18 : Barometric Altitude (25 ft & Gillham 100 ft) + Global CPR Lat/Lon
      * TC 19   : Airborne Velocity (Ground/Air speed, Heading, Vertical Rate)
      * TC 20-22: GNSS Altitude + Global CPR Lat/Lon
      * TC 28   : Aircraft Status (Emergency state & 4-digit Octal Squawk)
      * TC 29   : Target State / Selected MCP Altitude
  - Thread-safe aircraft registry + Excel-compatible UTF-8-SIG CSV export.
"""

from collections import deque
import csv
import math
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

# ICAO Mode-S CRC-24 generator polynomial: 0x1FFF409 (lower 24 bits: 0xFFF409)
_CRC24_POLY = 0xFFF409


def _build_crc24_table() -> list[int]:
    tbl = [0] * 256
    for i in range(256):
        c = i << 16
        for _ in range(8):
            if c & 0x800000:
                c = ((c << 1) ^ _CRC24_POLY) & 0xFFFFFF
            else:
                c = (c << 1) & 0xFFFFFF
        tbl[i] = c
    return tbl


_CRC24_TBL = _build_crc24_table()


def calc_crc24(data: bytes | bytearray) -> int:
    """Compute ICAO Mode-S CRC-24 over bytes (returns 0 for valid 14-byte DF17/DF18 frame)."""
    c = 0
    tbl = _CRC24_TBL
    for b in data:
        c = ((c << 8) & 0xFFFFFF) ^ tbl[((c >> 16) ^ b) & 0xFF]
    return c


def _build_err1_table_112() -> dict[int, int]:
    """Map single-bit-flip CRC-24 syndrome -> bit index (0..111) for safe 1-bit FEC."""
    out: dict[int, int] = {}
    for bit_idx in range(112):
        buf = bytearray(14)
        buf[bit_idx >> 3] = 0x80 >> (bit_idx & 7)
        s = calc_crc24(buf)
        if s != 0:
            out[s] = bit_idx
    return out


_ERR1_112 = _build_err1_table_112()

# Exact ICAO 6-bit Callsign Character Set
_CALLSIGN_CHARSET = "#ABCDEFGHIJKLMNOPQRSTUVWXYZ##### ###############0123456789######"

# ICAO Annex 10 CPR latitude-zone transition table NL(lat)
_CPR_NL_TABLE = [
    (10.47047130, 59), (14.82817437, 58), (18.18626357, 57), (21.02939493, 56),
    (23.54504487, 55), (25.82924707, 54), (27.93898710, 53), (29.91135686, 52),
    (31.77209708, 51), (33.53993436, 50), (35.22899598, 49), (36.85025108, 48),
    (38.41241892, 47), (39.92256684, 46), (41.38651832, 45), (42.80914012, 44),
    (44.19454951, 43), (45.54626723, 42), (46.86733252, 41), (48.16039128, 40),
    (49.42776439, 39), (50.67150166, 38), (51.89342469, 37), (53.09516153, 36),
    (54.27817472, 35), (55.44378444, 34), (56.59318756, 33), (57.72747354, 32),
    (58.84763776, 31), (59.95459277, 30), (61.04917774, 29), (62.13216659, 28),
    (63.20427479, 27), (64.26616523, 26), (65.31845310, 25), (66.36171008, 24),
    (67.39646774, 23), (68.42322022, 22), (69.44242631, 21), (70.45451075, 20),
    (71.45986473, 19), (72.45884545, 18), (73.45177442, 17), (74.43893416, 16),
    (75.42056257, 15), (76.39684391, 14), (77.36789461, 13), (78.33374083, 12),
    (79.29428225, 11), (80.24923213, 10), (81.19801349, 9),  (82.13956981, 8),
    (83.07199445, 7),  (83.99173563, 6),  (84.89166191, 5),  (85.75541621, 4),
    (86.53536998, 3),  (87.00000000, 2),
]


def _cpr_nl(lat: float) -> int:
    a = abs(lat)
    if a >= 87.0:
        return 1
    for lim, nl in _CPR_NL_TABLE:
        if a < lim:
            return nl
    return 1


def decode_cpr_global(
    lat_even: int, lon_even: int, t_even: float,
    lat_odd: int, lon_odd: int, t_odd: float,
) -> tuple[float, float] | None:
    """ICAO Annex 10 Global CPR decoding from Even (F=0) + Odd (F=1) 17-bit frames."""
    if abs(t_even - t_odd) > 12.0:
        return None
    cpr_max = 131072.0  # 2^17
    dlat0 = 360.0 / 60.0
    dlat1 = 360.0 / 59.0
    lat_cpr0 = lat_even / cpr_max
    lon_cpr0 = lon_even / cpr_max
    lat_cpr1 = lat_odd / cpr_max
    lon_cpr1 = lon_odd / cpr_max

    j = math.floor(59.0 * lat_cpr0 - 60.0 * lat_cpr1 + 0.5)
    rlat0 = dlat0 * ((j % 60) + lat_cpr0)
    rlat1 = dlat1 * ((j % 59) + lat_cpr1)
    if rlat0 >= 270.0:
        rlat0 -= 360.0
    if rlat1 >= 270.0:
        rlat1 -= 360.0
    if abs(rlat0) > 90.0 or abs(rlat1) > 90.0:
        return None

    nl0 = _cpr_nl(rlat0)
    nl1 = _cpr_nl(rlat1)
    if nl0 != nl1:
        return None

    if t_even >= t_odd:
        lat = rlat0
        ni = max(nl0, 1)
        dlon = 360.0 / ni
        m = math.floor(lon_cpr0 * (nl0 - 1) - lon_cpr1 * nl0 + 0.5)
        lon = dlon * ((m % ni) + lon_cpr0)
    else:
        lat = rlat1
        ni = max(nl1 - 1, 1)
        dlon = 360.0 / ni
        m = math.floor(lon_cpr0 * (nl1 - 1) - lon_cpr1 * nl1 + 0.5)
        lon = dlon * ((m % ni) + lon_cpr1)

    if lon >= 180.0:
        lon -= 360.0
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return round(lat, 5), round(lon, 5)


# Common Chinese & major international airline ICAO callsign prefixes
_AIRLINE_PREFIX = {
    "CCA": "国航", "CES": "东航", "CSN": "南航", "CHH": "海航",
    "CXA": "厦航", "CSZ": "深航", "CSC": "川航", "CDG": "山航",
    "DKH": "吉祥", "CQH": "春秋", "CUA": "联航", "CBJ": "首都航",
    "CRK": "香港航", "CPA": "国泰", "HDA": "港龙", "AMU": "澳航",
    "CAL": "华航", "EVA": "长荣", "CSS": "顺丰货", "CYZ": "邮航",
    "CAO": "国货航", "CKK": "中货航", "GCR": "天津航", "HBH": "河北航",
    "CDC": "长龙航", "LKE": "祥鹏", "KNA": "昆航", "TBA": "西藏航",
    "CSH": "上航", "BJO": "首都公务", "KAL": "大韩", "AAR": "韩亚",
    "JAL": "日航", "ANA": "全日空", "SIA": "新航", "THA": "泰航",
    "UAE": "阿联酋", "QTR": "卡塔尔", "DLH": "汉莎", "AFR": "法航",
    "BAW": "英航", "UAL": "美联航", "DAL": "达美", "AAL": "美航",
    "FDX": "联邦快递", "UPS": "UPS货", "AFL": "俄航", "ETH": "埃塞航",
}

# ICAO 24-bit Hex allocation ranges -> Country/Region
_ICAO_COUNTRIES = [
    (0x780000, 0x7BFFFF, "中国"),
    (0x899000, 0x8993FF, "中国台湾"),
    (0xA00000, 0xAFFFFF, "美国"),
    (0x840000, 0x87FFFF, "日本"),
    (0x718000, 0x71FFFF, "韩国"),
    (0x100000, 0x1FFFFF, "俄罗斯"),
    (0x400000, 0x43FFFF, "英国"),
    (0x3C0000, 0x3FFFFF, "德国"),
    (0x380000, 0x3BFFFF, "法国"),
    (0x768000, 0x76FFFF, "新加坡"),
    (0x880000, 0x887FFF, "泰国"),
    (0x7C0000, 0x7FFFFF, "澳大利亚"),
    (0xC00000, 0xC3FFFF, "加拿大"),
    (0x896000, 0x896FFF, "阿联酋"),
    (0x06A000, 0x06A3FF, "卡塔尔"),
    (0x800000, 0x83FFFF, "印度"),
    (0x750000, 0x757FFF, "马来西亚"),
    (0x8A0000, 0x8A7FFF, "印尼"),
    (0x888000, 0x88FFFF, "越南"),
    (0x4B8000, 0x4BFFFF, "土耳其"),
    (0x480000, 0x487FFF, "荷兰"),
    (0x300000, 0x33FFFF, "意大利"),
    (0x340000, 0x37FFFF, "西班牙"),
    (0x4B0000, 0x4B7FFF, "瑞士"),
]

_EMITTER_CAT = {
    (4, 1): "轻型机",
    (4, 2): "小型机",
    (4, 3): "大型客机",
    (4, 4): "强尾流大型",
    (4, 5): "重型宽体机",
    (4, 6): "高机动飞机",
    (4, 7): "直升机",
    (3, 1): "滑翔机",
    (3, 2): "飞艇/气球",
    (3, 4): "超轻型机",
    (3, 6): "无人机(UAV)",
    (3, 7): "航天器",
    (2, 1): "地面应急车",
    (2, 3): "地面服务车",
    (2, 4): "地面障碍物",
}

_EMERGENCY_NAMES = {
    0: "正常",
    1: "一般紧急(7700)",
    2: "医疗/救生",
    3: "燃油不足",
    4: "无线电失效(7600)",
    5: "非法干扰(7500)",
    6: "迫降/坠毁",
}


def lookup_country(icao_int: int) -> str:
    for lo, hi, name in _ICAO_COUNTRIES:
        if lo <= icao_int <= hi:
            return name
    return "国际"


def lookup_airline(callsign: str) -> str:
    cs = callsign.strip().upper()
    if len(cs) >= 3 and cs[:3] in _AIRLINE_PREFIX:
        return _AIRLINE_PREFIX[cs[:3]]
    if cs.startswith("B") and len(cs) >= 4 and cs[1:4].isdigit():
        return "中国民航注册"
    return ""


def compass_dir_cn(deg: float) -> str:
    dirs = ("北", "东北", "东", "东南", "南", "西南", "西", "西北")
    idx = int(((deg % 360.0) + 22.5) // 45.0) % 8
    return dirs[idx]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two WGS-84 coordinates."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _decode_gillham_alt(ac12: int) -> int | None:
    """Decode legacy 100 ft Gillham Gray-code altitude when Q-bit == 0."""
    # Bit ordering in 12-bit AC field (excluding M-bit): C1 A1 C2 A2 C4 A4 0 B1 D1 B2 D2 B4
    c1 = (ac12 >> 11) & 1
    a1 = (ac12 >> 10) & 1
    c2 = (ac12 >> 9) & 1
    a2 = (ac12 >> 8) & 1
    c4 = (ac12 >> 7) & 1
    a4 = (ac12 >> 6) & 1
    b1 = (ac12 >> 4) & 1
    d1 = (ac12 >> 3) & 1
    b2 = (ac12 >> 2) & 1
    d2 = (ac12 >> 1) & 1
    b4 = ac12 & 1

    # Standard Gray-to-binary on [D2, A1, A2, A4, B1, B2, B4]
    gray8 = (d2 << 6) | (a1 << 5) | (a2 << 4) | (a4 << 3) | (b1 << 2) | (b2 << 1) | b4
    bin500 = 0
    for sh in range(6, -1, -1):
        bin500 = (bin500 << 1) | ((bin500 & 1) ^ ((gray8 >> sh) & 1))
    gray_c = (c1 << 2) | (c2 << 1) | c4
    c_map = {1: 1, 3: 2, 2: 3, 6: 4, 4: 5}
    c_val = c_map.get(gray_c)
    if c_val is None:
        return None
    if bin500 & 1:
        c_val = 6 - c_val
    alt_ft = bin500 * 500 + c_val * 100 - 1300
    return alt_ft if -1000 <= alt_ft <= 65000 else None


def decode_altitude_ft(ac12: int) -> int | None:
    """Decode 12-bit ADS-B barometric altitude field (returns feet)."""
    if ac12 == 0:
        return None
    q_bit = (ac12 >> 4) & 1
    if q_bit:
        n = ((ac12 & 0xFE0) >> 1) | (ac12 & 0x0F)
        alt_ft = n * 25 - 1000
        return alt_ft if -1000 <= alt_ft <= 65000 else None
    return _decode_gillham_alt(ac12)


@dataclass
class AircraftRecord:
    icao: str
    icao_int: int
    country: str
    callsign: str = ""
    airline: str = ""
    category: str = ""
    alt_ft: int | None = None
    alt_source: str = ""        # "气压" | "GNSS"
    target_alt_ft: int | None = None
    speed_kt: float | None = None
    speed_type: str = ""        # "地速" | "空速"
    heading_deg: float | None = None
    vrate_fpm: int | None = None
    lat: float | None = None
    lon: float | None = None
    on_ground: bool = False
    squawk: str = ""
    emergency: str = "正常"
    msgs: int = 0
    snr_db: float = 0.0
    first_seen_t: float = 0.0
    last_seen_t: float = 0.0
    last_raw_hex: str = ""
    last_tc: int = -1

    # Internal CPR pair state + live flight path history [(lat, lon, alt_m)]
    _cpr_even: tuple[int, int, float] | None = None
    _cpr_odd: tuple[int, int, float] | None = None
    trail: deque = field(default_factory=lambda: deque(maxlen=120))


class AdsbDecoder:
    """Real-time 1090 MHz ADS-B physical demodulator + DO-260B aircraft state tracker."""

    def __init__(self):
        self.enabled = False
        self._lock = threading.Lock()
        self._aircraft: dict[str, AircraftRecord] = {}
        self._total_frames = 0
        self._total_fixed_1bit = 0
        self._recent_ts: list[float] = []
        self._tail_mag = np.zeros(0, dtype=np.float32)
        self._last_sr = 0
        self._last_fc_hz = 0

    def reset(self):
        with self._lock:
            self._aircraft.clear()
            self._total_frames = 0
            self._total_fixed_1bit = 0
            self._recent_ts.clear()
            self._tail_mag = np.zeros(0, dtype=np.float32)

    def process_iq(self, iq: np.ndarray, sample_rate: int, center_hz: int):
        """Demodulate 1090 MHz 1 Mbps PPM ADS-B Extended Squitter frames from complex IQ.

        Requires sample_rate >= 2,000,000 Hz (2.4 MS/s recommended) and center_hz near 1090 MHz.
        """
        self._last_sr = int(sample_rate)
        self._last_fc_hz = int(center_hz)
        if not self.enabled:
            return
        if sample_rate < 1_950_000 or abs(center_hz - 1_090_000_000) > 1_200_000:
            return
        if len(iq) < 512:
            return

        # 1. Amplitude envelope + seamless 320-sample overlap tail across USB chunks
        mag = np.abs(iq).astype(np.float32)
        if len(self._tail_mag) > 0:
            mag_full = np.concatenate([self._tail_mag, mag])
        else:
            mag_full = mag
        sps_us = sample_rate / 1_000_000.0  # e.g. 2.4 samples/us or 2.0 samples/us
        frame_len = int(math.ceil(122.0 * sps_us))
        if len(mag_full) <= frame_len + 4:
            self._tail_mag = mag_full.copy()
            return
        self._tail_mag = mag_full[-frame_len:].copy()

        # 2. Vectorized zero-mean matched preamble correlator (exact sub-sample peak @ t=0 for all phases!)
        n_search = len(mag_full) - frame_len
        L_pre = int(round(8.0 * sps_us))
        if getattr(self, "_pre_sr", 0) != sample_rate:
            t_us = (np.arange(L_pre, dtype=np.float32) + 0.5) / sps_us
            kern = np.full(L_pre, -1.0, dtype=np.float32)
            for pa, pb in ((0.0, 0.5), (1.0, 1.5), (3.5, 4.0), (4.5, 5.0)):
                kern[(t_us >= pa) & (t_us < pb)] = 1.0
            pos_m = kern > 0
            kern[pos_m] /= float(np.sum(pos_m))
            kern[~pos_m] /= float(np.sum(~pos_m))
            self._pre_kern = kern
            self._pre_sr = sample_rate
            k_bits = np.arange(112, dtype=np.float32)
            self._base_hi = (8.25 + k_bits) * sps_us
            self._base_lo = (8.75 + k_bits) * sps_us

        score = np.correlate(mag_full[: n_search + L_pre - 1], self._pre_kern, mode="valid")
        noise_med = float(np.median(mag_full[::32])) + 1e-6
        thr = max(noise_med * 3.0, 0.030)

        # Keep only strict local maxima above threshold (eliminates >99.95% of samples cleanly!)
        if len(score) < 3:
            return
        mid_s = score[1:-1]
        peak_mask = (mid_s > thr) & (mid_s >= score[:-2]) & (mid_s > score[2:])
        cand_idx = np.flatnonzero(peak_mask) + 1
        if len(cand_idx) == 0:
            return

        base_hi = self._base_hi
        base_lo = self._base_lo
        df_hi = base_hi[:5]
        df_lo = base_lo[:5]
        now = time.time()

        # Precompute quiet-gap indices for fast per-peak sanity filter
        g0 = int(round(2.25 * sps_us))
        g1 = int(round(2.75 * sps_us))
        g2 = int(round(5.85 * sps_us))
        g3 = int(round(6.65 * sps_us))

        last_ok_end = -1
        for best_p_np in cand_idx:
            best_p = int(best_p_np)
            if best_p < last_ok_end:
                continue
            # Quick quiet-gap guard: preamble average contrast must exceed quiet tail
            q_avg = 0.25 * (
                float(mag_full[best_p + g0]) + float(mag_full[best_p + g1])
                + float(mag_full[best_p + g2]) + float(mag_full[best_p + g3])
            )
            sc_val = float(score[best_p])
            if sc_val < q_avg * 0.85:
                continue

            # Fine sub-sample phase alignment around exact matched-filter peak!
            for d_off in (0.0, 0.35, -0.35, 0.70, -0.70):
                # Ultra-fast 5-bit DF pre-check (DF17=10001, DF18=10010) before slicing all 112 bits!
                p_dh = best_p + d_off + df_hi
                p_dl = best_p + d_off + df_lo
                if p_dh[0] < 0.0 or (best_p + d_off + base_lo[-1]) >= len(mag_full) - 1.0:
                    continue
                idh = p_dh.astype(np.int32)
                idl = p_dl.astype(np.int32)
                vh5 = mag_full[idh] + (p_dh - idh) * (mag_full[idh + 1] - mag_full[idh])
                vl5 = mag_full[idl] + (p_dl - idl) * (mag_full[idl + 1] - mag_full[idl])
                b0 = 1 if vh5[0] > vl5[0] else 0
                b1 = 1 if vh5[1] > vl5[1] else 0
                b2 = 1 if vh5[2] > vl5[2] else 0
                b3 = 1 if vh5[3] > vl5[3] else 0
                b4 = 1 if vh5[4] > vl5[4] else 0
                df = (b0 << 4) | (b1 << 3) | (b2 << 2) | (b3 << 1) | b4
                if df not in (17, 18):
                    continue

                pos_hi = best_p + d_off + base_hi
                pos_lo = best_p + d_off + base_lo
                ih0 = pos_hi.astype(np.int32)
                v_hi = mag_full[ih0] + (pos_hi - ih0) * (mag_full[ih0 + 1] - mag_full[ih0])
                il0 = pos_lo.astype(np.int32)
                v_lo = mag_full[il0] + (pos_lo - il0) * (mag_full[il0 + 1] - mag_full[il0])

                msg = bytearray(np.packbits((v_hi > v_lo).astype(np.uint8)).tobytes())
                crc = calc_crc24(msg)
                fixed = False
                if crc != 0:
                    b_fix = _ERR1_112.get(crc)
                    if b_fix is None:
                        continue
                    msg[b_fix >> 3] ^= (0x80 >> (b_fix & 7))
                    df_fix = (msg[0] >> 3) & 0x1F
                    if df_fix not in (17, 18):
                        continue
                    icao_fix = f"{msg[1]:02X}{msg[2]:02X}{msg[3]:02X}"
                    with self._lock:
                        known = icao_fix in self._aircraft
                    if not known:
                        continue
                    fixed = True

                snr_db = 20.0 * math.log10(max((sc_val + q_avg) / noise_med, 1.0))
                self.ingest_frame(bytes(msg), now=now, snr_db=snr_db, fixed_1bit=fixed)
                last_ok_end = best_p + int(116.0 * sps_us)
                break

    def ingest_frame(self, msg: bytes, now: float | None = None, snr_db: float = 0.0, fixed_1bit: bool = False) -> bool:
        """Validate CRC-24 and parse a single 14-byte (112-bit) DF17/DF18 Mode-S ADS-B frame."""
        if len(msg) != 14:
            return False
        if calc_crc24(msg) != 0:
            return False
        df = (msg[0] >> 3) & 0x1F
        if df not in (17, 18):
            return False
        if now is None:
            now = time.time()

        ca_or_cf = msg[0] & 0x07
        icao_int = (msg[1] << 16) | (msg[2] << 8) | msg[3]
        if icao_int == 0 or icao_int == 0xFFFFFF:
            return False
        icao = f"{icao_int:06X}"
        me = msg[4:11]  # 56-bit ME (ADS-B message)
        tc = (me[0] >> 3) & 0x1F

        with self._lock:
            self._total_frames += 1
            if fixed_1bit:
                self._total_fixed_1bit += 1
            self._recent_ts.append(now)
            cutoff = now - 5.0
            if len(self._recent_ts) > 20 and self._recent_ts[0] < cutoff:
                self._recent_ts = [t for t in self._recent_ts if t >= cutoff]

            ac = self._aircraft.get(icao)
            if ac is None:
                ac = AircraftRecord(
                    icao=icao,
                    icao_int=icao_int,
                    country=lookup_country(icao_int),
                    first_seen_t=now,
                    last_seen_t=now,
                )
                self._aircraft[icao] = ac

            ac.msgs += 1
            ac.last_seen_t = now
            ac.last_tc = tc
            ac.last_raw_hex = msg.hex().upper()
            if snr_db > 0.0:
                ac.snr_db = round(0.7 * ac.snr_db + 0.3 * snr_db, 1) if ac.snr_db > 0 else round(snr_db, 1)

            # DF17 CA==4 means on-ground
            if df == 17 and ca_or_cf == 4:
                ac.on_ground = True

            # --- TC 1..4: Aircraft Identification & Emitter Category ---
            if 1 <= tc <= 4:
                ec = me[0] & 0x07
                cat = _EMITTER_CAT.get((tc, ec))
                if cat:
                    ac.category = cat
                # 8 x 6-bit characters packed into me[1..6] (48 bits)
                v48 = (
                    (me[1] << 40) | (me[2] << 32) | (me[3] << 24)
                    | (me[4] << 16) | (me[5] << 8) | me[6]
                )
                chars = []
                for sh in range(42, -1, -6):
                    c = _CALLSIGN_CHARSET[(v48 >> sh) & 0x3F]
                    if c != "#":
                        chars.append(c)
                cs = "".join(chars).strip()
                if cs:
                    ac.callsign = cs
                    al = lookup_airline(cs)
                    if al:
                        ac.airline = al

            # --- TC 5..8: Surface Position ---
            elif 5 <= tc <= 8:
                ac.on_ground = True
                mov = ((me[0] & 0x07) << 4) | ((me[1] >> 4) & 0x0F)
                if mov == 1:
                    ac.speed_kt = 0.0
                    ac.speed_type = "地速"
                elif 2 <= mov <= 8:
                    ac.speed_kt = round(0.125 + (mov - 2) * 0.125, 1)
                    ac.speed_type = "地速"
                elif 9 <= mov <= 12:
                    ac.speed_kt = round(1.0 + (mov - 9) * 0.25, 1)
                    ac.speed_type = "地速"
                elif 13 <= mov <= 38:
                    ac.speed_kt = round(2.0 + (mov - 13) * 0.5, 1)
                    ac.speed_type = "地速"
                elif 39 <= mov <= 93:
                    ac.speed_kt = round(15.0 + (mov - 39) * 1.0, 1)
                    ac.speed_type = "地速"
                elif 94 <= mov <= 108:
                    ac.speed_kt = round(70.0 + (mov - 94) * 2.0, 1)
                    ac.speed_type = "地速"
                elif 109 <= mov <= 123:
                    ac.speed_kt = round(100.0 + (mov - 109) * 5.0, 1)
                    ac.speed_type = "地速"
                elif mov == 124:
                    ac.speed_kt = 175.0
                    ac.speed_type = "地速"
                if (me[1] >> 3) & 1:
                    trk = ((me[1] & 0x07) << 4) | ((me[2] >> 4) & 0x0F)
                    ac.heading_deg = round(trk * 360.0 / 128.0, 1)

            # --- TC 9..18 (Baro Alt) & TC 20..22 (GNSS Alt): Airborne Position ---
            elif (9 <= tc <= 18) or (20 <= tc <= 22):
                ac.on_ground = False
                ac12 = (me[1] << 4) | ((me[2] >> 4) & 0x0F)
                alt = decode_altitude_ft(ac12)
                if alt is not None:
                    ac.alt_ft = alt
                    ac.alt_source = "气压" if tc <= 18 else "GNSS"

                cpr_f = (me[2] >> 2) & 1
                lat_cpr = ((me[2] & 0x03) << 15) | (me[3] << 7) | ((me[4] >> 1) & 0x7F)
                lon_cpr = ((me[4] & 0x01) << 16) | (me[5] << 8) | me[6]
                if cpr_f == 0:
                    ac._cpr_even = (lat_cpr, lon_cpr, now)
                else:
                    ac._cpr_odd = (lat_cpr, lon_cpr, now)
                if ac._cpr_even is not None and ac._cpr_odd is not None:
                    pos = decode_cpr_global(
                        ac._cpr_even[0], ac._cpr_even[1], ac._cpr_even[2],
                        ac._cpr_odd[0], ac._cpr_odd[1], ac._cpr_odd[2],
                    )
                    if pos is not None:
                        new_lat, new_lon = pos
                        # Reject impossible single-frame CPR jump (> 150 km in < 5s)
                        ok_pos = True
                        if ac.lat is not None and ac.lon is not None and (now - ac.last_seen_t) < 10.0:
                            if haversine_km(ac.lat, ac.lon, new_lat, new_lon) > 150.0:
                                ok_pos = False
                        if ok_pos:
                            ac.lat, ac.lon = new_lat, new_lon
                            alt_m = int(round(ac.alt_ft * 0.3048)) if ac.alt_ft is not None else 0
                            if not ac.trail or (abs(ac.trail[-1][0] - new_lat) + abs(ac.trail[-1][1] - new_lon)) >= 0.0006:
                                ac.trail.append((new_lat, new_lon, alt_m))

            # --- TC 19: Airborne Velocity ---
            elif tc == 19:
                ac.on_ground = False
                sub = me[0] & 0x07
                if sub in (1, 2):
                    ew_dir = (me[1] >> 2) & 1
                    ew_raw = ((me[1] & 0x03) << 8) | me[2]
                    ns_dir = (me[3] >> 7) & 1
                    ns_raw = ((me[3] & 0x7F) << 3) | ((me[4] >> 5) & 0x07)
                    if ew_raw > 0 and ns_raw > 0:
                        mul = 4.0 if sub == 2 else 1.0
                        v_ew = (ew_raw - 1) * mul * (-1.0 if ew_dir else 1.0)
                        v_ns = (ns_raw - 1) * mul * (-1.0 if ns_dir else 1.0)
                        ac.speed_kt = round(math.hypot(v_ew, v_ns), 1)
                        ac.speed_type = "地速"
                        hdg = math.degrees(math.atan2(v_ew, v_ns)) % 360.0
                        ac.heading_deg = round(hdg, 1)
                elif sub in (3, 4):
                    if (me[1] >> 2) & 1:
                        hdg_raw = ((me[1] & 0x03) << 8) | me[2]
                        ac.heading_deg = round(hdg_raw * 360.0 / 1024.0, 1)
                    as_raw = ((me[3] & 0x7F) << 3) | ((me[4] >> 5) & 0x07)
                    if as_raw > 0:
                        mul = 4.0 if sub == 4 else 1.0
                        ac.speed_kt = round((as_raw - 1) * mul, 1)
                        ac.speed_type = "真空速" if ((me[3] >> 7) & 1) else "指示空速"

                # Vertical rate (bits 69..77 -> me[4..5])
                vr_sign = (me[4] >> 3) & 1
                vr_raw = ((me[4] & 0x07) << 6) | ((me[5] >> 2) & 0x3F)
                if vr_raw > 0:
                    vr = (vr_raw - 1) * 64
                    ac.vrate_fpm = -vr if vr_sign else vr

            # --- TC 28: Aircraft Status (Emergency / Squawk) ---
            elif tc == 28:
                sub = me[0] & 0x07
                if sub == 1:
                    emg = (me[1] >> 5) & 0x07
                    ac.emergency = _EMERGENCY_NAMES.get(emg, "正常")
                    # 13-bit Mode-A identity code packed across me[1..2]
                    id13 = ((me[1] & 0x1F) << 8) | me[2]
                    if id13 != 0:
                        # Gillham/Mode-A bit extraction: C1 A1 C2 A2 C4 A4 0 B1 D1 B2 D2 B4 D4
                        c1 = (id13 >> 12) & 1
                        a1 = (id13 >> 11) & 1
                        c2 = (id13 >> 10) & 1
                        a2 = (id13 >> 9) & 1
                        c4 = (id13 >> 8) & 1
                        a4 = (id13 >> 7) & 1
                        b1 = (id13 >> 5) & 1
                        d1 = (id13 >> 4) & 1
                        b2 = (id13 >> 3) & 1
                        d2 = (id13 >> 2) & 1
                        b4 = (id13 >> 1) & 1
                        d4 = id13 & 1
                        a_d = (a4 << 2) | (a2 << 1) | a1
                        b_d = (b4 << 2) | (b2 << 1) | b1
                        c_d = (c4 << 2) | (c2 << 1) | c1
                        d_d = (d4 << 2) | (d2 << 1) | d1
                        ac.squawk = f"{a_d}{b_d}{c_d}{d_d}"

            # --- TC 29: Target State & Status (MCP Selected Altitude) ---
            elif tc == 29:
                sub = (me[0] >> 1) & 0x03
                if sub == 1:
                    alt_raw = ((me[1] & 0x7F) << 4) | ((me[2] >> 4) & 0x0F)
                    if alt_raw > 0:
                        ac.target_alt_ft = (alt_raw - 1) * 32

        return True

    def get_snapshot(
        self,
        max_age_sec: float = 300.0,
        home_lat: float | None = None,
        home_lon: float | None = None,
    ) -> dict:
        """Return thread-safe snapshot of tracked aircraft + live decoder stats."""
        now = time.time()
        with self._lock:
            cutoff_rate = now - 5.0
            fps = sum(1 for t in self._recent_ts if t >= cutoff_rate) / 5.0
            active_60 = 0
            positioned_cnt = 0
            max_range_km = 0.0
            rows = []
            for ac in self._aircraft.values():
                age = max(0.0, now - ac.last_seen_t)
                if age > max_age_sec:
                    continue
                if age <= 60.0:
                    active_60 += 1
                dist_km = None
                if ac.lat is not None and ac.lon is not None:
                    positioned_cnt += 1
                    if home_lat is not None and home_lon is not None:
                        dist_km = round(haversine_km(home_lat, home_lon, ac.lat, ac.lon), 1)
                        if dist_km > max_range_km:
                            max_range_km = dist_km
                rows.append({
                    "icao": ac.icao,
                    "country": ac.country,
                    "callsign": ac.callsign,
                    "airline": ac.airline,
                    "category": ac.category,
                    "alt_ft": ac.alt_ft,
                    "alt_m": int(round(ac.alt_ft * 0.3048)) if ac.alt_ft is not None else None,
                    "alt_source": ac.alt_source,
                    "target_alt_ft": ac.target_alt_ft,
                    "speed_kt": ac.speed_kt,
                    "speed_kmh": int(round(ac.speed_kt * 1.852)) if ac.speed_kt is not None else None,
                    "speed_type": ac.speed_type,
                    "heading_deg": ac.heading_deg,
                    "heading_cn": compass_dir_cn(ac.heading_deg) if ac.heading_deg is not None else "",
                    "vrate_fpm": ac.vrate_fpm,
                    "lat": ac.lat,
                    "lon": ac.lon,
                    "dist_km": dist_km,
                    "trail": list(ac.trail),
                    "on_ground": ac.on_ground,
                    "squawk": ac.squawk,
                    "emergency": ac.emergency,
                    "msgs": ac.msgs,
                    "snr_db": ac.snr_db,
                    "age_s": round(age, 1),
                    "first_seen_str": datetime.fromtimestamp(ac.first_seen_t).strftime("%H:%M:%S") if ac.first_seen_t else "-",
                    "last_seen_str": datetime.fromtimestamp(ac.last_seen_t).strftime("%H:%M:%S") if ac.last_seen_t else "-",
                    "last_raw_hex": ac.last_raw_hex,
                    "last_tc": ac.last_tc,
                })
            # Sort: recently seen active aircraft first (within 60s sorted by msgs desc, then stale)
            rows.sort(key=lambda r: (0 if r["age_s"] <= 60.0 else 1, -r["msgs"], r["age_s"]))
            return {
                "enabled": self.enabled,
                "ready": self.enabled and self._last_sr >= 1_950_000 and abs(self._last_fc_hz - 1_090_000_000) <= 1_200_000,
                "sample_rate": self._last_sr,
                "center_mhz": self._last_fc_hz / 1e6 if self._last_fc_hz else 0.0,
                "active_count": active_60,
                "positioned_count": positioned_cnt,
                "max_range_km": round(max_range_km, 1),
                "total_aircraft": len(self._aircraft),
                "total_frames": self._total_frames,
                "fixed_1bit": self._total_fixed_1bit,
                "frames_per_sec": round(fps, 1),
                "aircraft": rows,
            }

    def export_csv(self, out_path: Path) -> int:
        snap = self.get_snapshot(max_age_sec=86_400.0)
        rows = snap["aircraft"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow([
                "ICAO地址", "航班号/呼号", "航空公司", "归属地", "机型类别",
                "高度(m)", "高度(ft)", "速度(km/h)", "速度(kt)", "航向(°)",
                "升降率(ft/min)", "纬度", "经度", "应答机", "状态",
                "帧数", "SNR(dB)", "首次发现", "最近更新", "最新原始帧(HEX)",
            ])
            for r in rows:
                w.writerow([
                    r["icao"],
                    r["callsign"],
                    r["airline"],
                    r["country"],
                    r["category"],
                    r["alt_m"] if r["alt_m"] is not None else "",
                    r["alt_ft"] if r["alt_ft"] is not None else "",
                    r["speed_kmh"] if r["speed_kmh"] is not None else "",
                    r["speed_kt"] if r["speed_kt"] is not None else "",
                    r["heading_deg"] if r["heading_deg"] is not None else "",
                    r["vrate_fpm"] if r["vrate_fpm"] is not None else "",
                    f"{r['lat']:.5f}" if r["lat"] is not None else "",
                    f"{r['lon']:.5f}" if r["lon"] is not None else "",
                    r["squawk"],
                    "地面" if r["on_ground"] else r["emergency"],
                    r["msgs"],
                    f"{r['snr_db']:.1f}",
                    r["first_seen_str"],
                    r["last_seen_str"],
                    r["last_raw_hex"],
                ])
        return len(rows)

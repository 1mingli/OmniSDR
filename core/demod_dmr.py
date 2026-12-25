# -*- coding: utf-8 -*-
"""Zero-VB-Cable Real-Time DMR Decoder (TCP -> dsd-fme -> UDP) + High-Precision Offline RANSAC Decoder.

Live Mode:
  - Streams clock-rate-corrected 48 kHz int16 discriminator PCM via local TCP to a persistent
    dsd-fme.exe child process (-fs -i tcp:127.0.0.1:<port> -o udp:127.0.0.1:<udp_port>).
  - Receives synthesized 8 kHz stereo/mono int16 PCM back over UDP, upsamples 6x -> 48 kHz
    and delivers directly to the app's audio output and live recorder!
  - Parses dsd-fme stderr in real time for CC, Slot, SRC, TGT, Call Type, and Encrypted status
    (dsd-fme natively mutes encrypted frames; we strictly never attempt decryption).

Offline Triggered-Recording Mode:
  - Uses our proven carrier-recentering + adaptive matched filtering + RANSAC symbol-clock lock +
    RRC dibit .bin -> dsd-fme (-o udp -w) pipeline for ultra-low-error saved WAV files!
"""

import os
import queue
import re
import shutil
import socket
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .amr_classifier import H_RRC10, P_DATA, P_DATA_N, P_MS_DATA_N, SYNC_EK, SYNC_KERN, bptc_196_96_decode, decode_golay
from .paths import APP_DIR

TMP_DIR = APP_DIR / "_tmp"


def _locate_dsd_exe() -> tuple[Path, Path]:
    """Locate dsd-fme executable via env var, project-local tools/, parent workspace tools/, or PATH."""
    env_val = os.environ.get("OMNISDR_DSD_FME") or os.environ.get("DSD_FME_PATH")
    candidates: list[Path] = []
    if env_val:
        p = Path(env_val)
        candidates.append(p / "dsd-fme.exe" if p.is_dir() else p)

    candidates.extend([
        APP_DIR / "tools" / "dsd-fme" / "dsd-fme.exe",
        APP_DIR / "tools" / "dsd-fme" / "dsd-fme-portable" / "dsd-fme" / "dsd-fme.exe",
        APP_DIR / "bin" / "dsd-fme.exe",
        APP_DIR.parent / "tools" / "dsd-fme" / "dsd-fme-portable" / "dsd-fme" / "dsd-fme.exe",
        APP_DIR.parent / "tools" / "dsd-fme" / "dsd-fme.exe",
    ])
    for cand in candidates:
        if cand.is_file():
            return cand.parent, cand

    which = shutil.which("dsd-fme") or shutil.which("dsd-fme.exe")
    if which:
        wp = Path(which).resolve()
        return wp.parent, wp

    default_dir = APP_DIR / "tools" / "dsd-fme"
    return default_dir, default_dir / "dsd-fme.exe"


DSD_DIR, DSD_EXE = _locate_dsd_exe()

DATA_TYPES = {
    0: "PI_HEADER", 1: "VOICE_LC_HEADER", 2: "TERMINATOR_LC", 3: "CSBK",
    4: "MBC_HEADER", 5: "MBC_CONT", 6: "DATA_HEADER", 7: "RATE_12_DATA",
    8: "RATE_34_DATA", 9: "IDLE", 10: "RATE_1_DATA",
}

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_RE_CC = re.compile(r"Color Code=(\d+)")
_RE_CALL = re.compile(r"(?:SLOT\s+(\d)\s+)?TGT=(\d+)\s+SRC=(\d+)\s*(.*)", re.IGNORECASE)
_RE_PI_ALG = re.compile(r"ALG(?:\s+ID)?[:=\s]+([0-9A-Fa-f]{2})\b", re.IGNORECASE)
_RE_SLOT_TXT = re.compile(r"\bSlot\s+([12])\b", re.IGNORECASE)


def to_cygwin_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/cygdrive/{s[0].lower()}{s[2:]}"
    return s


def _free_port(sock_type=socket.SOCK_STREAM) -> int:
    with socket.socket(socket.AF_INET, sock_type) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LiveDmrDecoder:
    """Persistent real-time DMR voice & telemetry decoder bridging Python <-> dsd-fme over localhost."""

    def __init__(self, on_audio_48k: Callable[[np.ndarray], None] | None = None):
        self.on_audio_48k = on_audio_48k
        # Full ETSI 12.5 kHz DMR channel passband (+-6.25 kHz) + post-discriminator anti-spike LPF (7.5 kHz)
        self.taps_ch = signal.firwin(101, 6250.0, fs=48_000).astype(np.float32)
        self.zi_ch = np.zeros(len(self.taps_ch) - 1, dtype=np.complex64)
        self.taps_bb = signal.firwin(31, 7500.0, fs=48_000).astype(np.float32)
        self.zi_bb = np.zeros(len(self.taps_bb) - 1, dtype=np.float32)
        self.prev_iq = np.complex64(1.0 + 0.0j)
        self.dc_est = 0.0
        self._dc_init = False
        self._last_sq_open_t = 0.0

        # Closed-loop adaptive DMR symbol-clock tracker & phase-continuous resampler
        # Compensates RTL-SDR crystal clock drift (e.g. +110 ppm) so dsd-fme never slips out of eye center!
        self.clock_ppm = 0.0
        self._resamp_pos = 1.0
        self._resamp_prev = 0.0
        self._clk_chunks: list[np.ndarray] = []
        self._clk_len = 0
        self._last_clk_t = 0.0
        self._clk_interval_s = 0.85

        self._running = False
        self._starting = False
        self._proc: subprocess.Popen | None = None
        self._tcp_srv: socket.socket | None = None
        self._tcp_conn: socket.socket | None = None
        self._udp_sock: socket.socket | None = None
        self._conn_lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._tx_q: queue.Queue = queue.Queue(maxsize=24)
        self._tx_drops = 0
        self._threads: list[threading.Thread] = []

        self.telemetry = {
            "sync": False,
            "cc": -1,
            "slot": "-",
            "frame_type": "待机",
            "src": "-",
            "tgt": "-",
            "call_type": "等待同步",
            "encrypted": False,
            "enc_status": "unknown",  # unknown | idle | detecting | clear | encrypted
            "alg_info": "",
            "clock_ppm": 0.0,
            "last_rx_time": 0.0,
        }
        self._telem_lock = threading.Lock()

    @property
    def is_available(self) -> bool:
        return DSD_EXE.exists()

    def get_telemetry(self) -> dict:
        with self._telem_lock:
            d = dict(self.telemetry)
        if time.time() - d["last_rx_time"] > 3.0:
            d["sync"] = False
        return d

    def reset_dsp(self):
        self.zi_ch[:] = 0.0
        self.zi_bb[:] = 0.0
        self.prev_iq = np.complex64(1.0 + 0.0j)
        self.dc_est = 0.0
        self._dc_init = False
        self._last_sq_open_t = 0.0
        self._resamp_pos = 1.0
        self._resamp_prev = 0.0
        self._clk_chunks = []
        self._clk_len = 0
        self._last_clk_t = 0.0
        self._clk_interval_s = 0.85
        with self._telem_lock:
            self.telemetry.update({
                "sync": False, "cc": -1, "slot": "-", "frame_type": "待机",
                "src": "-", "tgt": "-", "call_type": "等待 DMR 同步...",
                "encrypted": False, "enc_status": "unknown", "alg_info": "",
                "clock_ppm": round(self.clock_ppm, 1),
            })

    def ensure_started_async(self):
        """Non-blocking launch/restart of dsd-fme in background so GUI & DSP threads NEVER stall."""
        if not self.is_available:
            return
        if self._running and self._proc is not None and self._proc.poll() is None:
            return
        with self._start_lock:
            if self._starting:
                return
            self._starting = True
        threading.Thread(target=self._bg_start, name="DmrStarter", daemon=True).start()

    def _bg_start(self):
        try:
            if self._running:
                self.stop()
            self.start()
        finally:
            with self._start_lock:
                self._starting = False

    def start(self) -> bool:
        if self._running or not self.is_available:
            return self._running
        try:
            tcp_port = _free_port(socket.SOCK_STREAM)
            udp_port = _free_port(socket.SOCK_DGRAM)

            self._tcp_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._tcp_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._tcp_srv.bind(("127.0.0.1", tcp_port))
            self._tcp_srv.listen(1)
            self._tcp_srv.settimeout(0.5)

            self._udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._udp_sock.bind(("127.0.0.1", udp_port))
            self._udp_sock.settimeout(0.2)

            while not self._tx_q.empty():
                try:
                    self._tx_q.get_nowait()
                except queue.Empty:
                    break

            self._running = True
            t_acc = threading.Thread(target=self._accept_loop, name="DmrTcpAccept", daemon=True)
            t_tx = threading.Thread(target=self._tx_loop, name="DmrTcpSend", daemon=True)
            t_udp = threading.Thread(target=self._udp_recv_loop, name="DmrUdpRecv", daemon=True)
            t_acc.start()
            t_tx.start()
            t_udp.start()
            self._threads = [t_acc, t_tx, t_udp]

            env = dict(os.environ)
            env["PATH"] = f"{DSD_DIR};{env.get('PATH', '')}"
            creationflags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
            self._proc = subprocess.Popen(
                [
                    str(DSD_EXE),
                    "-fs",
                    "-i", f"tcp:127.0.0.1:{tcp_port}",
                    "-o", f"udp:127.0.0.1:{udp_port}",
                ],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
            t_log = threading.Thread(target=self._log_loop, name="DmrLogParse", daemon=True)
            t_log.start()
            self._threads.append(t_log)
            return True
        except Exception:
            self.stop()
            return False

    def stop(self):
        self._running = False
        try:
            self._tx_q.put_nowait(None)
        except queue.Full:
            pass
        with self._conn_lock:
            if self._tcp_conn:
                try:
                    self._tcp_conn.close()
                except Exception:
                    pass
                self._tcp_conn = None
        if self._proc:
            try:
                self._proc.kill()
                self._proc.wait(timeout=0.6)
            except Exception:
                pass
            self._proc = None
        for s in (self._tcp_srv, self._udp_sock):
            if s:
                try:
                    s.close()
                except Exception:
                    pass
        self._tcp_srv = None
        self._udp_sock = None

    def _accept_loop(self):
        while self._running and self._tcp_srv:
            try:
                conn, _ = self._tcp_srv.accept()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.settimeout(0.8)
                with self._conn_lock:
                    if self._tcp_conn:
                        try:
                            self._tcp_conn.close()
                        except Exception:
                            pass
                    self._tcp_conn = conn
            except socket.timeout:
                continue
            except Exception:
                break

    def _tx_loop(self):
        """Dedicated non-blocking TCP sender so dsd-fme backpressure NEVER stalls the DSP/UI threads."""
        while self._running:
            try:
                payload = self._tx_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if payload is None or not self._running:
                break
            with self._conn_lock:
                conn = self._tcp_conn
            if conn is None:
                continue
            try:
                conn.sendall(payload)
            except Exception:
                with self._conn_lock:
                    if self._tcp_conn is conn:
                        try:
                            conn.close()
                        except Exception:
                            pass
                        self._tcp_conn = None

    def _udp_recv_loop(self):
        prev_s = 0.0
        # Coalesce 20ms UDP packets into 60ms WAVEHDR chunks + 180ms burst-start jitter pre-buffer
        # (3 separate 60ms hardware buffers queued at speech start -> immune to USB/FEC micro-jitter!)
        pending: list[np.ndarray] = []
        pending_len = 0
        in_burst = False
        last_pkt_t = 0.0
        PREBUF_SAMPLES = 8640   # 180 ms @ 48 kHz pre-buffer at start of speech burst (3 x 60 ms)
        CHUNK_SAMPLES = 2880    # 60 ms @ 48 kHz steady-state delivery (matches 1 DMR voice burst)
        BURST_END_S = 0.45      # Match push_iq48 squelch hang so 1-2 frame FEC dips don't re-prebuffer

        def flush_pending(force_tail: bool = False):
            nonlocal pending, pending_len
            if pending_len <= 0:
                return
            buf = np.concatenate(pending) if len(pending) > 1 else pending[0]
            pos = 0
            n = len(buf)
            # Emit discrete 60ms chunks so WaveOutPlayer builds a multi-WAVEHDR ring cushion
            while n - pos >= CHUNK_SAMPLES:
                if self.on_audio_48k is not None:
                    self.on_audio_48k(buf[pos : pos + CHUNK_SAMPLES])
                pos += CHUNK_SAMPLES
            if force_tail and pos < n:
                if self.on_audio_48k is not None:
                    self.on_audio_48k(buf[pos:])
                pos = n
            if pos < n:
                rem = buf[pos:]
                pending = [rem]
                pending_len = len(rem)
            else:
                pending = []
                pending_len = 0

        if self._udp_sock:
            self._udp_sock.settimeout(0.06)

        while self._running and self._udp_sock:
            try:
                data, _ = self._udp_sock.recvfrom(4096)
            except socket.timeout:
                idle_s = time.monotonic() - last_pkt_t
                if pending_len > 0 and idle_s >= 0.12:
                    flush_pending(force_tail=True)
                if in_burst and idle_s >= BURST_END_S:
                    in_burst = False
                continue
            except Exception:
                break
            if not data:
                continue
            now_m = time.monotonic()
            if (now_m - last_pkt_t) >= BURST_END_S:
                in_burst = False
            last_pkt_t = now_m

            # dsd-fme -fs -o udp sends 640 bytes = 160 stereo int16 samples @ 8 kHz (L=TS1, R=TS2)
            if len(data) == 640 or (len(data) % 4 == 0 and len(data) <= 1280 and len(data) != 1280):
                arr = np.frombuffer(data, dtype=np.int16).reshape(-1, 2).astype(np.float32)
                l_act = float(np.max(np.abs(arr[:, 0]))) > 16.0
                r_act = float(np.max(np.abs(arr[:, 1]))) > 16.0
                mix = 0.55 if (l_act and r_act) else 0.92
                mono8k = (mix * (arr[:, 0] + arr[:, 1])) / 32768.0
            elif len(data) == 1280:
                f_try = np.frombuffer(data, dtype=np.float32)
                if np.all(np.isfinite(f_try)) and float(np.max(np.abs(f_try))) <= 5.0:
                    arr = f_try.reshape(-1, 2)
                    mono8k = 0.85 * (arr[:, 0] + arr[:, 1])
                else:
                    arr = np.frombuffer(data, dtype=np.int16).reshape(-1, 2).astype(np.float32)
                    mono8k = 0.85 * (arr[:, 0] + arr[:, 1]) / 32768.0
            else:
                mono8k = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0

            if len(mono8k) == 0:
                continue
            # Smooth 6x linear upsample 8 kHz -> 48 kHz
            ext = np.empty(len(mono8k) + 1, dtype=np.float32)
            ext[0] = prev_s
            ext[1:] = mono8k
            prev_s = float(mono8k[-1])
            x_old = np.arange(len(ext), dtype=np.float32)
            x_new = np.linspace(0.0, len(mono8k), len(mono8k) * 6, endpoint=False, dtype=np.float32)
            aud48 = np.clip(np.interp(x_new, x_old, ext), -0.98, 0.98).astype(np.float32)

            pending.append(aud48)
            pending_len += len(aud48)
            if not in_burst:
                if pending_len >= PREBUF_SAMPLES:
                    in_burst = True
                    flush_pending()
            else:
                if pending_len >= CHUNK_SAMPLES:
                    flush_pending()

    def _parse_log_line(self, raw_line: str, now: float | None = None):
        """Parse a single dsd-fme stdout/stderr line (ANSI-stripped) into live DMR channel telemetry."""
        if not raw_line:
            return
        line = _ANSI_RE.sub("", raw_line)
        if now is None:
            now = time.time()

        bad_fec = any(k in line for k in ("CRC ERR", "FEC ERR", "Checksum Err", "Frame Sync Err", "CACH/EMB ERR", "CACH/SYNC ERR"))
        m_cc = _RE_CC.search(line)
        m_call = _RE_CALL.search(line)
        m_pi = _RE_PI_ALG.search(line)
        m_slot_txt = _RE_SLOT_TXT.search(line)

        has_sync = (
            ("Sync: +DMR" in line)
            or ("Sync: -DMR" in line)
            or bool(m_cc)
            or bool(m_call)
            or bool(m_pi)
        )
        is_enc_line = (
            ("Encrypted" in line)
            or ("Kenwood Scrambler" in line)
            or ("| PI " in line)
            or ("| PI\n" in line)
            or ("Protected LC" in line)
            or ("DMR PI H-" in line)
            or ("DMR PI C-" in line)
            or ("Hytera Enhanced" in line)
            or bool(m_pi)
        )

        if not (has_sync or is_enc_line or "| VC" in line):
            return

        with self._telem_lock:
            self.telemetry["sync"] = True
            self.telemetry["last_rx_time"] = now
            if m_cc:
                self.telemetry["cc"] = int(m_cc.group(1))
            if "[SLOT1]" in line:
                self.telemetry["slot"] = "TS1"
            elif "[SLOT2]" in line:
                self.telemetry["slot"] = "TS2"
            elif m_slot_txt:
                self.telemetry["slot"] = f"TS{m_slot_txt.group(1)}"

            # Frame type detection (matches dsd-fme dmr_dburst.c / dmr_bs.c labels)
            if "| VC" in line:
                self.telemetry["frame_type"] = "语音通话"
                if self.telemetry["enc_status"] in ("unknown", "idle"):
                    self.telemetry["enc_status"] = "detecting"
            elif "| VLC" in line:
                self.telemetry["frame_type"] = "语音头(VLC)"
            elif "| TLC" in line:
                self.telemetry["frame_type"] = "结束帧(TLC)"
            elif "| PI" in line or "DMR PI " in line:
                self.telemetry["frame_type"] = "加密头(PI)"
            elif "| IDLE" in line:
                if self.telemetry["frame_type"] in ("待机", "结束帧(TLC)"):
                    self.telemetry["frame_type"] = "空闲(IDLE)"
                if self.telemetry["enc_status"] == "unknown":
                    self.telemetry["enc_status"] = "idle"
            elif any(k in line for k in ("| DATA", "| R12", "| R34", "| R_1", "| CSBK", "| MBC", "| UDT")):
                self.telemetry["frame_type"] = "数据/信令"

            # Extract encryption algorithm details when present on valid PI/LC lines
            if not bad_fec:
                alg_parts = []
                if "Hytera Enhanced" in line:
                    alg_parts.append("Hytera EP")
                elif "AES-256" in line:
                    alg_parts.append("AES-256")
                elif "AES-128" in line:
                    alg_parts.append("AES-128")
                elif "RC4" in line:
                    alg_parts.append("RC4")
                elif "DES;" in line or " DES " in line:
                    alg_parts.append("DES")
                elif "Kirisun Advanced" in line:
                    alg_parts.append("Kirisun Adv")
                elif "Kirisun Universal" in line:
                    alg_parts.append("Kirisun Univ")
                elif "Kenwood Scrambler" in line:
                    alg_parts.append("Kenwood")
                if m_pi:
                    alg_hex = m_pi.group(1).upper()
                    if alg_parts:
                        self.telemetry["alg_info"] = f"{alg_parts[0]}/{alg_hex}"
                    else:
                        self.telemetry["alg_info"] = f"ALG {alg_hex}"
                elif alg_parts:
                    self.telemetry["alg_info"] = alg_parts[0]

                if is_enc_line:
                    self.telemetry["encrypted"] = True
                    self.telemetry["enc_status"] = "encrypted"

            if m_call and not bad_fec:
                if m_call.group(1):
                    self.telemetry["slot"] = f"TS{m_call.group(1)}"
                tgt_s = m_call.group(2)
                src_s = m_call.group(3)
                ctype = m_call.group(4).strip()
                self.telemetry["tgt"] = f"{tgt_s} (全呼)" if tgt_s == "16777215" else tgt_s
                self.telemetry["src"] = src_s

                # Build concise Chinese call type label
                vendor = ""
                if "Hytera" in ctype:
                    vendor = "海能达 "
                elif "Kirisun" in ctype:
                    vendor = "科立讯 "
                elif "Cap+" in ctype:
                    vendor = "Cap+ "
                elif "XPT" in ctype:
                    vendor = "XPT "

                if "Broadcast" in ctype:
                    base_type = "群呼广播"
                elif "Private" in ctype:
                    base_type = "单呼"
                elif "Group" in ctype:
                    base_type = "组呼"
                else:
                    base_type = "语音通话"
                if "Emergency" in ctype:
                    base_type = f"紧急{base_type}"

                if "Encrypted" in ctype or "Kenwood Scrambler" in ctype or is_enc_line:
                    self.telemetry["encrypted"] = True
                    self.telemetry["enc_status"] = "encrypted"
                    self.telemetry["call_type"] = f"{vendor}{base_type}"
                else:
                    self.telemetry["encrypted"] = False
                    self.telemetry["enc_status"] = "clear"
                    self.telemetry["alg_info"] = ""
                    self.telemetry["call_type"] = f"{vendor}{base_type}"

    def _log_loop(self):
        while self._running and self._proc and self._proc.stdout:
            line = self._proc.stdout.readline()
            if not line:
                break
            self._parse_log_line(line)

    def _resample_stream(self, x: np.ndarray) -> np.ndarray:
        """Phase-continuous streaming fractional resampler compensating RTL-SDR sample-clock ppm."""
        if len(x) == 0:
            return x
        step = 1.0 + self.clock_ppm * 1e-6
        if abs(self.clock_ppm) < 0.25 and abs(self._resamp_pos - 1.0) < 1e-4:
            self._resamp_prev = float(x[-1])
            return x
        ext = np.empty(len(x) + 1, dtype=np.float32)
        ext[0] = self._resamp_prev
        ext[1:] = x
        self._resamp_prev = float(x[-1])
        max_idx = float(len(ext) - 1)
        if self._resamp_pos > max_idx:
            self._resamp_pos -= float(len(x))
            return np.zeros(0, dtype=np.float32)
        n_out = int(np.floor((max_idx - self._resamp_pos) / step)) + 1
        pos = self._resamp_pos + np.arange(n_out, dtype=np.float64) * step
        i0 = np.floor(pos).astype(np.int32)
        i1 = np.minimum(i0 + 1, len(ext) - 1)
        frac = (pos - i0).astype(np.float32)
        out = ext[i0] + frac * (ext[i1] - ext[i0])
        self._resamp_pos = float(pos[-1] + step) - float(len(x))
        return out.astype(np.float32)

    def _update_clock_est(self, disc_resamp: np.ndarray, now: float):
        """Adaptive closed-loop DMR sync-spacing clock estimator (0.85s acquire -> 4.0s locked)."""
        elapsed = now - self._last_clk_t
        # During locked backoff, skip collecting samples until the final ~1.0s before the next check
        if self._last_clk_t > 0.0 and elapsed < (self._clk_interval_s - 1.05):
            return
        self._clk_chunks.append(disc_resamp)
        self._clk_len += len(disc_resamp)
        if self._clk_len > 48_000:
            # Trim oldest chunks cheaply without full-buffer reallocation
            while len(self._clk_chunks) > 1 and (self._clk_len - len(self._clk_chunks[0])) >= 42_000:
                self._clk_len -= len(self._clk_chunks.pop(0))
        if self._clk_len < 34_000 or (self._last_clk_t > 0.0 and elapsed < self._clk_interval_s):
            return
        self._last_clk_t = now
        clk_buf = np.concatenate(self._clk_chunks)[-42_000:]
        # Clear window so next estimate only observes post-correction samples
        self._clk_chunks = []
        self._clk_len = 0

        rrc = signal.lfilter(H_RRC10, 1.0, clk_buf)[40:].astype(np.float32)
        n_v = len(rrc) - 230
        if n_v < 20_000:
            return
        # Fast exact 24-tap sparse correlation at 10-sample symbol stride
        num = np.zeros(n_v, dtype=np.float32)
        den = np.zeros(n_v, dtype=np.float32)
        for k in range(24):
            sl = rrc[k * 10 : k * 10 + n_v]
            num += sl * P_DATA_N[k]
            den += sl * sl
        inv_n = np.reciprocal(np.sqrt(den + np.float32(1e-6)))
        ac = np.abs(num * inv_n)
        pks, _ = signal.find_peaks(ac, height=0.76, distance=1000)
        if len(pks) < 4:
            # Fallback to Mobile Station / Direct-Mode sync pattern if BS sync absent
            num.fill(0.0)
            for k in range(24):
                num += rrc[k * 10 : k * 10 + n_v] * P_MS_DATA_N[k]
            ac = np.abs(num * inv_n)
            pks, _ = signal.find_peaks(ac, height=0.76, distance=1000)
            if len(pks) < 4:
                return
        # Parabolic sub-sample peak refinement
        ref_pks = []
        for p in pks:
            if 0 < p < n_v - 1:
                y0, y1, y2 = float(ac[p - 1]), float(ac[p]), float(ac[p + 1])
                denom = y0 - 2.0 * y1 + y2
                off = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-6 else 0.0
                ref_pks.append(float(p) + float(np.clip(off, -0.5, 0.5)))
        errs = []
        n_p = len(ref_pks)
        for i in range(n_p):
            for j in range(i + 1, n_p):
                d = ref_pks[j] - ref_pks[i]
                if d < 10_000.0:
                    continue
                k_b = round(d / 1440.0)
                if k_b <= 0:
                    continue
                nominal = k_b * 1440.0
                if abs(d - nominal) > 8.0:
                    continue
                ppm_e = (d - nominal) / nominal * 1e6
                if abs(ppm_e) < 350.0:
                    errs.append(ppm_e)
        if len(errs) >= 4:
            med_err = float(np.median(errs))
            # Closed-loop PI step: converges within ~2s, then backs off to 4s tracking interval
            self.clock_ppm = float(np.clip(self.clock_ppm + 0.65 * med_err, -300.0, 300.0))
            self._clk_interval_s = 4.0 if abs(med_err) < 4.0 else 0.85
            with self._telem_lock:
                self.telemetry["clock_ppm"] = round(self.clock_ppm, 1)

    def push_iq48(self, iq48: np.ndarray, squelch_open: bool):
        """Convert 48 kHz complex IQ into clock-locked, rail-centered discriminator int16 PCM for dsd-fme."""
        if len(iq48) == 0:
            return
        if not self._running or (self._proc is not None and self._proc.poll() is not None):
            self.ensure_started_async()
            return
        if self._tcp_conn is None:
            return

        now = time.time()
        if squelch_open:
            self._last_sq_open_t = now
        # 450 ms squelch hang-time so brief fading dips never inject zeros that break DMR superframe sync!
        active = squelch_open or ((now - self._last_sq_open_t) <= 0.45)

        if not active:
            self._dc_init = False
            self._clk_chunks = []
            self._clk_len = 0
            payload = bytes(len(iq48) * 2)
        else:
            iq_f, self.zi_ch = signal.lfilter(self.taps_ch, 1.0, iq48, zi=self.zi_ch)
            x = np.empty(len(iq_f) + 1, dtype=np.complex64)
            x[0] = self.prev_iq
            x[1:] = iq_f
            self.prev_iq = iq_f[-1]
            disc = np.angle(x[1:] * np.conj(x[:-1])) * np.float32(48_000.0 / (2.0 * np.pi))
            disc = np.clip(disc, -7500.0, 7500.0).astype(np.float32)
            # Anti-spike 7.5 kHz baseband LPF (removes nonlinear FM click noise without double-RRC!)
            disc, self.zi_bb = signal.lfilter(self.taps_bb, 1.0, disc, zi=self.zi_bb)

            # Outer-rail midpoint DC centering (stable on bimodal 4FSK; avoids np.median +-400 Hz cliff jumps!)
            amp = np.abs(iq_f)
            p95_a = float(np.percentile(amp, 95))
            act_m = amp > (p95_a * 0.25)
            d_act = disc[act_m] if int(np.sum(act_m)) > 200 else disc
            p3, p97 = np.percentile(d_act, (3, 97))
            rail_mid = 0.5 * (float(p97) + float(p3))
            if not self._dc_init:
                self.dc_est = rail_mid
                self._dc_init = True
            else:
                self.dc_est = 0.94 * self.dc_est + 0.06 * rail_mid
            disc_c = (disc - self.dc_est).astype(np.float32)

            # Phase-continuous symbol-clock resampling + closed-loop sync spacing lock
            disc_rs = self._resample_stream(disc_c)
            if len(disc_rs) == 0:
                return
            self._update_clock_est(disc_rs, now)

            # Scale ±1944 Hz -> ~±7800 int16 (sweet spot for dsd-fme C4FM/4FSK slicer)
            pcm = np.clip(disc_rs * 4.0, -32000.0, 32000.0).astype(np.int16)
            payload = pcm.tobytes()

        # Non-blocking enqueue (drop oldest if dsd-fme ever lags -> DSP/GUI NEVER freezes!)
        try:
            self._tx_q.put_nowait(payload)
        except queue.Full:
            self._tx_drops += 1
            try:
                self._tx_q.get_nowait()
                self._tx_q.put_nowait(payload)
            except Exception:
                pass


def decode_dmr_episode_offline(iq48: np.ndarray, peak_snr_db: float, wav_out: Path, tag: str) -> dict | None:
    """High-precision offline DMR decoder (RANSAC clock-locked RRC .bin -> dsd-fme -o udp -w).

    Strictly enforces majority-vote Privacy=0 compliance check before exporting audio!
    """
    if len(iq48) < 9600 or not DSD_EXE.exists():
        return None

    # Fine carrier centering
    disc0 = np.angle(iq48[1:] * np.conj(iq48[:-1])) * (48_000.0 / (2.0 * np.pi))
    amp0 = np.abs(iq48)
    act0 = amp0 > (np.percentile(amp0, 95) * 0.35)
    dc0 = float(np.median(disc0[act0[1:]])) if np.sum(act0) > 1000 else 0.0
    if abs(dc0) < 2500.0:
        t_ax = np.arange(len(iq48), dtype=np.float64) / 48_000.0
        iq48 = (iq48 * np.exp(-1j * 2 * np.pi * dc0 * t_ax)).astype(np.complex64)

    bw_hz = 4500.0 if peak_snr_db < 18.0 else 6250.0
    taps = signal.firwin(121, bw_hz, fs=48_000).astype(np.float32)
    iq_f = signal.lfilter(taps, 1.0, iq48)[60:]
    disc = np.clip(np.angle(iq_f[1:] * np.conj(iq_f[:-1])) * (48_000.0 / (2.0 * np.pi)), -7500, 7500).astype(np.float32)
    amp = np.abs(iq_f)
    act = amp > (np.percentile(amp, 95) * 0.30)
    d_act = disc[act[1:]] if np.sum(act) > 1500 else disc
    dc = 0.5 * (float(np.percentile(d_act, 97)) + float(np.percentile(d_act, 3)))
    rrc = signal.lfilter(H_RRC10, 1.0, disc - dc)[40:]
    corr = np.correlate(rrc, SYNC_KERN, "valid") / np.sqrt(np.correlate(rrc ** 2, SYNC_EK, "valid") + 1e-6)
    thr = 0.78 if peak_snr_db < 18.0 else 0.84
    data_idx, _ = signal.find_peaks(corr, height=thr, distance=1000)
    voice_idx, _ = signal.find_peaks(-corr, height=thr, distance=1000)
    if len(data_idx) < 5 and len(voice_idx) < 2:
        return None

    ccs, priv_votes, src_votes, dst_votes = Counter(), Counter(), Counter(), Counter()
    pi_cnt = 0
    for pos in data_idx:
        if pos < 540 or pos + 780 > len(rrc):
            continue
        ss = rrc[pos : pos + 240 : 10]
        hi3 = float(np.median(ss[P_DATA == 3.0]))
        lo3 = float(np.median(ss[P_DATA == -3.0]))
        m0 = 0.5 * (hi3 + lo3)
        st1 = (hi3 - lo3) / 6.0
        if st1 < 80.0:
            continue

        def s2db(v):
            return 0b01 if v >= m0 + 2 * st1 else (0b00 if v >= m0 else (0b10 if v >= m0 - 2 * st1 else 0b11))

        w20 = 0
        for sv in np.concatenate([rrc[pos - 50 : pos : 10], rrc[pos + 240 : pos + 290 : 10]]):
            w20 = (w20 << 2) | s2db(sv)
        d8, errs = decode_golay(w20)
        if errs <= 2:
            cc = (d8 >> 4) & 0xF
            dt = d8 & 0xF
            ccs[cc] += 1
            if dt in (0, 1, 2):
                b196 = np.empty(196, dtype=np.uint8)
                for j, sv in enumerate(np.concatenate([rrc[pos - 540 : pos - 50 : 10], rrc[pos + 290 : pos + 780 : 10]])):
                    db = s2db(sv)
                    b196[2 * j] = (db >> 1) & 1
                    b196[2 * j + 1] = db & 1
                pay = bptc_196_96_decode(b196)
                if dt == 0:
                    pi_cnt += 1
                else:
                    priv = bool((pay[2] >> 6) & 1)
                    dst = (pay[3] << 16) | (pay[4] << 8) | pay[5]
                    src = (pay[6] << 16) | (pay[7] << 8) | pay[8]
                    priv_votes[priv] += 1
                    if src > 0:
                        src_votes[src] += 1
                    if dst > 0:
                        dst_votes[dst] += 1

    encrypted = (pi_cnt >= 2) or (priv_votes[True] > priv_votes[False] and priv_votes[True] >= 2)
    top_cc = ccs.most_common(1)[0][0] if ccs else -1
    top_src = src_votes.most_common(1)[0][0] if src_votes else "unknown"
    top_dst = dst_votes.most_common(1)[0][0] if dst_votes else None
    res = {
        "type": "DMR", "cc": top_cc, "src": top_src, "dst": top_dst,
        "encrypted": encrypted, "exported_wav": None, "dur_s": 0.0, "aerr": -1,
    }
    if encrypted or top_cc < 0 or len(voice_idx) < 2:
        return res

    # RANSAC linear symbol-clock fit
    all_pks = np.sort(np.concatenate([data_idx, voice_idx]))
    sps_e = 10.0012
    ic = float(all_pks[0])
    if len(all_pks) >= 6:
        best_in = -1
        best_fit = (1440.17, float(all_pks[0]))
        for anchor in all_pks[: min(30, len(all_pks))]:
            s_idx = np.round((all_pks - anchor) / 1440.17)
            m = np.abs(all_pks - (anchor + s_idx * 1440.17)) < 16.0
            if np.sum(m) > best_in and len(np.unique(s_idx[m])) >= 3:
                slope, ic_c = np.polyfit(s_idx[m], all_pks[m].astype(np.float64), 1)
                if 9.99 < slope / 144.0 < 10.01:
                    best_in = int(np.sum(m))
                    best_fit = (slope, ic_c)
        sps_e = best_fit[0] / 144.0
        ic = best_fit[1]

    n_syms = int((len(rrc) - 20 - (ic % sps_e)) / sps_e)
    syms = np.interp((ic % sps_e) + np.arange(n_syms, dtype=np.float64) * sps_e, np.arange(len(rrc), dtype=np.float64), rrc)
    hi3_l, lo3_l = [], []
    for pk in all_pks:
        sgn = 1.0 if corr[pk] > 0 else -1.0
        si = int(round((pk - (ic % sps_e)) / sps_e))
        if si >= 0 and si + 24 <= len(syms):
            sv = syms[si : si + 24] * sgn
            hi3_l.append(sv[P_DATA == 3.0])
            lo3_l.append(sv[P_DATA == -3.0])
    if not hi3_l or not lo3_l:
        return res
    hi3 = float(np.median(np.concatenate(hi3_l)))
    lo3 = float(np.median(np.concatenate(lo3_l)))
    m0 = 0.5 * (hi3 + lo3)
    st1 = (hi3 - lo3) / 6.0
    dibits = np.where(syms >= m0 + 2 * st1, 1, np.where(syms >= m0, 0, np.where(syms >= m0 - 2 * st1, 2, 3))).astype(np.uint8)

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    bin_tmp = TMP_DIR / f"dmr_{tag}.bin"
    bin_tmp.write_bytes(dibits.tobytes())
    if wav_out.exists():
        wav_out.unlink()
    env = dict(os.environ)
    env["PATH"] = f"{DSD_DIR};{env.get('PATH', '')}"
    creationflags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    p = subprocess.run(
        [str(DSD_EXE), "-fs", "-i", to_cygwin_path(bin_tmp), "-o", "udp:127.0.0.1:23456", "-w", to_cygwin_path(wav_out)],
        env=env, capture_output=True, text=True, creationflags=creationflags,
    )
    bin_tmp.unlink(missing_ok=True)
    aerr = -1
    for ln in (p.stdout + "\n" + p.stderr).splitlines():
        if "Total audio errors:" in ln:
            try:
                aerr = int(ln.split(":")[1].strip())
            except Exception:
                pass
    if wav_out.exists() and wav_out.stat().st_size > 1000:
        sr_w, dat_w = wavfile.read(wav_out)
        dur_w = len(dat_w) / sr_w
        pk_w = int(np.max(np.abs(dat_w)))
        nz = float(np.mean(dat_w != 0) * 100.0)
        if dur_w >= 0.4 and pk_w > 200 and nz > 5.0:
            res["exported_wav"] = str(wav_out)
            res["dur_s"] = round(dur_w, 2)
            res["aerr"] = aerr
            return res
    if wav_out.exists():
        wav_out.unlink(missing_ok=True)
    return res

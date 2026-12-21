# -*- coding: utf-8 -*-
"""
engine.py - LÕI XỬ LÝ của Video Tool Pro v3 (KHÔNG phụ thuộc giao diện).

Gồm: SRT, FFmpeg, dịch DeepSeek, Whisper, Demucs, Edge-TTS (TTSBuilder), Smart Sync, ASS + render, Pipeline.
Được dùng chung bởi:
    app.py           - giao diện CustomTkinter (from engine import *)
    editor_core.py   - Audio Editor (PySide6): chỉ import engine, không kéo theo tkinter/customtkinter/PIL.

Lệnh phụ (chạy trong thư mục chứa engine.py):
    python engine.py azure-set <vùng>   lưu khóa Azure Speech (TTS dự phòng khi Edge-TTS hỏng) vd: southeastasia
    python engine.py cleanup [ngày] [--dry]   dọn phần nặng, tạo lại được, của video không dùng quá <ngày> (mặc định 60)
    python engine.py logs               in đường dẫn file nhật ký lỗi
Biến môi trường: VTP_HOME (thư mục dữ liệu), VTP_FFMPEG_DIR (thư mục ffmpeg), AZURE_TTS_KEY/REGION,
settings.json: "cache_max_age_days" (0 = tắt dọn tự động), "ffmpeg_dir".
"""
import os
import sys
import site

# --- BỘ QUÉT TỰ ĐỘNG: TÌM VÀ NẠP TẤT CẢ DLL CỦA PYTORCH & NVIDIA ---
if hasattr(os, 'add_dll_directory'):
    try:
        os.add_dll_directory(os.path.dirname(os.path.abspath(__file__)))
        for sp in site.getsitepackages():
            dll_paths = [
                os.path.join(sp, "torch", "lib"),
                os.path.join(sp, "nvidia", "cublas", "bin"),
                os.path.join(sp, "nvidia", "cudnn", "bin")
            ]
            for p in dll_paths:
                if os.path.exists(p):
                    os.add_dll_directory(p)
                    os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass
# ------------------------------------------------------------------
import re
import json
import time
import wave
import base64
import shutil
import random
import hashlib
import asyncio
import socket
import threading
import subprocess
from pathlib import Path

import numpy as np

try:
    from num2words import num2words
except ImportError:
    num2words = None

APP_NAME = "Video Tool Pro v3"
APP_DIR = Path(os.environ.get("VTP_HOME") or (Path.home() / ".video_tool_pro"))
WORK_ROOT = APP_DIR / "work"
SETTINGS_FILE = APP_DIR / "settings.json"
TTS_SR = 24000
MIX_SR = 44100
IS_WIN = os.name == "nt"
NO_WINDOW = subprocess.CREATE_NO_WINDOW if IS_WIN else 0

class Cancelled(Exception):
    """Người dùng bấm Hủy."""

# ============================================================ NHẬT KÝ LỖI RA FILE
import logging
import logging.handlers

LOG_DIR = APP_DIR / "logs"
LOG_FILE = LOG_DIR / "app.log"
log = logging.getLogger("vtp")


def setup_logging():
    """Ghi nhật ký xoay vòng (1MB x 4 file) vào ~/.video_tool_pro/logs/app.log. Gọi nhiều lần cũng an toàn."""
    if log.handlers:
        return LOG_FILE
    log.setLevel(logging.DEBUG)
    log.propagate = False
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        h = logging.handlers.RotatingFileHandler(LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S"))
        log.addHandler(h)
    except OSError:
        log.addHandler(logging.NullHandler())
    return LOG_FILE


def swallow(where=""):
    """Dùng trong `except` cố ý bỏ qua lỗi: vẫn ghi dấu vết (kèm traceback) để chẩn đoán sau."""
    log.debug("bỏ qua lỗi tại %s", where, exc_info=True)


def log_exception(where=""):
    log.error("lỗi tại %s", where, exc_info=True)


def file_log(msg):
    log.info(str(msg).replace("\n", " ⏎ ")[:2000])


def install_excepthooks():
    """Mọi lỗi không bắt được (luồng chính / luồng nền) đều được ghi vào app.log."""
    def _main(et, ev, tb):
        log.critical("lỗi không bắt được", exc_info=(et, ev, tb))
        sys.__excepthook__(et, ev, tb)

    def _thread(args):
        log.critical("lỗi không bắt được ở luồng %s", getattr(args.thread, "name", "?"),
                     exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
    sys.excepthook = _main
    threading.excepthook = _thread


setup_logging()


def setup_ffmpeg_path():
    """Đưa thư mục ffmpeg lên ĐẦU PATH nếu có. Ưu tiên: biến môi trường VTP_FFMPEG_DIR, settings.json["ffmpeg_dir"],
    rồi C:\\ffmpeg\\bin (Windows). Chỉ thêm khi thư mục thật sự tồn tại và chứa ffmpeg (trước đây chèn vô điều kiện)."""
    cands = [os.environ.get("VTP_FFMPEG_DIR", "")]
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            cands.append(str(json.load(f).get("ffmpeg_dir", "")))
    except Exception:
        swallow("settings.ffmpeg_dir")
    if IS_WIN:
        cands.append(r"C:\ffmpeg\bin")
    exe = "ffmpeg.exe" if IS_WIN else "ffmpeg"
    for d in cands:
        if d and os.path.isfile(os.path.join(d, exe)):
            parts = os.environ.get("PATH", "").split(os.pathsep)
            if d not in parts:
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            return d
    return None


FFMPEG_DIR = setup_ffmpeg_path()

# ============================================================ NGÔN NGỮ / GIỌNG
SOURCE_LANGS = {"Tự nhận diện": None, "Trung (zh)": "zh", "Anh (en)": "en",
                "Nhật (ja)": "ja", "Hàn (ko)": "ko", "Việt (vi)": "vi"}

TARGETS = {
    "Tiếng Việt": {"name": "Vietnamese", "units": "từ", "ups": 3.6, "char_units": False,
                   "voices": ["vi-VN-NamMinhNeural (Giọng Nam - Review)",
                              "vi-VN-HoaiMyNeural (Giọng Nữ - Tự nhiên)"]},
    "English": {"name": "English", "units": "words", "ups": 2.8, "char_units": False,
                "voices": ["en-US-GuyNeural (Male)", "en-US-AriaNeural (Female)"]},
    "中文": {"name": "Simplified Chinese", "units": "chars", "ups": 4.5, "char_units": True,
           "voices": ["zh-CN-YunxiNeural (Nam)", "zh-CN-XiaoxiaoNeural (Nữ)"]},
}
STYLES = {
    "Tự nhiên, dễ nghe": "Dịch tự nhiên, trôi chảy như người bản xứ, đúng ngữ cảnh.",
    "Sát nghĩa": "Dịch sát nghĩa, trung thành với bản gốc, không thêm ý.",
    "Hài hước, bắt trend": "Dịch phong cách hài hước, bắt trend, câu ngắn gọn súc tích để lồng tiếng.",
}
VOICE_TAGS = {"nam": 0, "m": 0, "male": 0, "nữ": 1, "nu": 1, "f": 1, "female": 1}

def normalize_numbers_vietnamese(text):
    if not num2words or not text:
        return text
    def repl(m):
        val = m.group(0).replace(",", ".")
        try:
            if "." in val:
                return num2words(float(val), lang="vi")
            return num2words(int(val), lang="vi")
        except Exception:
            return val
    text = re.sub(r"\b\d+([.,]\d+)?\b", repl, text)
    text = text.replace("%", " phần trăm ").replace("$", " đô la ")
    return re.sub(r"\s+", " ", text).strip()

def count_units(text, target):
    t = TARGETS[target]
    clean = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    if t["char_units"]:
        return len(re.sub(r"\s+", "", clean))
    return len(clean.split())

def strip_voice_tag(text):
    m = re.match(r"^\s*[\[\(]\s*([A-Za-zÀ-ỹ]+)\s*[\]\)]\s*(.*)$", text, flags=re.S)
    if m and m.group(1).lower() in VOICE_TAGS:
        return VOICE_TAGS[m.group(1).lower()], m.group(2).strip()
    return None, text.strip()

def tts_sanitize(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[*#_~`|^=<>{}\\]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if re.search(r"\w", text, flags=re.UNICODE) else ""

# ============================================================ SETTINGS & API KEY
def load_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default if default is not None else {}

def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)

def _dpapi(data, protect):
    """Mã hóa/giải mã bằng Windows DPAPI (gắn với tài khoản Windows hiện tại). Ném lỗi nếu không phải Windows."""
    import ctypes
    from ctypes import wintypes

    class BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]
    buf = ctypes.create_string_buffer(data, len(data))
    bin_ = BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    bout = BLOB()
    crypt32, kernel32 = ctypes.windll.crypt32, ctypes.windll.kernel32
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    fn = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    if not fn(ctypes.byref(bin_), None, None, None, None, 0, ctypes.byref(bout)):
        raise OSError("DPAPI thất bại")
    try:
        return ctypes.string_at(bout.pbData, bout.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(bout.pbData, ctypes.c_void_p))


def _secret_fields(name):
    return ("api_key_dpapi", "api_key_b64") if name == "deepseek" else (f"secret_{name}_dpapi", f"secret_{name}_b64")


def secret_get(name):
    """Đọc khóa: keyring -> DPAPI -> base64 cũ (tự nâng cấp lên cách an toàn hơn nếu được)."""
    try:
        import keyring
        k = keyring.get_password(APP_NAME, name)
        if k:
            return k
    except Exception:
        swallow("secret_get.keyring")
    f_dp, f_b64 = _secret_fields(name)
    st = load_json(SETTINGS_FILE)
    if st.get(f_dp):
        try:
            return _dpapi(base64.b64decode(st[f_dp]), False).decode("utf-8")
        except Exception:
            swallow("secret_get.dpapi")
    raw = st.get(f_b64, "")
    if raw:
        try:
            val = base64.b64decode(raw).decode("utf-8")
        except Exception:
            swallow("secret_get.b64")
            return ""
        if secret_set(name, val) != "file-weak":          # nâng cấp khóa cũ (base64) lên nơi an toàn hơn
            log.info("đã nâng cấp nơi lưu khóa '%s' từ base64 lên bảo mật hơn", name)
        return val
    return ""


def secret_set(name, value):
    """Trả về nơi lưu: 'keyring' | 'dpapi' | 'file-weak' (chỉ base64, KHÔNG an toàn)."""
    f_dp, f_b64 = _secret_fields(name)
    try:
        import keyring
        keyring.set_password(APP_NAME, name, value)
        st = load_json(SETTINGS_FILE)
        st.pop(f_dp, None)
        st.pop(f_b64, None)
        save_json(SETTINGS_FILE, st)
        return "keyring"
    except Exception:
        swallow("secret_set.keyring")
    st = load_json(SETTINGS_FILE)
    try:
        st[f_dp] = base64.b64encode(_dpapi(value.encode("utf-8"), True)).decode("ascii")
        st.pop(f_b64, None)
        where = "dpapi"
    except Exception:
        swallow("secret_set.dpapi")
        st[f_b64] = base64.b64encode(value.encode("utf-8")).decode("ascii")
        where = "file-weak"
        log.warning("khóa '%s' chỉ được lưu dạng base64 (không mã hóa): hãy cài keyring (pip install keyring)", name)
    save_json(SETTINGS_FILE, st)
    try:
        os.chmod(SETTINGS_FILE, 0o600)                    # chỉ chủ sở hữu đọc được (Linux/macOS)
    except OSError:
        swallow("secret_set.chmod")
    return where


def secret_forget(name):
    try:
        import keyring
        keyring.delete_password(APP_NAME, name)
    except Exception:
        swallow("secret_forget.keyring")
    st = load_json(SETTINGS_FILE)
    for k in _secret_fields(name):
        st.pop(k, None)
    save_json(SETTINGS_FILE, st)


def get_saved_api_key():
    env = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    return env or secret_get("deepseek")


def store_api_key(key):
    where = secret_set("deepseek", key)
    return "file" if where == "file-weak" else where


def forget_api_key():
    secret_forget("deepseek")

# ============================================================ SRT
TIME_RE = re.compile(r"(\d{1,2}):(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*-+>\s*(\d{1,2}):(\d{1,2}):(\d{1,2})[,.](\d{1,3})")
TIME_RE_SHORT = re.compile(r"(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*-+>\s*(\d{1,2}):(\d{1,2})[,.](\d{1,3})")

def _ms(h, m, s, f):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(f.ljust(3, "0")[:3]) / 1000.0

def fmt_srt_time(sec):
    sec = max(0.0, float(sec))
    total_ms = int(round(sec * 1000))
    h, rem = divmod(total_ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def parse_srt(content):
    content = content.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    cues = []
    lines = content.split("\n")
    i, n = 0, len(lines)
    while i < n:
        line = lines[i].strip()
        m = TIME_RE.search(line)
        start = end = None
        if m:
            g = m.groups()
            start, end = _ms(*g[0:4]), _ms(*g[4:8])
        else:
            m2 = TIME_RE_SHORT.search(line)
            if m2:
                g = m2.groups()
                start, end = _ms(0, g[0], g[1], g[2]), _ms(0, g[3], g[4], g[5])
        if start is None:
            i += 1
            continue
        i += 1
        text_lines = []
        while i < n and lines[i].strip() != "":
            if TIME_RE.search(lines[i]) or TIME_RE_SHORT.search(lines[i]):
                break
            text_lines.append(lines[i].strip())
            i += 1
        if text_lines and text_lines[-1].isdigit() and i < n and (TIME_RE.search(lines[i]) or TIME_RE_SHORT.search(lines[i])):
            text_lines.pop()
        text = " ".join(t for t in text_lines if t).strip()
        cues.append({"start": start, "end": end, "text": text})
    for idx, c in enumerate(cues, 1):
        c["id"] = idx
    return cues

def cues_to_srt(cues):
    out = []
    for i, c in enumerate(cues, 1):
        out.append(f"{i}\n{fmt_srt_time(c['start'])} --> {fmt_srt_time(c['end'])}\n{c['text']}\n")
    return "\n".join(out)

def validate_cues(cues, target="Tiếng Việt", video_duration=None, max_speed=1.35, wps=None):
    errors, warns = [], []
    if not cues:
        return ["Không có dòng phụ đề hợp lệ nào."], []
    ups = TARGETS[target]["ups"] if wps is None else wps
    prev = None
    for c in cues:
        tag = f"#{c['id']} [{fmt_srt_time(c['start'])}]"
        dur = c["end"] - c["start"]
        if not c["text"].strip():
            errors.append(f"{tag}: nội dung trống")
        if dur <= 0:
            errors.append(f"{tag}: thời gian kết thúc ≤ bắt đầu")
        elif dur < 0.25:
            warns.append(f"{tag}: quá ngắn ({dur:.2f}s)")
        if prev is not None:
            if c["start"] < prev["start"]:
                errors.append(f"{tag}: sai thứ tự thời gian (đứng trước dòng #{prev['id']})")
            elif c["start"] < prev["end"] - 0.02:
                warns.append(f"{tag}: chồng lấn {prev['end'] - c['start']:.2f}s với dòng #{prev['id']} (sẽ tự cắt)")
        if video_duration and c["start"] > video_duration + 0.5:
            errors.append(f"{tag}: nằm ngoài độ dài video ({video_duration:.1f}s)")
        if dur > 0 and c["text"].strip():
            _, plain = strip_voice_tag(c["text"])
            units = count_units(plain, target)
            need = units / ups
            if need > dur * max_speed * 1.15:
                warns.append(f"{tag}: câu dài ({units} {TARGETS[target]['units']}) khó đọc kịp trong {dur:.1f}s")
        prev = c
    return errors, warns

def normalize_cues(cues, video_duration=None, min_dur=0.3):
    out = [dict(c) for c in cues if c["text"].strip()]
    out.sort(key=lambda c: c["start"])
    for i, c in enumerate(out):
        if c["end"] < c["start"] + min_dur:
            c["end"] = c["start"] + min_dur
        if i + 1 < len(out) and c["end"] > out[i + 1]["start"]:
            c["end"] = max(c["start"] + 0.05, out[i + 1]["start"] - 0.01)
        if video_duration:
            c["end"] = min(c["end"], video_duration)
    for i, c in enumerate(out, 1):
        c["id"] = i
    return out

# ============================================================ FFMPEG
def hide_kw():
    kw = {}
    if IS_WIN:
        kw["creationflags"] = NO_WINDOW
    return kw

def have_tool(name):
    return shutil.which(name) is not None

def check_ffmpeg():
    miss = [t for t in ("ffmpeg", "ffprobe") if not have_tool(t)]
    if miss:
        raise RuntimeError("Không tìm thấy " + ", ".join(miss) + " trong PATH. Hãy cài FFmpeg.")

def probe_video(path):
    cmd = ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **hide_kw())
    if r.returncode != 0:
        raise RuntimeError("ffprobe không đọc được video:\n" + r.stderr[-500:])
    data = json.loads(r.stdout or "{}")
    info = {"duration": 0.0, "width": 0, "height": 0, "fps": 25.0, "has_audio": False}
    try:
        info["duration"] = float(data.get("format", {}).get("duration", 0) or 0)
    except ValueError:
        swallow("L301")
    for s in data.get("streams", []):
        if s.get("codec_type") == "video" and not info["width"]:
            info["width"], info["height"] = int(s.get("width", 0)), int(s.get("height", 0))
            try:
                a, b = s.get("avg_frame_rate", "25/1").split("/")
                info["fps"] = float(a) / float(b) if float(b) else 25.0
            except Exception:
                swallow("L309")
            if not info["duration"]:
                try:
                    info["duration"] = float(s.get("duration", 0) or 0)
                except ValueError:
                    swallow("L314")
        elif s.get("codec_type") == "audio":
            info["has_audio"] = True
    if not info["width"]:
        raise RuntimeError("File không có luồng hình ảnh hợp lệ.")
    return info

def run_ffmpeg(args, total_sec=None, progress=None, cancel=None, log_path=None, cwd=None):
    cmd = ["ffmpeg", "-hide_banner", "-y", "-nostdin", "-progress", "pipe:1", "-nostats"] + args
    log_file = open(log_path, "w", encoding="utf-8", errors="replace") if log_path else subprocess.DEVNULL
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log_file, text=True,
                            encoding="utf-8", errors="replace", cwd=cwd, **hide_kw())
    try:
        for line in proc.stdout:
            if cancel is not None and cancel.is_set():
                proc.kill()
                raise Cancelled()
            line = line.strip()
            if progress and total_sec and (line.startswith("out_time_us=") or line.startswith("out_time_ms=")):
                try:
                    us = int(line.split("=", 1)[1])
                    progress(min(0.999, max(0.0, us / 1e6 / total_sec)))
                except ValueError:
                    swallow("L337")
        proc.wait()
    except BaseException:
        if proc.poll() is None:
            proc.kill()
        raise
    finally:
        if log_path:
            log_file.close()
    if proc.returncode != 0:
        tail = ""
        if log_path and os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                tail = f.read()[-1500:]
        raise RuntimeError(f"FFmpeg lỗi (mã {proc.returncode}):\n{tail}")

_ENCODER_CACHE = {}

def nvenc_works():
    if "nvenc" in _ENCODER_CACHE:
        return _ENCODER_CACHE["nvenc"]
    ok = False
    if have_tool("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                            "color=c=black:s=256x256:d=0.2", "-c:v", "h264_nvenc", "-f", "null", "-"],
                           capture_output=True, **hide_kw())
        ok = r.returncode == 0
    _ENCODER_CACHE["nvenc"] = ok
    return ok

def video_codec_args(mode, quality):
    crf = {"Cao": 18, "Chuẩn": 21, "Nhẹ": 25}.get(quality, 21)
    use_gpu = (mode == "GPU NVIDIA" and True) or (mode == "Tự động" and nvenc_works())
    if use_gpu:
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr",
                "-cq", str(crf + 2), "-b:v", "0", "-pix_fmt", "yuv420p"], True
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-threads", "6"], False

def make_even(v):
    v = int(v)
    return v - (v % 2)

def ffmpeg_to_wav(src, dst, sr, channels, cancel=None, extra=None):
    args = ["-i", src, "-vn", "-ac", str(channels), "-ar", str(sr), "-c:a", "pcm_s16le"] + (extra or []) + [dst]
    run_ffmpeg(args, cancel=cancel, log_path=str(dst) + ".log")
    try:
        os.remove(str(dst) + ".log")
    except OSError:
        swallow("L385")

def read_wav_mono_float(path):
    with wave.open(str(path), "rb") as w:
        nch, sw, n = w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    return arr

def write_wav_mono(path, arr, sr):
    arr = np.clip(arr, -1.0, 1.0)
    data = (arr * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())

def work_dir_for(video_path):
    p = Path(video_path)
    st = p.stat()
    h = hashlib.sha1(f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode("utf-8")).hexdigest()[:10]
    safe = re.sub(r"[^\w\-]+", "_", p.stem)[:30] or "video"
    d = WORK_ROOT / f"{safe}_{h}"
    d.mkdir(parents=True, exist_ok=True)
    return d

def unique_path(path):
    path = Path(path)
    if not path.exists():
        return path
    for i in range(2, 1000):
        cand = path.with_name(f"{path.stem}_{i}{path.suffix}")
        if not cand.exists():
            return cand
    return path.with_name(f"{path.stem}_{int(time.time())}{path.suffix}")

def safe_filename(name):
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", str(name or "")).strip().strip(".").strip()
    if name.lower().endswith(".mp4"):
        name = name[:-4].strip().strip(".").strip()
    return name

def resolve_output_path(video, out_dir="", out_name=""):
    """Đường dẫn file xuất: thư mục tuỳ chọn (mặc định cạnh video gốc) + tên tuỳ chọn (mặc định <tên>_VI)."""
    video = Path(video)
    out_dir = str(out_dir or "").strip()
    folder = Path(os.path.abspath(os.path.expanduser(out_dir))) if out_dir else video.parent
    name = safe_filename(out_name) or (video.stem + "_VI")
    return folder / (name + ".mp4")

def ass_escape_text(t):
    return t.replace("\\", "＼").replace("{", "(").replace("}", ")").replace("\n", "\\N")

def hex_to_ass(color, alpha=0):
    color = color.lstrip("#")
    r, g, b = color[0:2], color[2:4], color[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper().replace("&H", "&H")

# ============================================================ REPORTER
class Reporter:
    def log(self, msg):
        print(msg)
    def status(self, msg, color="#00ff88"):
        print("[status]", msg)
    def progress(self, frac, label=""):
        pass

class StageProgress:
    def __init__(self, rep):
        self.rep = rep
        self.t0 = time.time()
    def sub(self, lo, hi, label=""):
        def f(frac):
            total = lo + (hi - lo) * max(0.0, min(1.0, frac))
            elapsed = time.time() - self.t0
            eta = ""
            if total > 0.03 and elapsed > 3:
                rem = elapsed / total * (1 - total)
                eta = f" • còn ~{int(rem // 60)}p{int(rem % 60):02d}s"
            self.rep.progress(total, f"{label} {int(total * 100)}%{eta}")
        return f

def check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled()

# ============================================================ DỊCH (DeepSeek)
class FatalAPIError(RuntimeError):
    pass

def parse_json_loose(text):
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        swallow("L485")
    for open_c, close_c in (("{", "}"), ("[", "]")):
        a, b = text.find(open_c), text.rfind(close_c)
        if a != -1 and b > a:
            try:
                return json.loads(text[a:b + 1])
            except Exception:
                swallow("L492")
                continue
    raise ValueError("AI không trả về JSON hợp lệ")

# ------------------------------------------------------------ STREAMING: tách từng câu khi AI đang viết
class StreamSink:
    """Giao diện nhận bản dịch theo thời gian thực (UI kế thừa lớp này)."""
    def begin(self, cues): pass
    def line(self, cid, text): pass
    def partial(self, cid, text): pass
    def end(self): pass

def _one_line(t):
    return re.sub(r"\s*\n\s*", " ", str(t)).strip()

class StreamLineExtractor:
    """Đọc dần chuỗi JSON AI đang sinh ra và trả về từng câu {"id":..,"text":..} ngay khi nó hoàn chỉnh."""
    _ID_FIRST = re.compile(r'\{\s*"id"\s*:\s*"?(\d+)"?\s*,\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}', re.S)
    _TEXT_FIRST = re.compile(r'\{\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"id"\s*:\s*"?(\d+)"?\s*\}', re.S)
    _PARTIAL = re.compile(r'\{\s*"id"\s*:\s*"?(\d+)"?\s*,\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)$', re.S)

    def __init__(self):
        self.buf = ""
        self.pos = 0

    @staticmethod
    def _unesc(s):
        try:
            return json.loads('"' + s + '"')
        except Exception:
            return s.replace('\\"', '"').replace("\\n", " ")

    def feed(self, piece):
        self.buf += piece
        out = []
        while True:
            m1 = self._ID_FIRST.search(self.buf, self.pos)
            m2 = self._TEXT_FIRST.search(self.buf, self.pos)
            if m1 is None and m2 is None:
                break
            if m2 is None or (m1 is not None and m1.start() <= m2.start()):
                cid, raw, m = int(m1.group(1)), m1.group(2), m1
            else:
                cid, raw, m = int(m2.group(2)), m2.group(1), m2
            out.append((cid, self._unesc(raw)))
            self.pos = m.end()
        return out

    def partial(self):
        m = self._PARTIAL.search(self.buf, self.pos)
        if not m:
            return None
        return int(m.group(1)), self._unesc(m.group(2))

class _StreamHandler:
    def __init__(self, on_line, on_partial, interval=0.08):
        self.on_line, self.on_partial, self.interval = on_line, on_partial, interval
        self._t = 0.0
        self._last = None
    def line(self, cid, text):
        self._last = None
        self.on_line(cid, text)
    def partial(self, cid, text):
        now = time.monotonic()
        if (cid, text) == self._last or now - self._t < self.interval:
            return
        self._t, self._last = now, (cid, text)
        self.on_partial(cid, text)

# ------------------------------------------------------------ BỘ XỬ LÝ LỖI API TẬP TRUNG
from dataclasses import dataclass

@dataclass
class APIErrInfo:
    kind: str                 # auth|balance|forbidden|not_found|bad_request|rate_limit|server|timeout|network|content|client|unknown
    status: int = 0
    fatal: bool = False       # dừng hẳn, không thử lại
    message: str = ""         # thông báo tiếng Việt cho người dùng
    hint: float = 0.0         # số giây server yêu cầu chờ (Retry-After)
    detail: str = ""

# Số lần thử lại tối đa RIÊNG cho từng loại lỗi
API_RETRY_BUDGET = {"rate_limit": 8, "server": 5, "timeout": 3, "network": 3, "content": 2, "unknown": 2}
# (chờ cơ bản, trần) theo loại lỗi -> lùi theo cấp số nhân + nhiễu ngẫu nhiên
API_BACKOFF = {"rate_limit": (5, 60), "server": (3, 30), "timeout": (2, 10), "network": (3, 15),
               "content": (1, 4), "unknown": (2, 20)}
_TIMEOUT_NAMES = {"ReadTimeout", "ConnectTimeout", "WriteTimeout", "PoolTimeout", "TimeoutException"}
_NET_NAMES = {"RemoteProtocolError", "ReadError", "ConnectError", "ProtocolError", "WriteError", "NetworkError"}

def _retry_after(e):
    try:
        h = e.response.headers.get("retry-after")
        return float(h) if h else 0.0
    except Exception:
        return 0.0

def classify_api_error(e):
    import openai
    detail = str(e)[:300]
    status = getattr(e, "status_code", None)
    name = type(e).__name__
    if isinstance(e, openai.APITimeoutError) or isinstance(e, (TimeoutError, asyncio.TimeoutError)) or name in _TIMEOUT_NAMES:
        return APIErrInfo("timeout", 0, False, "Máy chủ phản hồi quá chậm (timeout).", 0.0, detail)
    if isinstance(status, int) and status:
        if status == 401:
            return APIErrInfo("auth", 401, True, "API Key DeepSeek không hợp lệ (401). Kiểm tra lại key.", 0.0, detail)
        if status == 402:
            return APIErrInfo("balance", 402, True, "Tài khoản DeepSeek hết số dư (402). Hãy nạp thêm rồi chạy lại.", 0.0, detail)
        if status == 403:
            return APIErrInfo("forbidden", 403, True, "Không có quyền truy cập API (403): key bị khoá, model chưa được cấp hoặc khu vực bị chặn.", 0.0, detail)
        if status == 404:
            return APIErrInfo("not_found", 404, True, "Không tìm thấy model/endpoint (404). Kiểm tra lại tên model.", 0.0, detail)
        if status in (400, 422):
            return APIErrInfo("bad_request", status, False, f"Yêu cầu bị từ chối ({status}): {detail}", 0.0, detail)
        if status == 429:
            return APIErrInfo("rate_limit", 429, False, "Gọi API quá nhanh (429).", _retry_after(e), detail)
        if status >= 500:
            return APIErrInfo("server", status, False, f"Máy chủ DeepSeek đang lỗi/quá tải ({status}).", _retry_after(e), detail)
        return APIErrInfo("client", status, True, f"Lỗi yêu cầu không xử lý được ({status}): {detail}", 0.0, detail)
    if isinstance(e, openai.APIConnectionError) or isinstance(e, (ConnectionError, socket.gaierror, OSError)) or name in _NET_NAMES:
        return APIErrInfo("network", 0, False, "Mất kết nối Internet / không tới được máy chủ.", 0.0, detail)
    if isinstance(e, ValueError):
        return APIErrInfo("content", 0, False, f"AI trả về dữ liệu lỗi: {detail}", 0.0, detail)
    return APIErrInfo("unknown", 0, False, f"Lỗi không xác định ({name}): {detail}", 0.0, detail)

def backoff_seconds(kind, n, hint=0.0):
    base, cap = API_BACKOFF.get(kind, (2, 20))
    w = min(cap, base * 2 ** (max(1, n) - 1)) * (0.85 + 0.3 * random.random())
    return max(w, min(hint, 120.0)) if hint else w

class APIErrorHandler:
    """Tập trung: phân loại lỗi, thống kê, chờ có thể hủy, kiểm tra Internet."""
    def __init__(self, rep, cancel):
        self.rep, self.cancel = rep, cancel
        self.stats = {}

    def record(self, info):
        key = str(info.status or info.kind)
        self.stats[key] = self.stats.get(key, 0) + 1

    def summary(self):
        return ", ".join(f"{k}×{v}" for k, v in sorted(self.stats.items()))

    def sleep(self, sec):
        end_t = time.monotonic() + sec
        while time.monotonic() < end_t:
            check_cancel(self.cancel)
            time.sleep(0.2)

    @staticmethod
    def internet_up():
        for host in (("api.deepseek.com", 443), ("1.1.1.1", 443)):
            try:
                with socket.create_connection(host, timeout=4):
                    return True
            except OSError:
                swallow("L647")
                continue
        return False

    def wait_for_internet(self, max_wait=300):
        t0, last_log = time.monotonic(), 0.0
        while time.monotonic() - t0 < max_wait:
            check_cancel(self.cancel)
            if self.internet_up():
                self.rep.log("✓ Đã có Internet trở lại, tiếp tục dịch.")
                return True
            if time.monotonic() - last_log > 15:
                last_log = time.monotonic()
                self.rep.log(f"📡 Mất Internet - đang chờ kết nối lại ({int(time.monotonic() - t0)}s/{max_wait}s)...")
            self.sleep(3)
        return False

class Translator:
    CHUNK_LINES = 30
    CHUNK_CHARS = 2200

    def __init__(self, cfg, rep, cancel, sink=None):
        self.cfg = cfg
        self.rep = rep
        self.cancel = cancel
        self.sink = sink
        self.target = cfg["target"]
        self.glossary = {}
        for line in (cfg.get("glossary") or "").splitlines():
            if "=" in line:
                a, b = line.split("=", 1)
                if a.strip() and b.strip():
                    self.glossary[a.strip()] = b.strip()
        self._client = None
        self.use_json_mode = True
        self.use_thinking_flag = True
        self.use_stream = bool(cfg.get("stream", True))
        self.timeout = 120
        self.throttle = 0.0      # giãn cách giữa 2 request, tự tăng khi dính 429
        self._last_req = 0.0
        self.errs = APIErrorHandler(rep, cancel)

    # ---------------------------------------------------------- kết nối
    def client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.cfg["api_key"], base_url="https://api.deepseek.com",
                                  timeout=self.timeout, max_retries=0)
        return self._client

    def _pace(self):
        if self.throttle > 0:
            wait = self.throttle - (time.monotonic() - self._last_req)
            if wait > 0:
                self.errs.sleep(wait)
        self._last_req = time.monotonic()

    def _degrade(self):
        """Lỗi 400/422: bỏ dần từng tham số tuỳ chọn thay vì thử lại y nguyên."""
        if self.use_thinking_flag:
            self.use_thinking_flag = False
            return "bỏ tham số thinking"
        if self.use_json_mode:
            self.use_json_mode = False
            return "tắt JSON mode"
        if self.use_stream:
            self.use_stream = False
            return "tắt streaming"
        return None

    def _request_once(self, system, payload, max_tokens, handler):
        self._pace()
        kwargs = dict(
            model=self.cfg["model"],
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            temperature=0.5, max_tokens=max_tokens)
        if self.use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.use_thinking_flag:
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        if not (handler and self.use_stream):
            resp = self.client().chat.completions.create(**kwargs)
            content = (resp.choices[0].message.content or "").strip()
            if not content:
                raise ValueError("AI trả về nội dung rỗng")
            return content
        kwargs["stream"] = True
        ex, parts = StreamLineExtractor(), []
        resp = self.client().chat.completions.create(**kwargs)
        try:
            for chunk in resp:
                check_cancel(self.cancel)
                if not getattr(chunk, "choices", None):
                    continue
                piece = getattr(chunk.choices[0].delta, "content", None)
                if not piece:
                    continue
                parts.append(piece)
                for cid, txt in ex.feed(piece):
                    handler.line(cid, txt)
                p = ex.partial()
                if p:
                    handler.partial(p[0], p[1])
        finally:
            try:
                resp.close()
            except Exception:
                swallow("L754")
        content = "".join(parts).strip()
        if not content:
            raise ValueError("AI trả về nội dung rỗng")
        return content

    def call_api(self, system, payload_fn, handler=None, max_tokens=4096):
        """Mỗi loại lỗi một chính sách riêng. payload_fn() dựng lại payload mỗi lần thử
        (trả None nếu không còn gì cần gửi) nên các câu đã nhận qua streaming không bị gửi lại."""
        tries = {}
        while True:
            check_cancel(self.cancel)
            payload = payload_fn()
            if payload is None:
                return ""
            try:
                content = self._request_once(system, payload, max_tokens, handler)
                self.throttle = max(0.0, self.throttle * 0.7 - 0.2)
                return content
            except (Cancelled, FatalAPIError):
                raise
            except Exception as e:
                info = classify_api_error(e)
                self.errs.record(info)
                if info.kind == "bad_request":
                    what = self._degrade()
                    if what:
                        self.rep.log(f"↪ Lỗi {info.status}: {what} rồi gửi lại.")
                        continue
                    raise FatalAPIError(info.message + " Kiểm tra tên model.")
                if info.fatal:
                    raise FatalAPIError(info.message)
                n = tries[info.kind] = tries.get(info.kind, 0) + 1
                if n > API_RETRY_BUDGET.get(info.kind, 2):
                    raise RuntimeError(f"{info.message} Đã thử lại {n - 1} lần vẫn lỗi.")
                if info.kind == "network":
                    self.rep.log(f"⚠ {info.message} Kiểm tra kết nối ({n}/{API_RETRY_BUDGET['network']})...")
                    if not self.errs.wait_for_internet():
                        raise RuntimeError("Mất Internet quá lâu (>5 phút), đã dừng dịch.")
                    self._client = None
                    continue
                if info.kind == "timeout":
                    self.timeout = min(300, int(self.timeout * 1.5))
                    self._client = None
                    note = f"nới timeout lên {self.timeout}s"
                elif info.kind == "rate_limit":
                    self.throttle = min(8.0, self.throttle + 1.5)
                    note = f"giãn cách request {self.throttle:.1f}s"
                elif info.kind == "server":
                    note = "máy chủ quá tải"
                else:
                    note = type(e).__name__
                wait = backoff_seconds(info.kind, n, info.hint)
                self.rep.log(f"⚠ {info.message} ({note}) - thử lại sau {wait:.0f}s ({n}/{API_RETRY_BUDGET.get(info.kind, 2)})...")
                self.errs.sleep(wait)

    def chat(self, system, user_obj, max_tokens=4096):
        out = self.call_api(system, lambda: user_obj, None, max_tokens)
        return out

    # ---------------------------------------------------------- prompt
    def _system(self, src_name):
        t = TARGETS[self.target]
        style = STYLES.get(self.cfg["style"], "")
        extra = (self.cfg.get("extra_prompt") or "").strip()
        return (
            f"You are a professional subtitle translator and dubbing script writer. "
            f"Translate dialogue from {src_name} into {t['name']}. Style: {style} {extra}\n"
            "Return ONLY one JSON object, no markdown: "
            '{"translations":[{"id":<int>,"text":"<translated line>"}],"glossary":{"<source term>":"<translation>"}}\n'
            "Always write each translation item exactly as {\"id\":<int>,\"text\":\"...\"} (id first), on a single line.\n"
            "RULES:\n"
            "1. Exactly one output item per input line, same id. Never merge, split, skip or reorder lines.\n"
            f"2. Each line must be spoken aloud: keep it within max_units ({t['units']}) whenever possible; "
            "be concise and natural, no explanations.\n"
            "3. Use `glossary` and `previous_lines` to keep character names, places and forms of address consistent. "
            "Put any NEW proper nouns you decided on into the output `glossary`.\n"
            "4. Do not output timestamps, numbering or notes. If a line is only noise/music, output \"...\".\n"
            "5. If a line begins with a voice tag like [nam] or [nữ], keep the tag unchanged."
        )

    def budget(self, cue):
        t = TARGETS[self.target]
        ups = t["ups"] * (1 + self.cfg.get("rate", 0) / 100.0)
        return max(2, int(round((cue["end"] - cue["start"]) * ups * 0.95)))

    def _chunks(self, cues):
        chunk, chars = [], 0
        for c in cues:
            if chunk and (len(chunk) >= self.CHUNK_LINES or chars + len(c["text"]) > self.CHUNK_CHARS):
                yield chunk
                chunk, chars = [], 0
            chunk.append(c)
            chars += len(c["text"])
        if chunk:
            yield chunk

    # ---------------------------------------------------------- dịch (có streaming)
    def translate(self, cues, src_name, progress=None):
        sink = self.sink
        todo = [c for c in cues if c["text"].strip()]
        total = max(1, len(todo))
        result, failed = {}, []
        context = []
        chunks = list(self._chunks(todo))
        system = self._system(src_name)
        if self.use_stream:
            self.rep.log("⚡ Streaming bản dịch: câu dịch xong sẽ hiện ngay trong ô phụ đề.")
        for ci, chunk in enumerate(chunks):
            check_cancel(self.cancel)
            chunk_ids = {c["id"] for c in chunk}

            def commit(i, txt, chunk_ids=chunk_ids):
                txt = _one_line(txt)
                if i in chunk_ids and txt and i not in result:
                    result[i] = txt
                    if sink:
                        sink.line(i, txt)
                    if progress:
                        progress(len(result) / total)

            def on_partial(i, txt, chunk_ids=chunk_ids):
                if sink and i in chunk_ids and i not in result:
                    sink.partial(i, _one_line(txt))

            handler = _StreamHandler(commit, on_partial) if self.use_stream else None
            for rnd in range(3):
                def payload_fn():
                    pend = [c for c in chunk if c["id"] not in result]
                    if not pend:
                        return None
                    return {
                        "glossary": dict(list(self.glossary.items())[-60:]),
                        "previous_lines": context[-4:],
                        "lines": [{"id": c["id"], "text": c["text"], "max_units": self.budget(c)} for c in pend],
                    }
                try:
                    raw = self.call_api(system, payload_fn, handler if self.use_stream else None)
                except (FatalAPIError, Cancelled):
                    raise
                except Exception as e:
                    self.rep.log(f"⚠ Đoạn {ci + 1}/{len(chunks)} lần {rnd + 1} lỗi: {e}")
                    if all(c["id"] in result for c in chunk):
                        break
                    continue
                data = None
                if raw:
                    try:
                        data = parse_json_loose(raw)
                    except Exception as e:
                        self.rep.log(f"⚠ Đoạn {ci + 1}/{len(chunks)} lần {rnd + 1}: {e}")
                if data is not None:
                    items = data.get("translations") if isinstance(data, dict) else data
                    if not isinstance(items, list):
                        items = []
                    for it in items:
                        try:
                            commit(int(it["id"]), str(it["text"]))
                        except Exception:
                            swallow("L913")
                            continue
                    if isinstance(data, dict) and isinstance(data.get("glossary"), dict):
                        for k, v in data["glossary"].items():
                            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                                self.glossary[k.strip()] = v.strip()
                pending = [c for c in chunk if c["id"] not in result]
                if not pending:
                    break
                self.rep.log(f"↻ Dịch lại {len(pending)} dòng còn thiếu trong đoạn {ci + 1}...")
            for c in chunk:
                if c["id"] in result:
                    context.append({"src": c["text"], "out": result[c["id"]]})
                else:
                    failed.append(c["id"])
            if progress:
                progress(len(result) / total)
        if self.errs.stats:
            self.rep.log(f"ℹ Thống kê lỗi API đã tự xử lý: {self.errs.summary()}")
        out = []
        for c in cues:
            n = dict(c)
            if c["id"] in result:
                n["text"] = result[c["id"]]
            out.append(n)
        return out, failed

    def shorten(self, items):
        t = TARGETS[self.target]
        system = (
            f"You shorten {t['name']} dubbing lines so they can be spoken within the time limit. "
            "Keep the meaning, names and tone; drop filler words. Return ONLY JSON: "
            '{"translations":[{"id":<int>,"text":"<shorter line>"}]}. '
            f"Each line must have at most max_units {t['units']}. One output per input id.")
        out = {}
        for i in range(0, len(items), self.CHUNK_LINES):
            part = items[i:i + self.CHUNK_LINES]
            try:
                data = parse_json_loose(self.chat(system, {"lines": part}))
            except FatalAPIError:
                raise
            except Cancelled:
                raise
            except Exception as e:
                self.rep.log(f"⚠ Không rút gọn được một nhóm câu: {e}")
                continue
            lst = data.get("translations") if isinstance(data, dict) else data
            for it in lst or []:
                try:
                    out[int(it["id"])] = _one_line(it["text"])
                except Exception:
                    swallow("L963")
        return out

# ============================================================ WHISPER
def transcribe_audio(wav16_path, cfg, rep, cancel, progress=None):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise RuntimeError("Chưa cài faster-whisper. Chạy:  pip install faster-whisper")

    audio = read_wav_mono_float(wav16_path)
    total = len(audio) / 16000.0
    size = cfg.get("whisper_model", "small")
    cpu_size = size if size in ("tiny", "base", "small") else "small"
    attempts = [(size, "cuda", "float16"), (size, "cuda", "int8_float16"), (cpu_size, "cpu", "int8")]
    if cfg.get("whisper_device") == "CPU":
        attempts = attempts[2:]
    last = None
    for model_size, device, ctype in attempts:
        check_cancel(cancel)
        try:
            rep.status(f"⏳ Whisper ({model_size}, {device}) đang khởi tạo...", "#ffcc00")
            model = WhisperModel(model_size, device=device, compute_type=ctype)
            segments, _info = model.transcribe(
                audio, language=cfg.get("src_lang"), beam_size=5, vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400}, condition_on_previous_text=False)
            rep.status(f"⏳ Whisper đang nhận diện lời thoại ({device})...", "#00ff88")
            cues = []
            for seg in segments:
                check_cancel(cancel)
                text = seg.text.strip()
                if not text:
                    continue
                if getattr(seg, "no_speech_prob", 0) > 0.75 and getattr(seg, "avg_logprob", 0) < -1.0:
                    continue
                if len(cues) >= 2 and cues[-1]["text"] == text and cues[-2]["text"] == text:
                    continue
                cues.append({"start": float(seg.start), "end": float(seg.end), "text": text})
                if progress and total:
                    progress(min(1.0, seg.end / total))
            for i, c in enumerate(cues, 1):
                c["id"] = i
            return cues
        except (Cancelled, KeyboardInterrupt):
            raise
        except Exception as e:
            last = e
            rep.log(f"⚠ Whisper {device}/{ctype} thất bại: {e} -> thử cấu hình kế tiếp")
    raise RuntimeError(f"Whisper không chạy được trên mọi cấu hình. Lỗi cuối: {last}")

# ============================================================ DEMUCS
def run_demucs(video_path, work, model, rep, cancel, progress=None):
    src_wav = work / "source_44k.wav"
    out_root = work / "demucs"
    track_dir = out_root / model / src_wav.stem
    vocal, bgm = track_dir / "vocals.wav", track_dir / "no_vocals.wav"

    def valid(p):
        return p.exists() and p.stat().st_size > 4096

    if valid(vocal) and valid(bgm):
        rep.log("♻ Dùng lại kết quả tách nhạc đã lưu (cache).")
        return vocal, bgm

    if not src_wav.exists() or src_wav.stat().st_size < 4096:
        rep.status("⏳ Đang trích âm thanh từ video...", "#ffcc00")
        ffmpeg_to_wav(video_path, str(src_wav), 44100, 2, cancel)

    try:
        import demucs  # noqa: F401
    except ImportError:
        raise RuntimeError("Chưa cài Demucs. Chạy:  pip install demucs")

    plans = [([], "mặc định"), (["--segment", "6"], "giảm segment (ít VRAM)"), (["-d", "cpu"], "CPU")]
    last_tail = ""
    for extra, label in plans:
        check_cancel(cancel)
        shutil.rmtree(track_dir, ignore_errors=True)
        cmd = [sys.executable, "-m", "demucs.separate", "--two-stems", "vocals", "-n", model,
               "-o", str(out_root)] + extra + [str(src_wav)]
        rep.status(f"⏳ Demucs đang tách giọng gốc ({label})...", "#ffcc00")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env, **hide_kw())
        buf = ""
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    proc.kill()
                    raise Cancelled()
                chunk = proc.stderr.read1(512) if hasattr(proc.stderr, "read1") else proc.stderr.read(512)
                if not chunk:
                    break
                buf = (buf + chunk.decode("utf-8", errors="replace"))[-3000:]
                pcts = re.findall(r"(\d{1,3})%\|", buf)
                if pcts and progress:
                    progress(min(1.0, int(pcts[-1]) / 100.0))
            proc.wait()
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            raise
        last_tail = buf[-800:]
        if proc.returncode == 0 and valid(vocal) and valid(bgm):
            return vocal, bgm
        rep.log(f"⚠ Demucs ({label}) thất bại, thử phương án khác...")
    raise RuntimeError("Demucs không tạo được 2 file kết quả.\n" + last_tail)

# ============================================================ TTS
def decode_segment(path, tempo=1.0):
    if abs(tempo - 1.0) <= 0.01:
        try:
            import av
            chunks = []
            with av.open(str(path)) as container:
                stream = next((st for st in container.streams if st.type == "audio"), None)
                if stream is None:
                    raise RuntimeError("File không có luồng âm thanh")
                resampler = av.AudioResampler(format="fltp", layout="mono", rate=TTS_SR)
                for frame in container.decode(stream):
                    for out_frame in resampler.resample(frame):
                        chunks.append(out_frame.to_ndarray().reshape(-1).astype(np.float32, copy=False))
                for out_frame in resampler.resample(None):
                    chunks.append(out_frame.to_ndarray().reshape(-1).astype(np.float32, copy=False))
            if chunks:
                return np.concatenate(chunks).astype(np.float32, copy=False)
        except ImportError:
            swallow("L1089")
        except Exception:
            swallow("L1091")
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path)]
    if abs(tempo - 1.0) > 0.01:
        args += ["-filter:a", f"atempo={tempo:.4f}"]
    args += ["-ac", "1", "-ar", str(TTS_SR), "-f", "f32le", "pipe:1"]
    r = subprocess.run(args, capture_output=True, **hide_kw())
    if r.returncode != 0 or not r.stdout:
        detail = r.stderr.decode("utf-8", "replace")[-300:]
        raise RuntimeError("Không giải mã được file giọng đọc: " + detail)
    return np.frombuffer(r.stdout, dtype=np.float32).copy()

def trim_silence(a, thr=0.004, pad=0.03):
    if a.size == 0:
        return a
    idx = np.where(np.abs(a) > thr)[0]
    if idx.size == 0:
        return a[:int(TTS_SR * 0.1)]
    p = int(pad * TTS_SR)
    return a[max(0, idx[0] - p): idx[-1] + p]

def silence_info(a, thr=0.004):
    """Trả về (lặng đầu, lặng cuối, thời gian phát âm thực) tính bằng giây."""
    if a.size == 0:
        return 0.0, 0.0, 0.0
    idx = np.where(np.abs(a) > thr)[0]
    if idx.size == 0:
        return a.size / TTS_SR, 0.0, 0.0
    lead = idx[0] / TTS_SR
    tail = (a.size - 1 - idx[-1]) / TTS_SR
    fl = int(0.02 * TTS_SR)
    n = a.size // fl
    voiced = 0.0
    if n > 0:
        fr = np.abs(a[:n * fl]).reshape(n, fl).max(axis=1)
        voiced = float((fr > thr).sum()) * 0.02
    return float(lead), float(tail), voiced

def parse_time_str(txt):
    """Đọc '00:00:01,200' | '01:02.5' | '3.25' -> giây (None nếu sai)."""
    txt = (txt or "").strip().replace(",", ".")
    if not txt:
        return None
    try:
        parts = [float(p) for p in txt.split(":")]
    except ValueError:
        return None
    if len(parts) > 3:
        return None
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec

def apply_micro_fade(arr, sr=TTS_SR, fade_ms=4):
    if arr.size == 0:
        return arr
    fade_len = min(int(fade_ms * sr / 1000), arr.size // 4)
    if fade_len > 0:
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        arr = arr.copy()
        arr[:fade_len] *= ramp
        arr[-fade_len:] *= ramp[::-1]
    return arr

# ============================================================ EDGE-TTS: GỘP CÂU
class _AlignFail(Exception):
    pass

def _norm_letters(s):
    import unicodedata
    s = unicodedata.normalize("NFC", s).lower()
    return re.sub(r"[\W_]+", "", s, flags=re.UNICODE)

def _end_punct(t):
    t = t.strip()
    return t if re.search(r"[.!?…;:。！？]$", t) else t + "."

def align_batch(texts, bounds, audio_dur):
    words = []
    for b in bounds:
        n = _norm_letters(b["text"])
        if n:
            words.append((len(n), b["start"], b["end"]))
    if not words:
        return None
    cum, c = [], 0
    for ln, _s, _e in words:
        c += ln
        cum.append(c)
    lens = [len(_norm_letters(t)) for t in texts]
    total = sum(lens)
    if total <= 0 or min(lens) <= 0:
        return None
    tol = min(12, max(3, int(0.02 * total)))
    if abs(cum[-1] - total) > tol:
        return None
    if abs(words[-1][2] - audio_dur) > max(1.0, 0.1 * audio_dur):
        return None
    import bisect
    gaps, prev_j, target = [], -1, 0
    for ln in lens[:-1]:
        target += ln
        j = bisect.bisect_left(cum, target)
        cand = [k for k in (j - 1, j) if 0 <= k < len(cum)]
        j = min(cand, key=lambda k: abs(cum[k] - target))
        if abs(cum[j] - target) > tol or j <= prev_j or j + 1 >= len(words):
            return None
        g0 = words[j][2]
        g1 = max(g0, words[j + 1][1])
        gaps.append((g0, g1))
        prev_j = j
    return gaps

def cut_by_gaps(a, gaps):
    pts = [0]
    for g0, g1 in gaps:
        s0, s1 = int(g0 * TTS_SR), int(g1 * TTS_SR)
        mid = (s0 + s1) // 2
        if s1 - s0 >= int(0.08 * TTS_SR) and s1 <= a.size:
            env = np.convolve(np.abs(a[s0:s1]), np.ones(240, dtype=np.float32) / 240, mode="same")
            mid = s0 + int(np.argmin(env))
        pts.append(max(pts[-1], min(mid, a.size)))
    pts.append(a.size)
    return [apply_micro_fade(a[pts[i]:pts[i + 1]]) for i in range(len(pts) - 1)]

def azure_settings():
    """(khóa, vùng) của Azure Speech nếu đã cấu hình: biến AZURE_TTS_KEY/AZURE_TTS_REGION hoặc
    `python engine.py azure-set <vùng>`; ngược lại None (không dùng dự phòng)."""
    key = os.environ.get("AZURE_TTS_KEY", "").strip() or secret_get("azure_tts")
    region = os.environ.get("AZURE_TTS_REGION", "").strip() or str(load_json(SETTINGS_FILE).get("azure_tts_region", ""))
    return (key, region) if key and (region or os.environ.get("AZURE_TTS_ENDPOINT")) else None


def azure_fetch(text, voice, rate_s, pitch_s, az, timeout=30):
    """Gọi Azure Speech REST (cùng tên giọng Neural với Edge). Chỉ dùng cho câu lẻ (không có mốc từ để cắt lô)."""
    import urllib.request
    from xml.sax.saxutils import escape
    key, region = az
    lang = "-".join(voice.split("-")[:2]) or "en-US"
    attrs = (f' rate="{rate_s}"' if rate_s else "") + (f' pitch="{pitch_s}"' if pitch_s else "")
    inner = f"<prosody{attrs}>{escape(text)}</prosody>" if attrs else escape(text)
    ssml = (f"<speak version='1.0' xml:lang='{lang}' xmlns='http://www.w3.org/2001/10/synthesis'>"
            f"<voice name='{voice}'>{inner}</voice></speak>")
    url = os.environ.get("AZURE_TTS_ENDPOINT") or f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"
    req = urllib.request.Request(url, data=ssml.encode("utf-8"), method="POST", headers={
        "Ocp-Apim-Subscription-Key": key, "Content-Type": "application/ssml+xml",
        "X-Microsoft-OutputFormat": "audio-24khz-48kbitrate-mono-mp3", "User-Agent": "VideoToolPro"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    if len(data) < 500:
        raise RuntimeError("Azure trả về âm thanh rỗng")
    return data


async def edge_fetch(text, voice, rate_s, pitch_s, proxy, deadline, want_bounds):
    """Gọi Edge TTS với tham số làm sạch, tránh lỗi parameters khi pitch=0Hz."""
    import edge_tts
    async def work():
        kw = {}
        if rate_s:
            kw["rate"] = rate_s
        if pitch_s:
            kw["pitch"] = pitch_s
        if proxy:
            kw["proxy"] = proxy
        full = dict(connect_timeout=15, receive_timeout=40)
        if want_bounds:
            full["boundary"] = "WordBoundary"
        comm = None
        for extra in (full, {k: v for k, v in full.items() if k == "boundary"}, {}):
            try:
                comm = edge_tts.Communicate(text, voice, **kw, **extra)
                break
            except TypeError:
                swallow("L1236")
                continue
        if comm is None:
            raise RuntimeError("Không khởi tạo được edge_tts.Communicate")
        audio, bounds = bytearray(), []
        async for ch in comm.stream():
            t = ch.get("type")
            if t == "audio":
                audio += ch["data"]
            elif want_bounds and t in ("WordBoundary", "SentenceBoundary"):
                off, dur = ch.get("offset", 0), ch.get("duration", 0)
                bounds.append({"start": off / 1e7, "end": (off + dur) / 1e7, "text": ch.get("text", "")})
        if len(audio) < 500:
            raise RuntimeError("No audio was received (file giọng đọc rỗng)")
        return bytes(audio), bounds

    task = asyncio.ensure_future(work())
    done, _ = await asyncio.wait({task}, timeout=deadline)
    if not done:
        task.cancel()
        try:
            await asyncio.wait({task}, timeout=5)
        except Exception:
            swallow("L1258")
        raise asyncio.TimeoutError(f"quá {deadline:.0f}s không phản hồi")
    return task.result()

_SPILLED = np.zeros(0, dtype=np.float32)      # dấu hiệu: audio của câu này nằm trên đĩa (cache), nạp lại khi cần


class TTSBuilder:
    GAP = 0.05

    def __init__(self, cfg, rep, cancel, translator=None):
        self.cfg = cfg
        self.rep = rep
        self.cancel = cancel
        self.translator = translator
        self.cache_dir = cfg["work"] / "tts_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.voices = [v.split(" ")[0] for v in TARGETS[cfg["target"]]["voices"]]
        self.default_voice = cfg["voice"].split(" ")[0]
        self.last_items = []

    def _prep(self, cues):
        items = []
        for c in cues:
            tag, plain = strip_voice_tag(c["text"])
            voice = self.voices[tag] if tag is not None and tag < len(self.voices) else self.default_voice
            speak = tts_sanitize(plain)

            if self.cfg["target"] == "Tiếng Việt":
                speak = normalize_numbers_vietnamese(speak)

            items.append({"cue": c, "voice": voice, "speak": speak, "tag": tag, "plain": plain})
        return items

    def _cache_path(self, voice, text):
        key = f"{voice}|{self.cfg['rate']}|{self.cfg.get('pitch', 0)}|{text}"
        return self.cache_dir / (hashlib.md5(key.encode("utf-8")).hexdigest() + ".mp3")

    def _cached(self, voice, text):
        p = self._cache_path(voice, text)
        for q in (p.with_suffix(".wav"), p):
            try:
                if q.is_file() and q.stat().st_size > 500:
                    return q
            except OSError:
                swallow("L1300")
        return None

    def _synth_all(self, items, progress):
        import edge_tts
        try:
            from importlib.metadata import version as _v
            ver = _v("edge-tts")
        except Exception:
            ver = "?"

        todo, seen = [], set()
        for it in items:
            if not it["speak"]:
                continue
            path = self._cache_path(it["voice"], it["speak"])
            if str(path) in seen:
                continue
            seen.add(str(path))
            if self._cached(it["voice"], it["speak"]) is None:
                todo.append(it)

        total = max(1, len(seen))
        if seen:
            self.rep.status(f"🎙 Giọng đọc: {len(seen) - len(todo)} câu dùng cache · gọi mới {len(todo)} câu"
                            + (f"  (Azure dự phòng: {'có' if azure_settings() else 'chưa cấu hình'})" if todo else ""), "#00d2ff")
        state = {"done": len(seen) - len(todo), "fail": None, "last_ok": time.monotonic(), "warned_align": False}
        gate = {"until": 0.0, "streak": 0, "level": 0, "next": 0.0}

        # Sửa lỗi tham số Pitch: Không gửi nếu pitch bằng 0
        rate_val = int(self.cfg.get("rate", 0))
        pitch_val = int(self.cfg.get("pitch", 0))
        rate_s = f"{rate_val:+d}%" if rate_val != 0 else None
        pitch_s = f"{pitch_val:+d}Hz" if pitch_val != 0 else None

        conc = max(1, min(int(self.cfg.get("tts_concurrency", 1)), 2))
        base_timeout = max(20, min(int(self.cfg.get("tts_timeout", 40)), 90))
        use_batch = bool(self.cfg.get("tts_batch", True))
        proxies = [p for p in re.split(r"[,;\s]+", str(self.cfg.get("tts_proxy") or "").strip()) if p]

        # Đã sửa: Gộp vừa đủ (tối đa 6 câu hoặc 1000 byte), chống nghẽn và chống lỗi tham số
        MAX_BYTES, MAX_CUES, STALL = 1000, 6, 420

        def check():
            if self.cancel.is_set():
                raise Cancelled()

        async def sleep_c(sec):
            end_t = time.monotonic() + sec
            while time.monotonic() < end_t:
                check()
                await asyncio.sleep(min(0.5, max(0.0, end_t - time.monotonic())))

        async def pace():
            now = time.monotonic()
            slot = max(now, gate["next"])
            gate["next"] = slot + random.uniform(0.6, 1.4)
            if slot > now:
                await sleep_c(slot - now)

        async def cooldown_wait():
            while time.monotonic() < gate["until"]:
                check()
                await asyncio.sleep(0.5)

        def gate_fail(err):
            state["fail"] = err
            gate["streak"] += 1
            if gate["streak"] >= 2 and time.monotonic() >= gate["until"]:
                gate["level"] = min(gate["level"] + 1, 5)
                cool = min(180, 15 * 2 ** (gate["level"] - 1))
                gate["until"] = time.monotonic() + cool
                gate["streak"] = 0
                self.rep.log(f"⚠ Edge TTS đang nghỉ chống giới hạn ({str(err)[:60]}) -> chờ {cool}s...")

        def gate_ok():
            gate["streak"] = 0
            gate["level"] = max(0, gate["level"] - 1)
            state["last_ok"] = time.monotonic()

        def store_single(it, data):
            path = self._cache_path(it["voice"], it["speak"])
            tmp = f"{path}.{random.randint(0, 10 ** 9)}.tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            if os.path.getsize(tmp) < 500:
                os.remove(tmp)
                raise RuntimeError("file giọng đọc rỗng")
            os.replace(tmp, path)

        def store_batch(job, data, bounds):
            tmp = self.cache_dir / f"batch_{job['k']}_{random.randint(0, 10 ** 9)}.mp3.tmp"
            try:
                with open(tmp, "wb") as f:
                    f.write(data)
                a = decode_segment(tmp)
            finally:
                try:
                    os.remove(tmp)
                except OSError:
                    swallow("L1397")
            gaps = align_batch([it["speak"] for it in job["items"]], bounds, a.size / TTS_SR)
            if gaps is None:
                raise _AlignFail()
            parts = cut_by_gaps(a, gaps)
            for p in parts:
                if p.size < int(0.05 * TTS_SR) or float(np.max(np.abs(p))) < 0.003:
                    raise _AlignFail()
            for it, p in zip(job["items"], parts):
                wp = self._cache_path(it["voice"], it["speak"]).with_suffix(".wav")
                tw = Path(str(wp) + ".tmp")
                write_wav_mono(tw, p, TTS_SR)
                os.replace(tw, wp)

        async def run_job_edge(job, sem, tries=3):
            loop = asyncio.get_running_loop()
            async with sem:
                for attempt in range(tries):
                    check()
                    if time.monotonic() - state["last_ok"] > STALL:
                        return False
                    if az and not job["batch"] and (state.get("azure_first") or time.monotonic() < gate["until"]):
                        return "AZURE"                  # Edge đang nghỉ/lỗi liên tục: khỏi chờ, dùng Azure ngay
                    await cooldown_wait()
                    if all(self._cached(it["voice"], it["speak"]) for it in job["items"]):
                        return True
                    await pace()
                    proxy = proxies[(job["k"] + attempt) % len(proxies)] if proxies else None
                    try:
                        data, bounds = await edge_fetch(job["text"], job["voice"], rate_s, pitch_s, proxy,
                                                        job["deadline"], job["batch"])
                        if job["batch"]:
                            await loop.run_in_executor(None, store_batch, job, data, bounds)
                        else:
                            store_single(job["items"][0], data)
                        gate_ok()
                        state["done"] += len(job["items"])
                        progress(min(1.0, state["done"] / total))
                        return True
                    except Cancelled:
                        raise
                    except _AlignFail:
                        gate_ok()
                        if not state["warned_align"]:
                            state["warned_align"] = True
                            self.rep.log("ℹ Lô không cắt khớp được -> tự chuyển sang đọc lẻ từng câu.")
                        return False
                    except Exception as e:
                        err_str = str(e)
                        # Nếu server từ chối lô, lập tức bỏ qua lô và chuyển sang đọc lẻ mà không bắt đợi 15s/30s
                        if job["batch"] and ("No audio was received" in err_str or "parameters are correct" in err_str):
                            gate_ok()
                            if not state["warned_align"]:
                                state["warned_align"] = True
                                self.rep.log("ℹ Server từ chối lô gộp -> tự chuyển sang đọc lẻ từng câu.")
                            return False
                        gate_fail(e)
                        await sleep_c(min(15, 2 ** attempt) + random.uniform(0.2, 0.8))
            return False

        az = azure_settings()                           # None nếu không cấu hình TTS dự phòng

        async def azure_job(job):
            loop = asyncio.get_running_loop()
            it = job["items"][0]
            try:
                check()
                data = await loop.run_in_executor(None, lambda: azure_fetch(it["speak"], it["voice"], rate_s, pitch_s, az))
                store_single(it, data)
            except Cancelled:
                raise
            except Exception as e:
                swallow("azure_job")
                self.rep.log(f"⚠ TTS dự phòng (Azure) cũng lỗi: {str(e)[:80]}")
                return False
            state["done"] += 1
            state["last_ok"] = time.monotonic()
            progress(min(1.0, state["done"] / total))
            return True

        async def run_job(job, sem):
            """Edge-TTS trước; câu lẻ lỗi hẳn (hoặc Edge đang nghỉ chống giới hạn) thì chuyển sang Azure nếu có cấu hình.
            Quyết định được đưa ra SAU khi giành được lượt chạy, nên các câu xếp hàng phía sau đi thẳng Azure, không chờ."""
            single_az = bool(az) and not job["batch"]
            # có Azure dự phòng thì chỉ thử Edge 2 lần cho câu lẻ (không chờ cả chuỗi lùi 1s+2s+4s và đợt nghỉ 15-60s)
            ok = await run_job_edge(job, sem, 2 if single_az else 3)
            if ok is True or not single_az:
                return ok
            if all(self._cached(it["voice"], it["speak"]) for it in job["items"]):
                return True
            ok = await azure_job(job)
            if ok:
                state["edge_fails"] = state.get("edge_fails", 0) + 1
                if not state.get("azure_warned"):
                    state["azure_warned"] = True
                    self.rep.log("ℹ Edge-TTS lỗi -> dùng Azure Speech dự phòng cho các câu này.")
                if state["edge_fails"] >= 3 and not state.get("azure_first"):
                    state["azure_first"] = True
                    self.rep.log("ℹ Edge-TTS lỗi liên tiếp -> chuyển hẳn sang Azure cho phần còn lại.")
            return ok

        async def run_jobs(jobs, n):
            sem = asyncio.Semaphore(n)
            tasks = [asyncio.ensure_future(run_job(j, sem)) for j in jobs]
            try:
                await asyncio.gather(*tasks)
            except Cancelled:
                # Bấm Hủy: không bỏ ngang các mẻ đang tải dở - cho chúng kịp xong và LƯU CACHE (tối đa 8s),
                # nếu không lần chạy sau sẽ phải gọi lại giọng cho đúng những câu đó.
                running = [t for t in tasks if not t.done()]
                if running:
                    self.rep.log("⏳ Đang chờ mẻ giọng đọc đang tải dở hoàn tất để giữ cache (tối đa 8s)...")
                    await asyncio.wait(running, timeout=8)
                raise

        def single_job(k, it):
            return {"k": k, "items": [it], "text": it["speak"], "voice": it["voice"],
                    "batch": False, "deadline": base_timeout}

        def make_batches(its):
            by_voice, jobs, k = {}, [], 0
            for it in its:
                by_voice.setdefault(it["voice"], []).append(it)
            def mk(cur, k):
                if len(cur) == 1:
                    return single_job(k, cur[0])
                text = " ".join(_end_punct(x["speak"]) for x in cur)
                return {"k": k, "items": cur, "text": text, "voice": cur[0]["voice"], "batch": True,
                        "deadline": base_timeout + 0.03 * len(text.encode("utf-8"))}
            for voice, lst in by_voice.items():
                cur, size = [], 0
                for it in lst:
                    b = len(_end_punct(it["speak"]).encode("utf-8")) + 1
                    if cur and (size + b > MAX_BYTES or len(cur) >= MAX_CUES):
                        jobs.append(mk(cur, k)); k += 1
                        cur, size = [], 0
                    cur.append(it)
                    size += b
                if cur:
                    jobs.append(mk(cur, k)); k += 1
            return jobs

        async def heartbeat():
            while True:
                await asyncio.sleep(15)
                left = gate["until"] - time.monotonic()
                msg = f"⏳ TTS: {state['done']}/{total} câu"
                if left > 1:
                    msg += f" | đang nghỉ chống chặn, còn {left:.0f}s"
                self.rep.log(msg)

        def unresolved(its):
            return [it for it in its if self._cached(it["voice"], it["speak"]) is None]

        async def main():
            hb = asyncio.ensure_future(heartbeat())
            try:
                pending = list(todo)
                state["last_ok"] = time.monotonic()
                if use_batch and len(pending) > 1:
                    jobs = make_batches(pending)
                    self.rep.log(f"📦 Gộp {len(pending)} câu thành {len(jobs)} mẻ nhỏ (tối đa {MAX_CUES} câu/mẻ)")
                    await run_jobs(jobs, conc)
                    pending = unresolved(pending)
                    if pending:
                        self.rep.log(f"↻ Còn {len(pending)} câu -> đọc lẻ từng câu")
                for n, wait in ((conc, 0), (1, 10), (1, 20)):
                    if not pending:
                        break
                    if wait:
                        self.rep.log(f"⏳ Còn {len(pending)} câu, nghỉ {wait}s rồi đọc tiếp...")
                        await sleep_c(wait)
                    state["last_ok"] = time.monotonic()
                    await run_jobs([single_job(k, it) for k, it in enumerate(pending)], n)
                    pending = unresolved(pending)
                return pending
            except Cancelled:
                return []
            finally:
                hb.cancel()

        if todo:
            self.rep.log(f"⚡ TTS: {len(todo)} câu chưa có cache (edge-tts {ver}) | {conc} luồng"
                         + (f" | {len(proxies)} proxy" if proxies else ""))
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(main())
            finally:
                try:
                    left_tasks = [t for t in asyncio.all_tasks(loop) if not t.done()]
                    for t in left_tasks:
                        t.cancel()
                    if left_tasks:
                        loop.run_until_complete(asyncio.wait(left_tasks, timeout=5))
                except Exception:
                    swallow("L1550")
                try:
                    loop.close()
                except Exception:
                    swallow("L1554")
        check_cancel(self.cancel)
        missing = unresolved(todo)
        if missing:
            for it in missing[:15]:
                self.rep.log(f"✗ Câu lỗi #{it['cue'].get('id', '?')}: {it['speak'][:90]!r}")
            raise RuntimeError(
                f"Không tạo được giọng đọc cho {len(missing)} câu. Lỗi cuối: {state['fail']}\n"
                f"Cách xử lý: đợi vài phút rồi bấm render lại (file đã có cache sẽ được tái sử dụng).")
        self.rep.log(f"✓ TTS hoàn tất: {len(seen)} câu duy nhất; cache được giữ lại.")

    AUDIO_RAM_BUDGET = 300 * 1024 * 1024      # byte audio giữ sẵn trong RAM; phần vượt được nạp lại từ cache khi ghép

    def _load(self, items):
        used = 0
        for it in items:
            if not it["speak"]:
                it["audio"] = None
                continue
            raw = decode_segment(self._cached(it["voice"], it["speak"]))
            it["raw_dur"] = raw.size / TTS_SR
            it["lead"], it["tail"], _v = silence_info(raw)
            a = trim_silence(raw)
            it["voiced"] = silence_info(a)[2]
            it["dur"] = a.size / TTS_SR
            if used + a.nbytes <= self.AUDIO_RAM_BUDGET:
                it["audio"] = a
                used += a.nbytes
            else:
                it["audio"] = _SPILLED                # có audio nhưng không giữ trong RAM (dự án rất dài)

    def _plan(self, items, video_dur):
        max_speed = float(self.cfg["max_speed"])
        sync = bool(self.cfg["auto_sync"])
        prev_end = -1.0
        active = [it for it in items if it["audio"] is not None]
        for k, it in enumerate(active):
            c = it["cue"]

            if c["start"] > prev_end + 0.4:
                start = c["start"]
            else:
                start = max(c["start"], prev_end + self.GAP)

            nxt = active[k + 1]["cue"]["start"] if k + 1 < len(active) else video_dur
            avail = max(0.3, nxt - self.GAP - start)
            cue_dur = max(0.3, c["end"] - c["start"])
            dur = it["dur"]
            speed = 1.0
            it["need"] = 1.0
            if sync and dur > max(cue_dur * 1.03, avail):
                it["need"] = dur / avail
                speed = min(it["need"], max_speed)
            elif dur > avail:
                it["need"] = dur / avail
            real_dur = dur / speed
            it["speed"] = speed
            it["real_start"] = start
            it["real_dur"] = real_dur
            it["flag"] = ""
            if sync and it["need"] > max_speed + 0.02:
                it["flag"] = "tràn"
            elif speed > 1.25:
                it["flag"] = "nhanh"
            if start - c["start"] > 1.0:
                it["flag"] = "trễ"
            prev_end = start + real_dur

    def prepare(self, cues, video_dur, progress):
        """Chỉ tạo giọng + đo thời lượng + lập kế hoạch (không ghép, không AI rút gọn) - dùng cho Smart Sync."""
        items = self._prep(cues)
        self._synth_all(items, lambda f: progress(f * 0.85))
        self._load(items)
        self._plan(items, video_dur)
        progress(1.0)
        return items

    def build(self, cues, video_dur, progress):
        items = self._prep(cues)
        self.rep.status(f"⏳ Đang tạo giọng đọc cho {len(items)} câu thoại...", "#00d2ff")
        self._synth_all(items, lambda f: progress(f * 0.5))
        self.rep.status("⏳ Đang giải mã và phân tích thời lượng giọng đọc...", "#00d2ff")
        self._load(items)
        self._plan(items, video_dur)

        if (self.cfg.get("ai_shorten") and self.translator and self.cfg["auto_sync"]):
            over = [it for it in items if it["audio"] is not None and it["need"] > self.cfg["max_speed"] + 0.02]
            if over:
                self.rep.log(f"✂ {len(over)} câu đọc không kịp -> nhờ AI rút gọn...")
                reqs = []
                for it in over:
                    u = count_units(it["plain"], self.cfg["target"])
                    ratio = (self.cfg["max_speed"] / it["need"]) * 0.92
                    reqs.append({"id": it["cue"]["id"], "text": it["plain"], "max_units": max(2, int(u * ratio))})
                # AI viết lại KHÁC NHAU mỗi lần -> nếu không lưu, lần chạy sau câu đổi chữ -> trượt cache giọng
                # -> phải gọi lại giọng (và gọi lại AI). Lưu kết quả theo (ngôn ngữ, giới hạn, câu gốc).
                sh_path = self.cfg["work"] / "shorten_cache.json"
                sh_cache = load_json(sh_path) or {}
                if not isinstance(sh_cache, dict):
                    sh_cache = {}

                def sh_key(r):
                    return hashlib.md5(f"{self.cfg['target']}|{r['max_units']}|{r['text']}".encode("utf-8")).hexdigest()
                new = {r["id"]: sh_cache[sh_key(r)] for r in reqs if sh_key(r) in sh_cache}
                ask = [r for r in reqs if r["id"] not in new]
                if new:
                    self.rep.log(f"✂ Dùng lại {len(new)} câu rút gọn đã lưu (không gọi AI, giọng đọc lấy từ cache).")
                if ask:
                    try:
                        got = self.translator.shorten(ask)
                    except FatalAPIError as e:
                        self.rep.log(f"⚠ Bỏ qua rút gọn: {e}")
                        got = {}
                    for r in ask:
                        t = got.get(r["id"])
                        if t and len(t) < len(r["text"]):
                            sh_cache[sh_key(r)] = t
                            new[r["id"]] = t
                    try:
                        save_json(sh_path, sh_cache)
                    except Exception:
                        swallow("L1668")
                changed = 0
                for it in over:
                    t = new.get(it["cue"]["id"])
                    if t and len(t) < len(it["plain"]):
                        it["cue"]["text"] = (f"[{['nam', 'nữ'][it['tag']]}] " if it["tag"] is not None else "") + t
                        changed += 1
                if changed:
                    items = self._prep([it["cue"] for it in items])
                    self._synth_all(items, lambda f: progress(0.5 + f * 0.1))
                    self._load(items)
                    self._plan(items, video_dur)
                    self.rep.log(f"✂ Đã rút gọn {changed} câu và tạo lại giọng đọc.")

        self.rep.status("⏳ Đang ghép các câu thoại thành track âm thanh...", "#00d2ff")
        check_cancel(self.cancel)
        total_samples = int((video_dur + 2) * TTS_SR)
        master = np.zeros(total_samples, dtype=np.float32)
        report = []
        act = [it for it in items if it["audio"] is not None]
        for k, it in enumerate(act):
            check_cancel(self.cancel)
            a = it["audio"]
            if it["speed"] > 1.01 or a is _SPILLED:
                a = trim_silence(decode_segment(self._cached(it["voice"], it["speak"]), it["speed"]))
            rms = float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0
            if rms > 1e-5:
                a = a * float(np.clip(0.12 / rms, 0.5, 3.0))
            peak = float(np.max(np.abs(a))) if a.size else 0.0
            if peak > 0.95:
                a = a * (0.95 / peak)
            fade = min(int(0.008 * TTS_SR), a.size // 4)
            if fade > 0:
                ramp = np.linspace(0, 1, fade, dtype=np.float32)
                a = a.copy()
                a[:fade] *= ramp
                a[-fade:] *= ramp[::-1]
            s = int(it["real_start"] * TTS_SR)
            e = min(total_samples, s + a.size)
            if s < total_samples:
                master[s:e] += a[:e - s]
            it["real_dur"] = a.size / TTS_SR
            report.append({"id": it["cue"]["id"], "start": it["cue"]["start"], "real_start": it["real_start"],
                           "real_end": it["real_start"] + it["real_dur"], "speed": it["speed"],
                           "flag": it["flag"], "text": it["plain"]})
            progress(0.6 + 0.4 * (k + 1) / max(1, len(act)))
        master = np.clip(master, -1.0, 1.0)
        out = self.cfg["work"] / "tts_master.wav"
        write_wav_mono(out, master, TTS_SR)
        new_cues = [it["cue"] for it in items]
        self.last_items = items
        return out, report, new_cues

# ============================================================ SMART AUDIO SYNC (phân tích sau khi ghép track)
SEV_RANK = {"ok": 0, "info": 1, "warn": 2, "error": 3}
ISSUE_LABEL = {"overlap": "Bị chồng lấn", "overflow": "Không kịp thời gian", "fast": "Đọc quá nhanh",
               "late": "Bị trễ", "short": "Mốc quá ngắn", "gap": "Khoảng trống lớn", "silent": "Không đọc"}

def prepare_cues_for_sync(cues, video_dur=None, min_dur=0.3):
    """Sắp xếp + loại dòng trống, GIỮ NGUYÊN phần chồng lấn để Smart Sync còn phát hiện được."""
    out = [dict(c) for c in cues if c["text"].strip()]
    out.sort(key=lambda c: c["start"])
    for i, c in enumerate(out, 1):
        if c["end"] < c["start"] + min_dur:
            c["end"] = c["start"] + min_dur
        c["id"] = i
    return out

def build_sync_analysis(items, video_dur, max_speed, auto_sync=True, has_key=False):
    gap = TTSBuilder.GAP
    active = [k for k, it in enumerate(items) if it.get("audio") is not None]
    nxt_of = {}
    for pos, k in enumerate(active):
        nxt_of[k] = items[active[pos + 1]]["cue"]["start"] if pos + 1 < len(active) else None
    rows, prev_row, prev_cue = [], None, None
    for k, it in enumerate(items):
        c = it["cue"]
        row = dict(id=c["id"], idx=k, text=c["text"], plain=it["plain"], speak=it["speak"], tag=it["tag"],
                   voice=it["voice"], start=c["start"], end=c["end"], cue_dur=c["end"] - c["start"],
                   has_audio=it.get("audio") is not None, issues=[], fixes=[], sev="ok", label="Đồng bộ tốt",
                   real_start=c["start"], real_end=c["end"], tts_dur=0.0, speed=1.0, need=1.0,
                   lead=0.0, tail=0.0, voiced=0.0, gap_before=0.0)

        def add(kind, sev, msg):
            row["issues"].append(dict(kind=kind, sev=sev, msg=msg))

        def fix(key, label, desc, **kw):
            if not any(f["key"] == key for f in row["fixes"]):
                row["fixes"].append(dict(key=key, label=label, desc=desc, **kw))

        if not row["has_audio"]:
            add("silent", "info", "Không có giọng đọc (chỉ chứa ký hiệu / âm nền).")
        else:
            dur, rs, rd = it["dur"], it["real_start"], it["real_dur"]
            re_, speed, need = rs + rd, it["speed"], it["need"]
            nxt = nxt_of[k]
            avail = max(0.3, (nxt if nxt is not None else video_dur) - gap - rs)
            row.update(real_start=rs, real_end=re_, tts_dur=dur, speed=speed, need=need, avail=avail,
                       lead=it.get("lead", 0.0), tail=it.get("tail", 0.0), voiced=it.get("voiced", 0.0))
            delay = rs - c["start"]
            # 1. chồng lấn
            ov_src = (prev_cue["end"] - c["start"]) if prev_cue else 0.0
            ov_spk = (prev_row["real_end"] - c["start"]) if prev_row else 0.0
            ov = max(ov_src, ov_spk)
            if prev_cue is not None and ov > 0.05:
                msg = f"Chồng lấn {ov:.2f} giây với câu {prev_cue['id']:02d}."
                if delay > 0.05:
                    msg += f" Giọng bị đẩy trễ {delay:.2f}s."
                add("overlap", "error" if (ov >= 0.15 or delay > 0.5) else "warn", msg)
                if ov_spk <= 0.05:
                    fix("trim_prev", f"Cắt đuôi câu {prev_cue['id']:02d} (-{ov:.2f}s)",
                        f"Rút mốc kết thúc câu {prev_cue['id']:02d} về sát mốc bắt đầu câu này.")
                else:
                    fix("accept_timing", f"Dời câu về {fmt_srt_time(rs)}",
                        "Cập nhật mốc SRT theo thời điểm giọng đọc thực tế, đẩy các câu sau nếu cần.")
            # 2. không kịp / tràn
            if auto_sync and need > max_speed + 0.02:
                miss = dur / max_speed - avail
                add("overflow", "error", f"Không kịp: cần {need:.2f}x nhưng tối đa {max_speed:.2f}x (thiếu ~{max(0.0, miss):.2f}s).")
                if has_key:
                    fix("shorten", "Rút gọn câu dịch bằng AI", "AI viết lại câu ngắn hơn, giữ nghĩa và tên riêng.")
                if nxt is not None and 0 < miss <= 3.0:
                    fix("shift_next", f"Dời câu sau lùi {miss + gap:.2f}s",
                        "Nhường thêm thời gian cho câu này bằng cách đẩy câu kế tiếp (và các câu sau nếu cần).",
                        delta=miss + gap)
                if max_speed < need <= 1.4:
                    fix("raise_speed", f"Tăng tốc tối đa lên {need + 0.02:.2f}x",
                        "Áp dụng cho TOÀN BỘ video (thanh 'Tăng tốc đọc tối đa').", value=round(need + 0.02, 2))
            elif not auto_sync and need > 1.02:
                add("overflow", "warn", f"Giọng dài hơn khoảng trống {need - 1:.0%}, sẽ tràn sang câu sau.")
                if has_key:
                    fix("shorten", "Rút gọn câu dịch bằng AI", "AI viết lại câu ngắn hơn, giữ nghĩa và tên riêng.")
            elif auto_sync and speed > 1.25:
                add("fast", "warn", f"Đọc nhanh {speed:.2f}x (nên ≤ 1.25x).")
                if has_key:
                    fix("shorten", "Rút gọn câu dịch bằng AI", "AI viết lại câu ngắn hơn để đọc chậm lại.")
            elif auto_sync and speed > 1.10:
                add("fast", "info", f"Tăng tốc nhẹ {speed:.2f}x.")
            # 3. trễ so với mốc
            if delay > 1.0:
                add("late", "error" if delay > 2.5 else "warn", f"Giọng bị trễ {delay:.1f}s so với mốc gốc.")
                fix("accept_timing", f"Dời câu về {fmt_srt_time(rs)}",
                    "Cập nhật mốc SRT theo thời điểm giọng đọc thực tế, đẩy các câu sau nếu cần.")
            # 4. mốc quá ngắn
            if row["cue_dur"] < 0.3 or (rd > row["cue_dur"] * 3 and row["cue_dur"] < 1.0):
                add("short", "warn", f"Mốc thời gian quá ngắn ({row['cue_dur']:.2f}s) so với giọng đọc ({rd:.2f}s).")
                fix("extend_end", "Kéo dài mốc kết thúc", "Mốc kết thúc = thời điểm giọng đọc thực tế kết thúc.")
            # 5. khoảng trống bất thường
            if prev_row is not None:
                row["gap_before"] = rs - prev_row["real_end"]
                if row["gap_before"] > 4.0:
                    add("gap", "info", f"Khoảng trống {row['gap_before']:.1f}s trước câu này (kiểm tra có thiếu thoại không).")
            prev_row = row
        prev_cue = c
        if row["issues"]:
            top = max(row["issues"], key=lambda i: SEV_RANK[i["sev"]])
            row["sev"] = top["sev"]
            row["label"] = ISSUE_LABEL[top["kind"]] if top["sev"] != "ok" else "Đồng bộ tốt"
        rows.append(row)
    n_err = sum(1 for r in rows if r["sev"] == "error")
    n_warn = sum(1 for r in rows if r["sev"] == "warn")
    return dict(rows=rows, duration=video_dur,
                summary=dict(total=len(rows), errors=n_err, warns=n_warn, need_fix=n_err + n_warn,
                             ok=sum(1 for r in rows if r["sev"] in ("ok", "info"))))

def _ripple(cues, i, min_gap=0.05):
    for j in range(i + 1, len(cues)):
        need = cues[j - 1]["end"] + min_gap - cues[j]["start"]
        if need <= 0:
            break
        cues[j]["start"] += need
        cues[j]["end"] += need

def apply_sync_fix(cues, row, key, fix=None):
    """Áp dụng một đề xuất sửa timing lên danh sách cue (trả về bản sao). 'shorten' xử lý riêng bằng AI."""
    cues = [dict(c) for c in cues]
    i = row["idx"]
    c = cues[i]
    if key == "accept_timing":
        c["start"], c["end"] = row["real_start"], max(row["real_end"], row["real_start"] + 0.3)
        if i > 0 and cues[i - 1]["end"] > c["start"] - 0.01:
            cues[i - 1]["end"] = max(cues[i - 1]["start"] + 0.05, c["start"] - 0.01)
        _ripple(cues, i)
    elif key == "trim_prev" and i > 0:
        cues[i - 1]["end"] = max(cues[i - 1]["start"] + 0.05, c["start"] - 0.01)
    elif key == "extend_end":
        c["end"] = max(c["end"], row["real_end"], c["start"] + 0.5)
        _ripple(cues, i)
    elif key == "shift_next" and i + 1 < len(cues):
        d = float((fix or {}).get("delta", 0.3))
        cues[i + 1]["start"] += d
        cues[i + 1]["end"] += d
        _ripple(cues, i + 1)
    return cues

def ai_shorten_rows(cfg, rep, cancel, rows):
    """Nhờ AI rút gọn các câu (rows) -> {id: text mới}."""
    tr = Translator(cfg, rep, cancel)
    ms = float(cfg["max_speed"])
    reqs = []
    for r in rows:
        u = count_units(r["plain"], cfg["target"])
        target = ms if r["need"] > ms + 0.02 else 1.1
        ratio = (target / max(r["need"], 1.0)) * 0.92
        reqs.append({"id": r["id"], "text": r["plain"], "max_units": max(2, min(u - 1, int(u * ratio)))})
    return tr.shorten(reqs)

def apply_shortened(cues, rows, new):
    cues = [dict(c) for c in cues]
    changed = 0
    for r in rows:
        t = new.get(r["id"])
        if t and len(t) < len(r["plain"]):
            pre = f"[{['nam', 'nữ'][r['tag']]}] " if r["tag"] is not None else ""
            cues[r["idx"]]["text"] = pre + t
            changed += 1
    return cues, changed

def run_sync_analysis(cfg, rep, cancel, cues, progress=None):
    dur = cfg["info"]["duration"]
    cues = prepare_cues_for_sync(cues, dur)
    tts = TTSBuilder(cfg, rep, cancel)
    items = tts.prepare(cues, dur, progress or (lambda f: None))
    res = build_sync_analysis(items, dur, float(cfg["max_speed"]), bool(cfg["auto_sync"]), bool(cfg.get("api_key")))
    res["cues"] = cues
    return res

# ============================================================ VÙNG CHE: DÒ TỰ ĐỘNG
def detect_subtitle_zone(video_path, samples=24, cancel=None):
    import cv2
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return None
    rows_hits, col_hits, n_ok = None, None, 0
    lo = 0.10
    for k in range(samples):
        check_cancel(cancel)
        pos = int(total * (lo + 0.8 * k / max(1, samples - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, fr = cap.read()
        if not ok:
            continue
        h0, w0 = fr.shape[:2]
        scale = 640.0 / w0
        g = cv2.cvtColor(cv2.resize(fr, (640, int(h0 * scale))), cv2.COLOR_BGR2GRAY)
        H, W = g.shape
        half = g[int(H * 0.5):, :]
        sx = cv2.Sobel(half, cv2.CV_32F, 1, 0, ksize=3)
        edge = (np.abs(sx) > 120).astype(np.uint8)
        edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))
        dens = edge.mean(axis=1)
        hit = dens > 0.06
        if rows_hits is None:
            rows_hits = np.zeros(half.shape[0], dtype=np.float32)
            col_hits = np.zeros(half.shape[1], dtype=np.float32)
        rows_hits += hit
        band_rows = edge[hit]
        if band_rows.size:
            col_hits += (band_rows.mean(axis=0) > 0.15)
        n_ok += 1
    cap.release()
    if not n_ok or rows_hits is None:
        return None
    score = rows_hits / n_ok
    k = int(np.argmax(score))
    if score[k] < 0.4:
        return None
    thr = max(0.3, 0.6 * float(score[k]))
    top = bot = k
    gap = 0
    i = k - 1
    while i >= 0 and gap <= 3:
        gap = 0 if score[i] >= thr else gap + 1
        if score[i] >= thr:
            top = i
        i -= 1
    gap = 0
    i = k + 1
    while i < score.size and gap <= 3:
        gap = 0 if score[i] >= thr else gap + 1
        if score[i] >= thr:
            bot = i
        i += 1
    if bot - top + 1 < 6:
        return None
    half_h = score.size
    y0 = 0.5 + top / (2.0 * half_h)
    y1 = 0.5 + (bot + 1) / (2.0 * half_h)
    pad = 0.012
    y0, y1 = max(0.0, y0 - pad), min(1.0, y1 + pad)
    cols = np.where(col_hits / n_ok >= 0.15)[0]
    if cols.size:
        x0, x1 = np.percentile(cols, 2) / col_hits.size, np.percentile(cols, 98) / col_hits.size
        x0, x1 = max(0.0, x0 - 0.04), min(1.0, x1 + 0.04)
    else:
        x0, x1 = 0.07, 0.93
    return {"x": float(x0), "y": float(y0), "w": float(max(0.2, x1 - x0)), "h": float(max(0.03, y1 - y0))}

# ============================================================ PHỤ ĐỀ ASS + RENDER
AUDIO_MODES = ["Tách AI giữ nhạc nền (Demucs)", "Tắt hẳn âm thanh gốc", "Giữ âm thanh gốc (nhỏ, tự hạ khi có giọng)"]
MODE_DEMUCS, MODE_MUTE, MODE_KEEP = AUDIO_MODES

def ass_time(sec):
    sec = max(0.0, sec)
    cs = int(round(sec * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

def zone_px(z, W, H):
    bx = max(0, min(W - 2, int(W * z["x"])))
    by = max(0, min(H - 2, int(H * z["y"])))
    bw = max(2, min(W - bx, int(W * z["w"])))
    bh = max(2, min(H - by, int(H * z["h"])))
    return bx, by, bw, bh

def sub_anchor(cfg, W, H):
    z = cfg["zones"][0] if cfg.get("zones") else None
    if cfg.get("sub_pos") == "Theo vùng che 1" and z and z.get("enabled"):
        cx = z["x"] + z["w"] / 2.0
        cy = z["y"] + z["h"] / 2.0
        if cfg.get("flip"):
            cx = 1.0 - cx
        zoom = max(1.0, float(cfg.get("zoom", 1.0)))
        if zoom > 1.01:
            cx = 0.5 + (cx - 0.5) * zoom
            cy = 0.5 + (cy - 0.5) * zoom
        return int(min(max(cx, 0.1), 0.9) * W), int(min(max(cy, 0.05), 0.95) * H)
    return None

def build_ass(cues, report, cfg, W, H, path):
    real_end = {r["id"]: r["real_end"] for r in report} if report else {}
    scale = H / 1080.0
    fsize = max(10, int(H * float(cfg.get("sub_size", 4.5)) / 100.0))
    outline = max(1, int(round(float(cfg.get("sub_outline", 2)) * scale * 1.5)))
    prim = hex_to_ass(cfg.get("sub_color", "#FFE600"))
    if cfg.get("sub_box"):
        border, outline_col, back_col, outl = 3, "&H70000000", "&H70000000", max(4, int(10 * scale))
    else:
        border, outline_col, back_col, outl = 1, "&H00000000", "&H80000000", outline
    anchor = sub_anchor(cfg, W, H)
    align = 5 if anchor else 2
    margin_v = int(H * 0.06)
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0",
        "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,"
        "Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,"
        "MarginV,Encoding",
        f"Style: Default,{cfg.get('sub_font', 'Arial')},{fsize},{prim},&H000000FF,{outline_col},{back_col},"
        f"-1,0,0,0,100,100,0,0,{border},{outl},0,{align},{int(W * 0.05)},{int(W * 0.05)},{margin_v},1",
        "", "[Events]",
        "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text",
    ]
    ordered = sorted(cues, key=lambda c: c["start"])
    for i, c in enumerate(ordered):
        _, plain = strip_voice_tag(c["text"])
        if not plain.strip():
            continue
        st = c["start"]
        en = max(c["end"], real_end.get(c["id"], c["end"]))
        if i + 1 < len(ordered):
            en = min(en, ordered[i + 1]["start"] - 0.02)
        en = max(en, st + 0.2)
        pos = f"{{\\an5\\pos({anchor[0]},{anchor[1]})}}" if anchor else ""
        lines.append(f"Dialogue: 0,{ass_time(st)},{ass_time(en)},Default,,0,0,0,,{pos}{ass_escape_text(plain)}")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines) + "\n")

def build_video_filter(cfg, W, H, burn_ass):
    parts, cur = [], "[0:v]"
    pre = ""
    if W != int(cfg["info"]["width"]) or H != int(cfg["info"]["height"]):
        pre = f"crop={W}:{H}:0:0,"
    if pre:
        parts.append(f"{cur}{pre.rstrip(',')}[v_even]")
        cur = "[v_even]"
    n = 0
    sigma_scale = max(0.4, H / 1080.0)
    for z in cfg.get("zones", []):
        if not z.get("enabled"):
            continue
        n += 1
        bx, by, bw, bh = zone_px(z, W, H)
        sigma = max(2.0, float(cfg["blur_power"]) * sigma_scale)
        parts.append(f"{cur}split=2[za{n}][zb{n}]")
        parts.append(f"[zb{n}]crop={bw}:{bh}:{bx}:{by},gblur=sigma={sigma:.1f}:steps=2[zc{n}]")
        parts.append(f"[za{n}][zc{n}]overlay={bx}:{by}[zv{n}]")
        cur = f"[zv{n}]"
    chain = []
    if cfg.get("flip"):
        chain.append("hflip")
    zoom = float(cfg.get("zoom", 1.0))
    if zoom > 1.01:
        cw, ch = make_even(W / zoom), make_even(H / zoom)
        cx, cy = make_even((W - cw) / 2), make_even((H - ch) / 2)
        chain.append(f"crop={cw}:{ch}:{cx}:{cy},scale={W}:{H}:flags=lanczos")
    if burn_ass:
        chain.append(f"ass={burn_ass}")
    speed = float(cfg.get("speed", 1.0))
    if abs(speed - 1.0) > 0.01:
        chain.append(f"setpts=PTS/{speed:.4f}")
    chain.append("format=yuv420p")
    parts.append(f"{cur}{','.join(chain)}[v_out]")
    return ";".join(parts)

def build_audio_filter(cfg, bgm_idx, tts_idx, mode):
    speed = float(cfg.get("speed", 1.0))
    fmt = "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo"
    f = [f"[{tts_idx}:a]{fmt},volume={cfg['tts_vol'] / 100.0:.2f}[tts0]"]
    if bgm_idx is None:
        f.append("[tts0]alimiter=limit=0.95[mix]")
    else:
        bv = cfg["bgm_vol"] / 100.0
        if mode == MODE_KEEP:
            bv = min(bv, 0.35)
        f.append(f"[{bgm_idx}:a]{fmt},volume={bv:.2f}[bgm]")
        duck = cfg.get("duck") or mode == MODE_KEEP
        if duck:
            ratio = 14 if mode == MODE_KEEP else 6
            f.append("[tts0]asplit=2[tts][tsc]")
            f.append(f"[bgm][tsc]sidechaincompress=threshold=0.03:ratio={ratio}:attack=20:release=400[bgmd]")
            f.append("[bgmd][tts]amix=inputs=2:duration=longest:dropout_transition=0,volume=2,alimiter=limit=0.95[mix]")
        else:
            f.append("[bgm][tts0]amix=inputs=2:duration=longest:dropout_transition=0,volume=2,alimiter=limit=0.95[mix]")

    if abs(speed - 1.0) > 0.01:
        f.append(f"[mix]atempo={speed:.4f}[a_out]")
    else:
        f.append("[mix]anull[a_out]")
    return ";".join(f)

def render_video(cfg, cues, report, tts_master, bgm_src, mode, out_path, rep, cancel, progress):
    info = cfg["info"]
    W, H = make_even(info["width"]), make_even(info["height"])
    speed = float(cfg.get("speed", 1.0))
    work = cfg["work"]
    ass_name = None
    if cfg.get("sub_burn", True):
        ass_name = "sub.ass"
        build_ass(cues, report, cfg, W, H, work / ass_name)
    vf = build_video_filter(cfg, W, H, ass_name)

    seg = cfg.get("segment")          # (t0, t1): render thử một đoạn ngắn (dùng bởi Audio Editor)
    ss = ["-ss", f"{seg[0]:.3f}", "-t", f"{seg[1] - seg[0]:.3f}"] if seg else []
    inputs = ss + ["-i", cfg["video"]]
    bgm_idx = None
    if bgm_src is not None:
        if str(bgm_src) == str(cfg["video"]):
            bgm_idx = 0
        else:
            inputs += ss + ["-i", str(bgm_src)]
            bgm_idx = 1
    inputs += ["-i", str(tts_master)]
    tts_idx = (1 if bgm_idx in (None, 0) else 2)
    af = build_audio_filter(cfg, bgm_idx, tts_idx, mode)
    graph = vf + ";" + af

    tmp_out = out_path.with_name(out_path.stem + ".part.mp4")
    total = ((seg[1] - seg[0]) if seg else info["duration"]) / speed if (seg or info["duration"]) else None
    codec_args, gpu = video_codec_args(cfg["encoder"], cfg["quality"])
    meta = ["-map_metadata", "-1", "-map_chapters", "-1"] if cfg.get("strip_meta") else []

    def attempt(vargs):
        args = inputs + ["-filter_complex_threads", "2", "-filter_complex", graph,
                        "-map", "[v_out]", "-map", "[a_out]"] + vargs + [
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest"] + meta + [str(tmp_out)]
        run_ffmpeg(args, total_sec=total, progress=progress, cancel=cancel,
                   log_path=str(work / "ffmpeg_render.log"), cwd=str(work))

    rep.status("⏳ FFmpeg đang render video (che sub + phụ đề + trộn âm thanh)...", "#00d2ff")
    try:
        try:
            attempt(codec_args)
        except RuntimeError:
            if not gpu:
                raise
            rep.log("⚠ Render GPU lỗi, tự chuyển sang CPU (libx264)...")
            cpu_args, _ = video_codec_args("CPU", cfg["quality"])
            attempt(cpu_args)
    except BaseException:
        try:
            tmp_out.unlink()
        except OSError:
            swallow("L2156")
        raise
    if not tmp_out.exists() or tmp_out.stat().st_size < 10000:
        raise RuntimeError("Render xong nhưng file đầu ra rỗng/hỏng.")
    os.replace(tmp_out, out_path)
    return out_path

def measure_volume(path):
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-i", str(path), "-vn", "-af", "volumedetect",
                            "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", **hide_kw())
        mean = re.search(r"mean_volume:\s*(-?[\d.]+) dB", r.stderr)
        mx = re.search(r"max_volume:\s*(-?[\d.]+) dB", r.stderr)
        return (float(mean.group(1)) if mean else None, float(mx.group(1)) if mx else None)
    except Exception:
        return None, None

def build_qa_report(cfg, cues, report, out_path, mode, notes):
    lines = [f"BÁO CÁO KIỂM TRA CHẤT LƯỢNG - {Path(out_path).name}", "=" * 60]
    spoken = {r["id"] for r in report}
    skipped = [c for c in cues if c["id"] not in spoken]
    fast = [r for r in report if r["flag"] == "nhanh"]
    over = [r for r in report if r["flag"] == "tràn"]
    late = [r for r in report if r["flag"] == "trễ"]
    lines += [f"- Tổng số câu: {len(cues)} | có giọng đọc: {len(report)} | không đọc (rỗng/ký hiệu): {len(skipped)}",
              f"- Câu phải đọc nhanh (>1.20x): {len(fast)}",
              f"- Câu vẫn không kịp thời gian dù đã tăng tốc tối đa: {len(over)}",
              f"- Câu bị trễ >1s so với mốc gốc: {len(late)}"]
    mean, mx = measure_volume(out_path)
    if mean is not None:
        lines.append(f"- Âm lượng đầu ra: trung bình {mean:.1f} dB, đỉnh {mx:.1f} dB")
        if mx is not None and mx > -0.3:
            lines.append("  ⚠ Đỉnh âm thanh sát 0 dB - có nguy cơ vỡ tiếng, hãy giảm âm lượng giọng/nhạc nền.")
        if mean < -32:
            lines.append("  ⚠ Âm lượng tổng khá nhỏ, hãy tăng âm lượng giọng đọc.")
    if mode == MODE_KEEP:
        lines.append("  ⚠ Đang giữ âm thanh gốc: giọng nói gốc vẫn còn (chỉ bị hạ nhỏ). Nên dùng chế độ Demucs.")
    for n in notes:
        lines.append("  ⚠ " + n)
    if over or late or fast:
        lines.append("")
        lines.append("Chi tiết các câu cần xem lại (sửa/rút gọn trong ô phụ đề rồi render lại):")
        for r in (over + late + fast)[:40]:
            lines.append(f"  #{r['id']} [{fmt_srt_time(r['start'])}] {r['flag']} x{r['speed']:.2f}: {r['text'][:70]}")
    if skipped:
        lines.append("")
        lines.append("Câu không được đọc: " + ", ".join(f"#{c['id']}" for c in skipped[:30]))
    text = "\n".join(lines)
    try:
        rp = Path(out_path).with_suffix(".baocao.txt")
        rp.write_text(text, encoding="utf-8")
    except Exception:
        swallow("L2209")
    return text

# ============================================================ PIPELINE
class Pipeline:
    def __init__(self, cfg, rep, cancel, sink=None, review_cb=None):
        self.cfg = cfg
        self.rep = rep
        self.cancel = cancel
        self.sink = sink
        self.review_cb = review_cb
        self.sp = StageProgress(rep)
        self.notes = []

    def _audio_ready(self):
        if not self.cfg["info"]["has_audio"]:
            raise RuntimeError("Video không có âm thanh, không thể nhận diện lời thoại. Hãy nạp file SRT có sẵn.")

    def _separate(self, lo, hi):
        try:
            v, b = run_demucs(self.cfg["video"], self.cfg["work"], self.cfg["demucs_model"], self.rep,
                              self.cancel, self.sp.sub(lo, hi, "Tách nhạc"))
            return v, b
        except Cancelled:
            raise
        except Exception as e:
            self.rep.log(f"⚠ Demucs lỗi: {e}")
            self.notes.append("Demucs không chạy được -> đã tắt hẳn âm thanh gốc để tránh lẫn giọng nước ngoài.")
            return None, None

    def transcribe_and_translate(self):
        cfg, rep = self.cfg, self.rep
        self._audio_ready()
        work = cfg["work"]
        src_audio, tag = cfg["video"], "orig"
        if cfg["audio_mode"] == MODE_DEMUCS:
            v, _b = self._separate(0.0, 0.35)
            if v is not None:
                src_audio, tag = str(v), "vocals"
        wav16 = work / f"whisper_16k_{tag}.wav"
        if not wav16.exists() or wav16.stat().st_size < 4096:
            rep.status("⏳ Đang chuẩn bị âm thanh cho Whisper...", "#ffcc00")
            ffmpeg_to_wav(src_audio, str(wav16), 16000, 1, self.cancel)
        src_cues = transcribe_audio(wav16, cfg, rep, self.cancel, self.sp.sub(0.35, 0.65, "Nhận diện"))
        if not src_cues:
            raise RuntimeError("Whisper không nhận ra lời thoại nào. Thử đổi ngôn ngữ gốc hoặc model lớn hơn.")
        src_cues = normalize_cues(src_cues, cfg["info"]["duration"])
        rep.log(f"✓ Nhận diện được {len(src_cues)} câu thoại.")
        save_json(work / "source_cues.json", src_cues)

        if not cfg.get("api_key"):
            rep.log("⚠ Chưa có DeepSeek API Key nên CHƯA dịch - đã nạp bản gốc vào ô phụ đề.")
            return src_cues, None, []
        tr = Translator(cfg, rep, self.cancel, self.sink)
        rep.status("⏳ Đang dịch bằng DeepSeek (streaming, chia nhóm, có ngữ cảnh)...", "#00ff88")
        if self.sink:
            self.sink.begin(src_cues)
        try:
            out, failed = tr.translate(src_cues, cfg["src_name"], self.sp.sub(0.65, 1.0, "Dịch"))
        finally:
            if self.sink:
                self.sink.end()
        if failed:
            rep.log(f"⚠ {len(failed)} dòng chưa dịch được (giữ nguyên bản gốc): " + ", ".join(f"#{i}" for i in failed[:20]))
        errs, warns = validate_cues(out, cfg["target"], cfg["info"]["duration"], cfg["max_speed"])
        for w in warns[:15]:
            rep.log("⚠ " + w)
        if len(warns) > 15:
            rep.log(f"⚠ ... và {len(warns) - 15} cảnh báo khác (bấm 'Kiểm tra SRT' để xem đủ).")
        return src_cues, out, failed

    def translate_only(self, cues):
        if not self.cfg.get("api_key"):
            raise RuntimeError("Cần nhập DeepSeek API Key để dịch.")
        tr = Translator(self.cfg, self.rep, self.cancel, self.sink)
        self.rep.status("⏳ Đang dịch bằng DeepSeek (streaming, chia nhóm, có ngữ cảnh)...", "#00ff88")
        if self.sink:
            self.sink.begin(cues)
        try:
            return tr.translate(cues, self.cfg["src_name"], self.sp.sub(0.0, 1.0, "Dịch"))
        finally:
            if self.sink:
                self.sink.end()

    def sync_check(self, cues, progress=None):
        """Chỉ tạo giọng (dùng cache) và phân tích đồng bộ - không render."""
        return run_sync_analysis(self.cfg, self.rep, self.cancel, cues, progress or self.sp.sub(0.0, 1.0, "Phân tích giọng"))

    def dub_and_render(self, cues):
        cfg, rep = self.cfg, self.rep
        work, info = cfg["work"], cfg["info"]
        cues = normalize_cues(cues, info["duration"])
        errs, warns = validate_cues(cues, cfg["target"], info["duration"], cfg["max_speed"])
        if errs:
            raise ValueError("Phụ đề có lỗi cần sửa trước khi render:\n- " + "\n- ".join(errs[:12]))
        save_json(work / "last_cues.json", cues)

        mode = cfg["audio_mode"]
        if not info["has_audio"] and mode != MODE_MUTE:
            mode = MODE_MUTE
        bgm_src = None
        if mode == MODE_DEMUCS:
            _v, b = self._separate(0.0, 0.2)
            if b is None:
                mode = MODE_MUTE
            else:
                bgm_src = b
        elif mode == MODE_KEEP:
            bgm_src = cfg["video"]

        translator = None
        if cfg.get("ai_shorten") and cfg.get("api_key"):
            translator = Translator(cfg, rep, self.cancel)
        tts = TTSBuilder(cfg, rep, self.cancel, translator)
        master, report, cues2 = tts.build(cues, info["duration"], self.sp.sub(0.2, 0.55, "Giọng đọc"))
        check_cancel(self.cancel)

        # ---- Bước 3-5 của Smart Sync: kiểm tra timeline, đề xuất sửa, người dùng xác nhận
        ana = build_sync_analysis(tts.last_items, info["duration"], float(cfg["max_speed"]),
                                  bool(cfg["auto_sync"]), bool(cfg.get("api_key")))
        sm = ana["summary"]
        if sm["need_fix"]:
            rep.log(f"🎯 Smart Sync: {sm['errors']} lỗi, {sm['warns']} cảnh báo đồng bộ.")
        if self.review_cb and cfg.get("sync_review") and sm["need_fix"]:
            ana["cues"] = cues2
            rep.status(f"⏸ Smart Sync: {sm['need_fix']} câu cần xem lại - đang chờ bạn xác nhận...", "#ffcc00")
            new_cues = self.review_cb(ana)
            check_cancel(self.cancel)
            old_sig = [(round(c["start"], 3), round(c["end"], 3), c["text"]) for c in cues2]
            new_sig = [(round(c["start"], 3), round(c["end"], 3), c["text"]) for c in (new_cues or [])]
            if new_cues and new_sig != old_sig:
                rep.status("⏳ Đang tạo lại giọng đọc theo phần bạn đã chỉnh...", "#00d2ff")
                cues = normalize_cues(new_cues, info["duration"])
                save_json(work / "last_cues.json", cues)
                master, report, cues2 = tts.build(cues, info["duration"], self.sp.sub(0.2, 0.55, "Giọng đọc"))
                check_cancel(self.cancel)

        out_path = resolve_output_path(cfg["video"], cfg.get("out_dir"), cfg.get("out_name"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path = unique_path(out_path)
        render_video(cfg, cues2, report, master, bgm_src, mode, out_path, rep, self.cancel,
                     self.sp.sub(0.55, 0.97, "Render"))
        rep.progress(0.98, "Đang kiểm tra chất lượng...")
        qa = build_qa_report(cfg, cues2, report, out_path, mode, self.notes)
        if cfg.get("cleanup"):
            for n in ("tts_master.wav", "sub.ass", "ffmpeg_render.log"):
                try:
                    (work / n).unlink()
                except OSError:
                    swallow("L2358")
        rep.progress(1.0, "Hoàn tất 100%")
        return out_path, qa, cues2


class ScaledReporter(Reporter):
    def __init__(self, base, lo, hi, prefix=""):
        self.base, self.lo, self.hi, self.prefix = base, lo, hi, prefix
    def log(self, msg):
        self.base.log(self.prefix + msg)
    def status(self, msg, color="#00ff88"):
        self.base.status(self.prefix + msg, color)
    def progress(self, frac, label=""):
        self.base.progress(self.lo + (self.hi - self.lo) * frac, f"{self.prefix}{label}")


# ============================================================ DỌN CACHE CŨ
HEAVY_DIRS = ("tts_cache", "demucs")           # thư mục lớn, tạo lại được. KHÔNG bao giờ đụng vào editor/ (chỉnh sửa tay)
HEAVY_FILES = ("source_44k.wav", "tts_master.wav")


def cleanup_old_cache(max_age_days=60, now=None, dry_run=False):
    """Xóa phần nặng, tạo lại được (giọng cache, Demucs, wav tạm) của các video không đụng tới > max_age_days.
    Giữ nguyên dự án Editor, project.json, báo cáo. Trả về (số thư mục đã dọn, số byte giải phóng)."""
    if not max_age_days or not WORK_ROOT.exists():
        return 0, 0
    now = now or time.time()
    cut = now - max_age_days * 86400
    n_dirs, freed = 0, 0
    for d in WORK_ROOT.iterdir():
        if not d.is_dir():
            continue
        try:
            newest = max((f.stat().st_mtime for f in d.rglob("*") if f.is_file()), default=d.stat().st_mtime)
        except OSError:
            swallow("cleanup.scan")
            continue
        if newest > cut:
            continue
        hit = False
        for name in HEAVY_DIRS:
            t = d / name
            if t.is_dir():
                sz = sum(f.stat().st_size for f in t.rglob("*") if f.is_file())
                freed += sz
                hit = True
                if not dry_run:
                    shutil.rmtree(t, ignore_errors=True)
        for name in HEAVY_FILES:
            t = d / name
            if t.is_file():
                freed += t.stat().st_size
                hit = True
                if not dry_run:
                    t.unlink()
        n_dirs += 1 if hit else 0
    if n_dirs and not dry_run:
        log.info("dọn cache cũ: %d thư mục, giải phóng %.1f MB", n_dirs, freed / 1048576)
    return n_dirs, freed


if __name__ == "__main__":
    import getpass
    a = sys.argv[1:]
    if a[:1] == ["azure-set"] and len(a) == 2:
        st = load_json(SETTINGS_FILE)
        st["azure_tts_region"] = a[1]
        save_json(SETTINGS_FILE, st)
        print("Đã lưu vùng:", a[1], "| nơi lưu khóa:", secret_set("azure_tts", getpass.getpass("Dán khóa Azure Speech (ẩn khi gõ): ").strip()))
    elif a[:1] == ["cleanup"]:
        days = int(a[1]) if len(a) > 1 else 60
        n, fr = cleanup_old_cache(days, dry_run="--dry" in a)
        print(f"{n} thư mục, {fr / 1048576:.1f} MB", "(chạy thử, chưa xóa)" if "--dry" in a else "đã giải phóng")
    elif a[:1] == ["logs"]:
        print(LOG_FILE)
    else:
        print("Dùng:  python engine.py azure-set <vùng, vd southeastasia> | cleanup [số ngày] [--dry] | logs")

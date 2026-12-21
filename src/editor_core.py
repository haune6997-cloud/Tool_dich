# -*- coding: utf-8 -*-
"""
editor_core.py - Project & Timeline Engine cho Audio Editor (Video Tool Pro).

Không phụ thuộc giao diện. Dùng lại engine.py (TTSBuilder, render_video, Demucs...).
Mô hình mới: mỗi câu thoại là một VClip độc lập (file giọng gốc không bị ghi đè, có start/trim/speed/volume
riêng), phụ đề là track SClip độc lập, mọi thao tác đi qua History (undo/redo nhiều bước), Project lưu/mở được.
"""
import os
import re
import sys
import copy
import json
import time
import uuid
import zlib
import difflib
import subprocess
from dataclasses import dataclass, asdict, fields
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
E = __import__(os.environ.get("VTP_ENGINE", "engine"))  # engine.py (lõi xử lý, không kéo theo GUI cũ)

SR = E.TTS_SR
MIN_SRC = 0.05          # độ dài nguồn tối thiểu của 1 clip (giây)
BIN = 0.005             # độ phân giải waveform của giọng (giây / cột)
ORIG_PPS = 100          # số cột waveform / giây của âm thanh gốc
LANES = 2               # số làn giọng đọc (câu chồng nhau có thể đặt sang làn 2)
FAST_LIMIT = 1.25       # tốc độ clip vượt mức này bị coi là 'đọc quá nhanh'
SUB_MAX_CPS = 22.0      # số ký tự/giây tối đa để kịp đọc phụ đề
GAP = 0.05              # khoảng hở tối thiểu khi dàn lại các câu
RENDER_KEYS = ("zones", "blur_power", "flip", "zoom", "speed", "encoder", "quality", "strip_meta", "cleanup",
               "sub_burn", "sub_font", "sub_size", "sub_color", "sub_outline", "sub_box", "sub_pos",
               "out_dir", "out_name", "bgm_vol", "tts_vol", "duck", "audio_mode", "demucs_model", "max_speed")


def new_id():
    return uuid.uuid4().hex[:8]


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ============================================================ MÔ HÌNH DỮ LIỆU
@dataclass
class VClip:
    """Một câu thoại = một clip giọng độc lập."""
    id: str
    text: str                    # nội dung đọc (có thể bắt đầu bằng [nam]/[nữ])
    voice: str = ""              # "" = theo thẻ/mặc định
    src: str = ""                # file giọng gốc (cache TTS hoặc file đã ghép) - KHÔNG bao giờ ghi đè
    src_dur: float = 0.0         # độ dài file gốc
    src_in: float = 0.0          # vị trí cắt đầu trong file gốc
    src_out: float = 0.0         # vị trí cắt cuối trong file gốc
    start: float = 0.0           # vị trí đầu clip trên timeline (đã gồm pad_before)
    speed: float = 1.0
    volume: float = 1.0
    fade_in: float = 0.01
    fade_out: float = 0.03
    pad_before: float = 0.0      # khoảng lặng trước câu
    pad_after: float = 0.0       # khoảng lặng sau câu
    muted: bool = False
    track: int = 0               # làn giọng (0 = làn 1)
    dirty: bool = False          # đã sửa chữ/giọng -> cần tạo lại
    gen_text: str = ""
    sub_id: str = ""

    @property
    def dur(self):
        return self.pad_before + max(0.0, self.src_out - self.src_in) / max(0.05, self.speed) + self.pad_after

    @property
    def end(self):
        return self.start + self.dur

    @property
    def a_start(self):
        return self.start + self.pad_before

    @property
    def a_end(self):
        return self.end - self.pad_after


@dataclass
class SClip:
    """Một đoạn phụ đề (track phụ đề độc lập với giọng)."""
    id: str
    text: str
    start: float
    end: float
    vid: str = ""                # clip giọng liên kết ("" = đứng riêng)


def _from(cls, d):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


def tag_prefix(text):
    m = re.match(r"^\s*[\[\(]\s*([A-Za-zÀ-ỹ]+)\s*[\]\)]\s*", text or "")
    if m and m.group(1).lower() in E.VOICE_TAGS:
        return m.group(0)
    return ""


def split_text(text, ratio):
    """Chia chữ theo tỉ lệ thời gian (theo từ; không có khoảng trắng thì theo ký tự)."""
    pre = tag_prefix(text)
    plain = text[len(pre):].strip()
    words = plain.split()
    if len(words) >= 2:
        k = int(clamp(round(len(words) * ratio), 1, len(words) - 1))
        return pre + " ".join(words[:k]), pre + " ".join(words[k:])
    if len(plain) >= 2 and " " not in plain:
        k = int(clamp(round(len(plain) * ratio), 1, len(plain) - 1))
        return pre + plain[:k], pre + plain[k:]
    return text, text


def default_cfg(video):
    info = E.probe_video(video)
    return dict(
        video=str(video), info=info, work=E.work_dir_for(video), api_key="", model="deepseek-flash",
        target="Tiếng Việt", voice=E.TARGETS["Tiếng Việt"]["voices"][0], rate=10, pitch=0, auto_sync=True,
        max_speed=1.20, ai_shorten=False, duck=True, tts_batch=True, tts_proxy="", bgm_vol=65.0, tts_vol=100.0,
        audio_mode=E.MODE_DEMUCS, demucs_model="htdemucs", whisper_model="small",
        zones=[dict(enabled=True, x=0.07, y=0.82, w=0.86, h=0.12), dict(enabled=False, x=0.02, y=0.02, w=0.30, h=0.10)],
        blur_power=20.0, flip=False, zoom=1.05, speed=1.05, encoder="Tự động", quality="Chuẩn", strip_meta=True,
        cleanup=False, sub_burn=True, sub_font="Arial", sub_size=4.5, sub_color="#FFE600", sub_outline=2.0,
        sub_box=False, sub_pos="Theo vùng che 1", out_dir="", out_name="")


def ser_cfg(cfg):
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.items() if k != "api_key"}


def de_cfg(d):
    cfg = dict(d)
    cfg["work"] = Path(cfg["work"])
    cfg.setdefault("api_key", "")
    return cfg


# ============================================================ LỊCH SỬ UNDO / REDO
class History:
    LIMIT = 300

    def __init__(self, snap):
        self.items = [("Khởi tạo", snap, None, time.time())]
        self.pos = 0

    def push(self, label, snap, key=None):
        now = time.time()
        # gộp các thay đổi liên tiếp cùng một ô (vd. bấm mũi tên spinbox) thành 1 bước
        if key and self.pos == len(self.items) - 1 and self.items[-1][2] == key and now - self.items[-1][3] < 1.5:
            self.items[-1] = (label, snap, key, now)
            return
        del self.items[self.pos + 1:]
        self.items.append((label, snap, key, now))
        if len(self.items) > self.LIMIT:
            self.items.pop(0)
        self.pos = len(self.items) - 1


# ============================================================ PROJECT
class Project:
    VERSION = 1

    def __init__(self, cfg, clips=None, subs=None):
        self.cfg = cfg
        self.duration = float(cfg["info"]["duration"])
        self.clips = clips if clips is not None else []
        self.subs = subs if subs is not None else []
        self.history = History(self._snap())
        self.dirty = False
        self.rev = 0
        self.glossary = []           # [[từ cũ, từ mới], ...] thuật ngữ cố định, lưu trong dự án
        self.listeners = []
        self._raw, self._proc, self._peaks = {}, {}, {}
        self.orig_peaks = None

    # ---------------------------------------------------------- tiện ích
    def work_dir(self):
        d = Path(self.cfg["work"]) / "editor"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def project_path(self):
        return self.work_dir() / "project.vtedit.json"

    def autosave_path(self):
        return self.work_dir() / "autosave.vtedit.json"

    def export_path(self):
        return self.work_dir() / "editor_export.json"

    def clip(self, cid):
        return next((c for c in self.clips if c.id == cid), None)

    def sub(self, sid):
        return next((s for s in self.subs if s.id == sid), None)

    def clips_sorted(self):
        return sorted(self.clips, key=lambda c: (c.start, c.id))

    def subs_sorted(self):
        return sorted(self.subs, key=lambda s: (s.start, s.id))

    def number_map(self):
        return {c.id: i + 1 for i, c in enumerate(self.clips_sorted())}

    def _emit(self, kind):
        for fn in list(self.listeners):
            fn(kind)

    # ---------------------------------------------------------- history
    def _snap(self):
        data = {"clips": [asdict(c) for c in self.clips], "subs": [asdict(s) for s in self.subs]}
        return zlib.compress(json.dumps(data, ensure_ascii=False).encode("utf-8"), 1)

    def _restore(self, snap):
        d = json.loads(zlib.decompress(snap).decode("utf-8"))
        self.clips = [_from(VClip, x) for x in d["clips"]]
        self.subs = [_from(SClip, x) for x in d["subs"]]

    def commit(self, label, key=None):
        snap = self._snap()
        if snap == self.history.items[self.history.pos][1]:
            return False
        self.history.push(label, snap, key)
        self.dirty = True
        self.rev += 1
        self._emit("commit")
        return True

    def can_undo(self):
        return self.history.pos > 0

    def can_redo(self):
        return self.history.pos < len(self.history.items) - 1

    def goto(self, i):
        if 0 <= i < len(self.history.items) and i != self.history.pos:
            self.history.pos = i
            self._restore(self.history.items[i][1])
            self.dirty = True
            self.rev += 1
            self._emit("restore")

    def undo(self):
        if self.can_undo():
            self.goto(self.history.pos - 1)

    def redo(self):
        if self.can_redo():
            self.goto(self.history.pos + 1)

    # ---------------------------------------------------------- tạo từ phụ đề / hợp nhất
    @classmethod
    def create(cls, cfg, cues, rep, cancel, progress=None):
        """Chạy ở luồng nền: tạo giọng (dùng cache), đo thời lượng, xếp clip theo kế hoạch của engine cũ."""
        dur = float(cfg["info"]["duration"])
        cues = E.prepare_cues_for_sync(cues, dur)
        clips, subs = cls._build_from_cues(cfg, cues, rep, cancel, progress)
        return cls(cfg, clips, subs)

    @staticmethod
    def _build_from_cues(cfg, cues, rep, cancel, progress=None):
        dur = float(cfg["info"]["duration"])
        tb = E.TTSBuilder(cfg, rep, cancel)
        items = tb.prepare(cues, dur, progress or (lambda f: None))
        clips, subs = [], []
        for it in items:
            c = it["cue"]
            sid, vid = new_id(), new_id()
            has = it.get("audio") is not None
            subs.append(SClip(sid, it["plain"], float(c["start"]), float(c["end"]), vid if has else ""))
            if not has:
                continue
            p = tb._cached(it["voice"], it["speak"])
            raw_dur = float(it["raw_dur"])
            s_in = max(0.0, float(it["lead"]) - 0.03)
            s_out = min(raw_dur, raw_dur - float(it["tail"]) + 0.03)
            if s_out - s_in < MIN_SRC:
                s_in, s_out = 0.0, min(raw_dur, 0.1)
            clips.append(VClip(id=vid, text=c["text"], src=str(p), src_dur=raw_dur, src_in=s_in, src_out=s_out,
                               start=float(it["real_start"]), speed=float(it["speed"]), sub_id=sid,
                               gen_text=c["text"]))
        return clips, subs

    def merge_from_cues(self, cues, rep, cancel, progress=None):
        """Luồng nền. Nhập lại SRT nhưng GIỮ chỉnh sửa tay của các câu không đổi; chỉ tạo giọng cho câu mới/đổi.
        Trả về Project mới (không sửa project hiện tại)."""
        dur = self.duration
        cues = E.prepare_cues_for_sync(cues, dur)
        old = self.subs_sorted()

        def old_full(s):
            c = self.clip(s.vid) if s.vid else None
            return (tag_prefix(c.text) if c else "") + s.text.strip()

        old_t = [old_full(s) for s in old]
        new_t = [c["text"].strip() for c in cues]
        sm = difflib.SequenceMatcher(None, old_t, new_t, autojunk=False)
        keep_c, keep_s, fresh = [], [], []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for s in old[i1:i2]:
                    s2 = copy.deepcopy(s)
                    keep_s.append(s2)
                    c = self.clip(s.vid) if s.vid else None
                    if c:
                        keep_c.append(copy.deepcopy(c))
                # clip giọng không có phụ đề (sau khi tách) trong khoảng này được giữ nguyên ở dưới
            elif tag in ("replace", "insert"):
                fresh.extend(cues[j1:j2])
        have = {c.id for c in keep_c}
        # giữ các đoạn giọng mồ côi (sinh ra khi tách câu) nằm trong vùng của phụ đề được giữ
        for c in self.clips:
            if c.id not in have and not any(x.vid == c.id for x in self.subs) and \
                    any(s.start - 0.05 <= c.a_start <= s.end + 0.05 for s in keep_s):
                keep_c.append(copy.deepcopy(c))
        new_c, new_s = [], []
        if fresh:
            for i, f in enumerate(fresh, 1):
                f["id"] = i
            new_c, new_s = self._build_from_cues(self.cfg, fresh, rep, cancel, progress)
        p = Project(self.cfg, sorted(keep_c + new_c, key=lambda c: c.start),
                    sorted(keep_s + new_s, key=lambda s: s.start))
        return p

    # ---------------------------------------------------------- giọng / nguồn
    def voice_spec(self, c):
        cfg = self.cfg
        tag, plain = E.strip_voice_tag(c.text)
        voices = [v.split(" ")[0] for v in E.TARGETS[cfg["target"]]["voices"]]
        default = cfg["voice"].split(" ")[0]
        voice = c.voice.split(" ")[0] if c.voice else (voices[tag] if tag is not None and tag < len(voices) else default)
        speak = E.tts_sanitize(plain)
        if cfg["target"] == "Tiếng Việt":
            speak = E.normalize_numbers_vietnamese(speak)
        return voice, speak

    def regen_specs(self, ids=None, force=False):
        out = []
        for c in self.clips:
            if ids is not None and c.id not in ids:
                continue
            if not (force or c.dirty or not c.src or not os.path.exists(c.src)):
                continue
            voice, speak = self.voice_spec(c)
            out.append(dict(id=c.id, voice=voice, speak=speak))
        return out

    def regen_run(self, specs, rep, cancel, progress=None):
        """Luồng nền, KHÔNG sửa model. Chỉ gọi Edge-TTS cho các câu chưa có trong cache."""
        tb = E.TTSBuilder(self.cfg, rep, cancel)
        items = [{"cue": {"id": i + 1}, "voice": s["voice"], "speak": s["speak"]} for i, s in enumerate(specs) if s["speak"]]
        if items:
            tb._synth_all(items, progress or (lambda f: None))
        res = {}
        for s in specs:
            if not s["speak"]:
                res[s["id"]] = None
                continue
            p = tb._cached(s["voice"], s["speak"])
            raw = E.decode_segment(p)
            lead, tail, _v = E.silence_info(raw)
            res[s["id"]] = dict(src=str(p), src_dur=raw.size / SR, lead=lead, tail=tail)
        return res

    def regen_apply(self, res, label="Tạo lại giọng"):
        for cid, r in res.items():
            c = self.clip(cid)
            if c is None or r is None:
                continue
            c.src, c.src_dur = r["src"], r["src_dur"]
            c.src_in = max(0.0, r["lead"] - 0.03)
            c.src_out = min(c.src_dur, c.src_dur - r["tail"] + 0.03)
            if c.src_out - c.src_in < MIN_SRC:
                c.src_in, c.src_out = 0.0, min(c.src_dur, 0.1)
            c.dirty, c.gen_text = False, c.text
        self.commit(label)

    # ---------------------------------------------------------- dữ liệu âm thanh
    def raw(self, path):
        a = self._raw.get(path)
        if a is None:
            if len(self._raw) > 700:
                self._raw.pop(next(iter(self._raw)))
            a = E.decode_segment(path)
            self._raw[path] = a
        return a

    @staticmethod
    def _atempo(tempo):
        parts, t = [], float(tempo)
        while t > 2.0:
            parts.append(2.0)
            t /= 2.0
        while t < 0.5:
            parts.append(0.5)
            t /= 0.5
        parts.append(t)
        return ",".join(f"atempo={p:.5f}" for p in parts)

    def stretch(self, arr, tempo):
        if abs(tempo - 1.0) < 0.005 or arr.size == 0:
            return arr
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "f32le", "-ar", str(SR), "-ac", "1",
               "-i", "pipe:0", "-filter:a", self._atempo(tempo), "-f", "f32le", "-ar", str(SR), "-ac", "1", "pipe:1"]
        try:
            r = subprocess.run(cmd, input=arr.astype(np.float32).tobytes(), capture_output=True, **E.hide_kw())
            if r.returncode == 0 and r.stdout:
                return np.frombuffer(r.stdout, dtype=np.float32).copy()
        except Exception:
            E.swallow("L417")
        n = max(1, int(arr.size / tempo))     # dự phòng: đổi tốc độ kiểu lấy mẫu lại (đổi cả cao độ)
        return np.interp(np.linspace(0, arr.size - 1, n), np.arange(arr.size), arr).astype(np.float32)

    def processed(self, c):
        """Đoạn đã cắt + đổi tốc độ + chuẩn hoá âm lượng như engine cũ. Có cache theo tham số."""
        key = (c.src, round(c.src_in, 4), round(c.src_out, 4), round(c.speed, 4))
        a = self._proc.get(key)
        if a is None:
            raw = self.raw(c.src)
            seg = raw[int(c.src_in * SR): int(c.src_out * SR)]
            seg = self.stretch(seg, c.speed)
            rms = float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0
            if rms > 1e-5:
                seg = seg * float(np.clip(0.12 / rms, 0.5, 3.0))
            peak = float(np.max(np.abs(seg))) if seg.size else 0.0
            if peak > 0.95:
                seg = seg * (0.95 / peak)
            a = seg.astype(np.float32)
            if len(self._proc) > 600:
                self._proc.pop(next(iter(self._proc)))
            self._proc[key] = a
        return a

    def render_clip(self, c):
        n_b, n_a = int(round(c.pad_before * SR)), int(round(c.pad_after * SR))
        if c.muted or not c.src:
            return np.zeros(max(1, int(round(c.dur * SR))), dtype=np.float32)
        a = self.processed(c).copy() * float(c.volume)
        for flen, head in ((c.fade_in, True), (c.fade_out, False), (0.008, True), (0.008, False)):
            n = min(int(flen * SR), a.size // 2)
            if n > 1:
                ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
                if head:
                    a[:n] *= ramp
                else:
                    a[-n:] *= ramp[::-1]
        return np.concatenate([np.zeros(n_b, np.float32), a, np.zeros(n_a, np.float32)])

    @staticmethod
    def clip_index(clips):
        """Chỉ mục (clip, đầu, cuối) dạng numpy để tìm clip giao với một khoảng thời gian trong O(log n)-ish."""
        cs = [c for c in clips if c.src and not c.muted]
        return cs, np.array([c.start for c in cs], dtype=float), np.array([c.end for c in cs], dtype=float)

    def mix_voice(self, t0=0.0, t1=None, clips=None, index=None):
        t1 = self.duration + 2.0 if t1 is None else t1
        n = max(1, int(round((t1 - t0) * SR)))
        master = np.zeros(n, dtype=np.float32)
        cs, st, en = index if index is not None else self.clip_index(clips if clips is not None else self.clips)
        for i in np.nonzero((en > t0) & (st < t1))[0]:
            c = cs[i]
            a = self.render_clip(c)
            s = int(round((c.start - t0) * SR))
            a0, s0 = max(0, -s), max(0, s)
            e0 = min(n, s + a.size)
            if e0 > s0:
                master[s0:e0] += a[a0:a0 + (e0 - s0)]
        return np.clip(master, -1.0, 1.0)

    def peaks(self, src, block=True):
        """Dạng sóng của file giọng. block=False: chỉ trả về nếu đã có (dùng cho vẽ UI, không bao giờ chặn)."""
        p = self._peaks.get(src)
        if p is None and block:
            raw = self._raw.get(src)
            if raw is None:
                raw = E.decode_segment(src)           # chỉ để tính peaks, KHÔNG giữ lại trong RAM
            b = int(BIN * SR)
            n = raw.size // b
            p = np.abs(raw[:n * b]).reshape(n, b).max(axis=1).astype(np.float32) if n > 0 else np.zeros(1, np.float32)
            self._peaks[src] = p
        return p

    def load_orig_peaks(self):
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(self.cfg["video"]), "-vn", "-ac", "1", "-ar", "8000",
               "-f", "s16le", "pipe:1"]
        r = subprocess.run(cmd, capture_output=True, **E.hide_kw())
        a = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        b = 8000 // ORIG_PPS
        n = a.size // b
        self.orig_peaks = np.abs(a[:n * b]).reshape(n, b).max(axis=1) if n > 0 else np.zeros(1, np.float32)
        return self.orig_peaks

    # ---------------------------------------------------------- nhạc nền / bản nghe thử
    def bgm_source(self):
        cfg = self.cfg
        mode = cfg["audio_mode"]
        if mode == E.MODE_MUTE or not cfg["info"].get("has_audio"):
            return None, E.MODE_MUTE
        if mode == E.MODE_KEEP:
            return cfg["video"], mode
        p = Path(cfg["work"]) / "demucs" / cfg["demucs_model"] / "source_44k" / "no_vocals.wav"
        return (p if p.exists() and p.stat().st_size > 4096 else None), mode

    def ensure_bgm(self, rep, cancel, progress=None):
        """Trả về (đường dẫn nhạc nền hoặc None, mode thực tế). Tự chạy Demucs nếu cần và chưa có."""
        p, mode = self.bgm_source()
        if mode == E.MODE_DEMUCS and p is None:
            try:
                _v, b = E.run_demucs(self.cfg["video"], Path(self.cfg["work"]), self.cfg["demucs_model"], rep, cancel, progress)
                return b, mode
            except E.Cancelled:
                raise
            except Exception as e:
                rep.log(f"⚠ Demucs lỗi: {e} -> tắt hẳn âm thanh gốc.")
                return None, E.MODE_MUTE
        return p, mode

    def _bgm24(self, cancel=None):
        p, mode = self.bgm_source()
        if p is None:
            return None, mode
        dst = self.work_dir() / f"bgm24_{'keep' if mode == E.MODE_KEEP else 'demucs'}.wav"
        if not dst.exists() or dst.stat().st_size < 4096:
            E.ffmpeg_to_wav(str(p), str(dst), SR, 1, cancel)
        return E.read_wav_mono_float(dst), mode

    def load_bgm_array(self, n, cancel=None):
        """Nhạc nền 24kHz mono dạng float16, cắt/đệm về n mẫu. None nếu không có."""
        try:
            a, mode = self._bgm24(cancel)
        except E.Cancelled:
            raise
        except Exception:
            return None
        if a is None:
            return None
        out = np.zeros(n, dtype=np.float16)
        m = min(n, a.size)
        out[:m] = a[:m]
        return out

    # ---------------------------------------------------------- thao tác: giọng
    def move_to(self, mapping, label="Di chuyển giọng", tracks=None):
        for cid, st in mapping.items():
            c = self.clip(cid)
            if c:
                c.start = max(0.0, st)
                if tracks and cid in tracks:
                    c.track = int(clamp(tracks[cid], 0, LANES - 1))
        self.commit(label)

    def shift(self, ids, delta, label="Dịch giọng", key=None):
        for cid in ids:
            c = self.clip(cid)
            if c:
                c.start = max(0.0, c.start + delta)
        self.commit(label, key)

    @staticmethod
    def trim_left_(c, t):
        d, sp = t - c.start, max(0.05, c.speed)
        if d >= 0:
            use = min(d, c.pad_before)
            c.pad_before -= use
            d -= use
            cut = min(d * sp, max(0.0, (c.src_out - c.src_in) - MIN_SRC))
            c.src_in += cut
            c.start += use + cut / sp
        else:
            d = -d
            back = min(d * sp, c.src_in)
            c.src_in -= back
            c.pad_before += d - back / sp
            c.start -= d

    @staticmethod
    def trim_right_(c, t):
        d, sp = t - c.end, max(0.05, c.speed)
        if d >= 0:
            take = min(d * sp, max(0.0, c.src_dur - c.src_out))
            c.src_out += take
            c.pad_after += d - take / sp
        else:
            d = -d
            use = min(d, c.pad_after)
            c.pad_after -= use
            d -= use
            c.src_out -= min(d * sp, max(0.0, (c.src_out - c.src_in) - MIN_SRC))

    @staticmethod
    def stretch_(c, t0, t1):
        body = max(0.05, (t1 - t0) - c.pad_before - c.pad_after)
        c.speed = float(clamp((c.src_out - c.src_in) / body, 0.5, 2.0))
        c.start = t0

    def apply_edges(self, edits, label):
        """edits: {id: (mode, t0, t1)} với mode 'l' | 'r' | 'sl' | 'sr' (s = kéo giãn tốc độ)."""
        for cid, (mode, t0, t1) in edits.items():
            c = self.clip(cid)
            if not c:
                continue
            if mode == "l":
                self.trim_left_(c, t0)
            elif mode == "r":
                self.trim_right_(c, t1)
            else:
                self.stretch_(c, t0, t1)
        self.commit(label)

    def set_fields(self, ids, label, key=None, **kw):
        for cid in ids:
            c = self.clip(cid)
            if not c:
                continue
            for k, v in kw.items():
                setattr(c, k, v)
            if "speed" in kw:
                c.speed = float(clamp(c.speed, 0.5, 2.0))
            if "track" in kw:
                c.track = int(clamp(c.track, 0, LANES - 1))
        self.commit(label, key)

    def set_trim(self, cid, s_in=None, s_out=None, label="Cắt phần thừa", key=None):
        c = self.clip(cid)
        if not c:
            return
        a = c.src_in if s_in is None else s_in
        b = c.src_out if s_out is None else s_out
        a = clamp(a, 0.0, max(0.0, c.src_dur - MIN_SRC))
        b = clamp(b, a + MIN_SRC, max(a + MIN_SRC, c.src_dur))
        c.src_in, c.src_out = a, b
        self.commit(label, key)

    def set_clip_text(self, cid, text, link=True):
        c = self.clip(cid)
        if not c or c.text == text:
            return
        c.text, c.dirty = text, True
        if link and c.sub_id:
            s = self.sub(c.sub_id)
            if s:
                s.text = E.strip_voice_tag(text)[1]
        self.commit("Sửa chữ giọng đọc", f"txt:{cid}")

    def set_clip_voice(self, ids, voice):
        for cid in ids:
            c = self.clip(cid)
            if c:
                c.voice, c.dirty = voice, True
        self.commit("Đổi giọng đọc")

    def split_clip(self, cid, t):
        c = self.clip(cid)
        if not c or not c.src or not (c.a_start + 0.03 < t < c.a_end - 0.03):
            return None
        s_t = c.src_in + (t - c.a_start) * c.speed
        ratio = (t - c.a_start) / max(0.01, c.a_end - c.a_start)
        ta, tb = split_text(c.text, ratio)
        b = copy.deepcopy(c)
        b.id, b.sub_id = new_id(), ""
        b.src_in, b.start, b.pad_before = s_t, t, 0.0
        b.fade_in = min(b.fade_in, 0.005)
        b.text, b.dirty = tb, False
        c.src_out, c.pad_after = s_t, 0.0
        c.fade_out = min(c.fade_out, 0.005)
        c.text = ta
        self.clips.append(b)
        self.commit("Chia câu thành 2 đoạn")
        return b.id

    def can_merge(self, ids):
        cs = sorted([self.clip(i) for i in ids if self.clip(i)], key=lambda c: c.start)
        return len(cs) >= 2

    def merge_clips(self, ids):
        cs = sorted([self.clip(i) for i in ids if self.clip(i)], key=lambda c: c.start)
        if len(cs) < 2:
            return None
        same = all(c.src == cs[0].src and c.src for c in cs) and all(
            abs(cs[i + 1].src_in - cs[i].src_out) < 0.01 and abs(cs[i].speed - cs[i + 1].speed) < 1e-3 and
            abs(cs[i].volume - cs[i + 1].volume) < 1e-3 for i in range(len(cs) - 1))
        first, last = cs[0], cs[-1]
        text = " ".join([first.text] + [c.text[len(tag_prefix(c.text)):].strip() for c in cs[1:]])
        if same:                                   # ghép lại phần đã tách: không mất chất lượng
            first.src_out, first.pad_after, first.fade_out = last.src_out, last.pad_after, last.fade_out
            first.text, first.dirty = text, any(c.dirty for c in cs)
            keep = first
        else:                                      # ghép các câu khác nhau: nướng thành 1 file giọng mới
            end = max(c.end for c in cs)
            buf = np.zeros(int(round((end - first.start) * SR)), dtype=np.float32)
            for c in cs:
                a = self.render_clip(c)
                s = int(round((c.start - first.start) * SR))
                e = min(buf.size, s + a.size)
                if e > s:
                    buf[s:e] += a[:e - s]
            path = self.work_dir() / "baked" / f"{new_id()}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            E.write_wav_mono(path, np.clip(buf, -1, 1), SR)
            keep = copy.deepcopy(first)
            keep.id = new_id()
            keep.src, keep.src_dur, keep.src_in, keep.src_out = str(path), buf.size / SR, 0.0, buf.size / SR
            keep.speed, keep.volume, keep.pad_before, keep.pad_after = 1.0, 1.0, 0.0, 0.0
            keep.fade_in, keep.fade_out, keep.text = first.fade_in, last.fade_out, text
            keep.dirty, keep.gen_text = False, text
            self.clips = [c for c in self.clips if c.id not in {x.id for x in cs}] + [keep]
        # gộp phụ đề liên kết
        subs = [self.sub(c.sub_id) for c in cs if c.sub_id and self.sub(c.sub_id)]
        if subs:
            s0 = subs[0]
            s0.text = " ".join(s.text for s in subs)
            s0.start, s0.end = min(s.start for s in subs), max(s.end for s in subs)
            s0.vid = keep.id
            keep.sub_id = s0.id
            gone = {s.id for s in subs[1:]}
            self.subs = [s for s in self.subs if s.id not in gone]
        if same:
            gone = {c.id for c in cs[1:]}
            self.clips = [c for c in self.clips if c.id not in gone]
        self.commit("Ghép các đoạn giọng")
        return keep.id

    def delete_clips(self, ids, ripple=False):
        ids = set(ids)
        gone = sorted([c for c in self.clips if c.id in ids], key=lambda c: c.start)
        if not gone:
            return
        if ripple:
            for g in reversed(gone):
                for c in self.clips:
                    if c.id not in ids and c.start >= g.end - 1e-6:
                        c.start = max(0.0, c.start - g.dur)
        for s in self.subs:
            if s.vid in ids:
                s.vid = ""
        self.clips = [c for c in self.clips if c.id not in ids]
        self.commit("Xoá & kéo liền" if ripple else "Xoá giọng")

    def auto_trim(self, ids):
        n = 0
        for cid in ids:
            c = self.clip(cid)
            if not c or not c.src:
                continue
            raw = self.raw(c.src)
            lead, tail, _v = E.silence_info(raw)
            a_start = c.a_start
            c.src_in = max(0.0, lead - 0.02)
            c.src_out = min(c.src_dur, c.src_dur - tail + 0.02)
            if c.src_out - c.src_in < MIN_SRC:
                c.src_in, c.src_out = 0.0, min(c.src_dur, 0.1)
            c.pad_before = c.pad_after = 0.0
            c.start = a_start
            n += 1
        if n:
            self.commit("Cắt lặng đầu/cuối")
        return n

    def reset_params(self, ids):
        for cid in ids:
            c = self.clip(cid)
            if c:
                c.speed, c.volume, c.fade_in, c.fade_out, c.pad_before, c.pad_after, c.muted = 1.0, 1.0, 0.01, 0.03, 0.0, 0.0, False
        self.commit("Đặt lại thông số")

    # ---------------------------------------------------------- thao tác: phụ đề
    def set_sub_times(self, mapping, label="Chỉnh thời gian phụ đề", key=None):
        for sid, (a, b) in mapping.items():
            s = self.sub(sid)
            if s:
                s.start, s.end = max(0.0, a), max(max(0.0, a) + 0.1, b)
        self.commit(label, key)

    def set_sub_text(self, sid, text, link=True):
        s = self.sub(sid)
        if not s or s.text == text:
            return
        s.text = text
        if link and s.vid:
            c = self.clip(s.vid)
            if c:
                c.text, c.dirty = tag_prefix(c.text) + text, True
        self.commit("Sửa phụ đề", f"stxt:{sid}")

    def sync_sub(self, sid, offset=0.0, label="Đồng bộ phụ đề theo giọng"):
        s = self.sub(sid)
        c = self.clip(s.vid) if s and s.vid else None
        if not c:
            return False
        s.start = max(0.0, c.a_start + offset)
        s.end = max(s.start + 0.1, c.a_end + offset)
        return True

    def sync_subs(self, ids=None, offset=0.0):
        n = 0
        for s in self.subs:
            if ids is None or s.id in ids:
                n += 1 if self.sync_sub(s.id, offset) else 0
        if n:
            self.commit("Đồng bộ phụ đề theo giọng")
        return n

    def align_voice_to_sub(self, sid):
        s = self.sub(sid)
        c = self.clip(s.vid) if s and s.vid else None
        if not c:
            return False
        c.start = max(0.0, s.start - c.pad_before)
        self.commit("Đưa giọng về mốc phụ đề")
        return True

    def split_sub(self, sid, t):
        s = self.sub(sid)
        if not s or not (s.start + 0.05 < t < s.end - 0.05):
            return None
        ta, tb = split_text(s.text, (t - s.start) / (s.end - s.start))
        n = SClip(new_id(), tb, t, s.end, "")
        s.text, s.end = ta, t
        self.subs.append(n)
        self.commit("Chia phụ đề")
        return n.id

    def merge_subs(self, ids):
        ss = sorted([self.sub(i) for i in ids if self.sub(i)], key=lambda s: s.start)
        if len(ss) < 2:
            return None
        ss[0].text = " ".join(s.text for s in ss)
        ss[0].end = max(s.end for s in ss)
        gone = {s.id for s in ss[1:]}
        for c in self.clips:
            if c.sub_id in gone:
                c.sub_id = ""
        self.subs = [s for s in self.subs if s.id not in gone]
        self.commit("Ghép phụ đề")
        return ss[0].id

    def delete_subs(self, ids):
        ids = set(ids)
        for c in self.clips:
            if c.sub_id in ids:
                c.sub_id = ""
        self.subs = [s for s in self.subs if s.id not in ids]
        self.commit("Xoá phụ đề")

    # ---------------------------------------------------------- gợi ý sửa nhanh
    def analyze(self):
        """Danh sách vấn đề: dict(kind, id, sev(1=lưu ý,2=nên sửa), msg, fix(có tự sửa được không), t(thời điểm))."""
        out, nums = [], self.number_map()
        lanes = {}
        for c in self.clips_sorted():
            lanes.setdefault(c.track, []).append(c)
        for cs in lanes.values():
            for a, b in zip(cs, cs[1:]):
                ov = a.a_end - b.a_start
                if ov > 0.02:
                    out.append(dict(kind="overlap", id=b.id, sev=2, fix=True, t=b.start,
                                    msg=f"Câu {nums[b.id]} chồng lên câu {nums[a.id]} {ov:.2f}s"))
        for c in self.clips:
            if c.src and c.speed > FAST_LIMIT + 0.01:
                out.append(dict(kind="fast", id=c.id, sev=2, fix=True, t=c.start,
                                msg=f"Câu {nums[c.id]} đọc quá nhanh ({c.speed:.2f}x)"))
            if c.dirty:
                out.append(dict(kind="dirty", id=c.id, sev=2, fix=False, t=c.start,
                                msg=f"Câu {nums[c.id]} đã sửa chữ, cần tạo lại giọng"))
            if c.src and c.end > self.duration + 0.3:
                out.append(dict(kind="late", id=c.id, sev=1, fix=False, t=c.start,
                                msg=f"Câu {nums[c.id]} kéo dài quá hết video {c.end - self.duration:.1f}s"))
        subs = self.subs_sorted()
        for i, s in enumerate(subs):
            c = self.clip(s.vid) if s.vid else None
            if c and (abs(s.start - c.a_start) > 0.35 or abs(s.end - c.a_end) > 0.6):
                out.append(dict(kind="desync", id=s.id, sev=1, fix=True, t=s.start,
                                msg=f"Phụ đề \"{s.text[:28]}\" lệch giọng {s.start - c.a_start:+.2f}s"))
            dur = max(0.05, s.end - s.start)
            if len(s.text) / dur > SUB_MAX_CPS:
                nxt = subs[i + 1].start if i + 1 < len(subs) else self.duration
                out.append(dict(kind="subshort", id=s.id, sev=1, fix=nxt - s.start >= len(s.text) / 17.0 - 0.01, t=s.start,
                                msg=f"Phụ đề \"{s.text[:28]}\" hiện quá ngắn ({len(s.text) / dur:.0f} ký tự/giây)"))
        return sorted(out, key=lambda x: (x["t"], -x["sev"]))

    def _lane_free(self, lane, t0, t1, skip):
        return not any(o.id != skip and o.track == lane and o.a_start < t1 - 0.02 and o.a_end > t0 + 0.02
                       for o in self.clips)

    def _resolve_track(self, lane):
        """Dàn lại một làn theo thứ tự thời gian: mỗi câu không bắt đầu trước khi câu trước kết thúc (+GAP)."""
        shifted, prev_end = 0.0, None
        for c in sorted([c for c in self.clips if c.track == lane], key=lambda c: c.start):
            if prev_end is not None and c.a_start < prev_end + GAP:
                d = prev_end + GAP - c.a_start
                c.start += d
                shifted = max(shifted, d)
            prev_end = c.a_end
        return shifted

    def _apply_fix(self, it):
        kind, c = it["kind"], None
        if kind in ("overlap", "fast"):
            c = self.clip(it["id"])
            if c is None:
                return False
            if kind == "fast":
                c.speed = FAST_LIMIT                   # kéo dài clip về tốc độ chấp nhận được; chồng nếu có sẽ xử lý bên dưới
                return True
            for lane in range(LANES):                  # ưu tiên đưa sang làn còn trống: không làm trôi các câu sau
                if lane != c.track and self._lane_free(lane, c.a_start, c.a_end, c.id):
                    c.track = lane
                    return True
            self._resolve_track(c.track)               # không còn làn trống: đẩy các câu sau ra xa vừa đủ
            return True
        if kind == "desync":
            return self.sync_sub(it["id"])
        if kind == "subshort":
            s = self.sub(it["id"])
            if s is None:
                return False
            subs = self.subs_sorted()
            i = next((k for k, x in enumerate(subs) if x.id == s.id), 0)
            nxt = subs[i + 1].start if i + 1 < len(subs) else self.duration
            s.end = max(s.end, min(s.start + len(s.text) / 17.0, nxt - 0.02))
            return True
        return False

    def fix_issues(self, issues, label="Sửa nhanh"):
        """Áp dụng các sửa tự động cho danh sách vấn đề (một bước hoàn tác). Trả về số mục đã sửa."""
        n = sum(1 for it in issues if it.get("fix") and self._apply_fix(it))
        if n:
            for lane in range(LANES):                  # sau khi đổi tốc độ/làn có thể phát sinh chồng mới
                self._resolve_track(lane)
            self.commit(f"{label} ({n} mục)")
        return n

    # ---------------------------------------------------------- tìm & thay thế / thuật ngữ cố định
    @staticmethod
    def _rx(find, case, whole):
        pat = re.escape(find)
        if whole:
            pat = r"(?<!\w)" + pat + r"(?!\w)"
        return re.compile(pat, 0 if case else re.IGNORECASE)

    def count_matches(self, find, scope="both", case=False, whole=False):
        if not find:
            return 0
        rx, n = self._rx(find, case, whole), 0
        if scope in ("sub", "both"):
            n += sum(len(rx.findall(s.text)) for s in self.subs)
        if scope in ("voice", "both"):
            n += sum(len(rx.findall(c.text[len(tag_prefix(c.text)):])) for c in self.clips)
        return n

    def replace_text(self, rules, scope="both", case=False, whole=False, label=None):
        """rules: [(tìm, thay)]. scope: 'sub' | 'voice' | 'both'. Câu giọng đổi chữ được đánh dấu cần tạo lại.
        Một bước hoàn tác cho toàn bộ. Trả về {'sub': số lần thay, 'voice': số lần thay}."""
        cnt = {"sub": 0, "voice": 0}
        for find, repl in rules:
            if not find:
                continue
            rx = self._rx(find, case, whole)
            fn = lambda m, r=repl: r
            if scope in ("sub", "both"):
                for s in self.subs:
                    new, k = rx.subn(fn, s.text)
                    if k:
                        s.text, cnt["sub"] = new, cnt["sub"] + k
            if scope in ("voice", "both"):
                for c in self.clips:
                    pre = tag_prefix(c.text)
                    new, k = rx.subn(fn, c.text[len(pre):])
                    if k:
                        c.text, c.dirty, cnt["voice"] = pre + new, True, cnt["voice"] + k
        if cnt["sub"] or cnt["voice"]:
            what = label or (f"Thay '{rules[0][0]}' → '{rules[0][1]}'" if len(rules) == 1 else f"Áp dụng {len(rules)} thuật ngữ")
            self.commit(what)
        return cnt

    # ---------------------------------------------------------- xuất dữ liệu
    def sub_cues(self, t0=0.0, t1=None):
        out = []
        for s in self.subs_sorted():
            if t1 is not None and (s.end <= t0 or s.start >= t1):
                continue
            if t1 is None and s.end <= t0:
                continue
            a = max(s.start, t0) - t0
            b = (min(s.end, t1) if t1 is not None else s.end) - t0
            out.append(dict(id=len(out) + 1, start=a, end=max(b, a + 0.1), text=s.text))
        return out

    def export_cues(self):
        out = []
        for i, s in enumerate(self.subs_sorted(), 1):
            c = self.clip(s.vid) if s.vid else None
            out.append(dict(id=i, start=s.start, end=s.end, text=(tag_prefix(c.text) if c else "") + s.text))
        return out

    def write_export(self):
        E.save_json(self.export_path(), {"saved": time.time(), "cues": self.export_cues()})

    def overlaps(self):
        """Các clip chồng lên clip trước CÙNG LÀN (khác làn thì không tính là chồng)."""
        bad, lanes = set(), {}
        for c in self.clips_sorted():
            lanes.setdefault(c.track, []).append(c)
        for cs in lanes.values():
            for a, b in zip(cs, cs[1:]):
                if b.a_start < a.a_end - 0.02:
                    bad.update((a.id, b.id))
        return bad

    # ---------------------------------------------------------- lưu / mở
    def to_dict(self):
        return dict(version=self.VERSION, cfg=ser_cfg(self.cfg), clips=[asdict(c) for c in self.clips],
                    subs=[asdict(s) for s in self.subs], glossary=self.glossary, saved=time.time())

    def save(self, path=None, mark_clean=True):
        E.save_json(path or self.project_path(), self.to_dict())
        if mark_clean:
            self.dirty = False
            self.write_export()

    @classmethod
    def load(cls, path):
        d = E.load_json(path)
        if not d or "clips" not in d:
            raise RuntimeError("File dự án không hợp lệ.")
        p = cls(de_cfg(d["cfg"]), [_from(VClip, x) for x in d["clips"]], [_from(SClip, x) for x in d["subs"]])
        p.glossary = [list(x) for x in d.get("glossary", [])]
        return p

    # ---------------------------------------------------------- render
    def render_out(self, clips, subs, rep, cancel, progress, segment=None, out_path=None):
        """Chạy ở luồng nền trên bản sao clip/sub. segment=(t0,t1) để render thử một đoạn ngắn."""
        cfg = dict(self.cfg)
        info = cfg["info"]
        ed = self.work_dir()
        bgm_src, mode = self.ensure_bgm(rep, cancel, None)
        if mode == E.MODE_KEEP:
            bgm_src = cfg["video"]
        t0, t1 = segment if segment else (0.0, self.duration)
        rep.status("⏳ Đang trộn track giọng đọc...", "#00d2ff")
        voice = self.mix_voice(t0, t1 if segment else self.duration + 2.0, clips)
        master = ed / ("voice_seg.wav" if segment else "voice_master.wav")
        E.write_wav_mono(master, voice, SR)
        tmp = Project(cfg, [], list(subs))
        cues = tmp.sub_cues(t0, t1 if segment else None)
        if segment:
            cfg["segment"] = (t0, t1)
        out = Path(out_path) if out_path else E.unique_path(E.resolve_output_path(cfg["video"], cfg.get("out_dir"), cfg.get("out_name")))
        out.parent.mkdir(parents=True, exist_ok=True)
        E.render_video(cfg, cues, [], master, bgm_src, mode, out, rep, cancel, progress)
        return out


# ============================================================ BỘ ĐỆM NGHE THỬ (vá theo vùng, không dựng lại cả file)
FR = 0.02                    # độ dài khung tính ducking
FRS = int(FR * SR)


class PreviewMix:
    """Bản trộn nghe thử nằm trong RAM: giọng + nhạc nền (float16) + hệ số ducking theo khung 20ms.

    Khi sửa clip chỉ tính lại ĐÚNG vùng thời gian bị ảnh hưởng (vị trí cũ + mới của clip đổi), rồi vá thẳng
    vào bộ đệm đang phát -> không đổi nguồn phát, không phải dựng lại cả file, không nhảy âm.
    Bộ nhớ ~ 2 mảng x 24kHz x 2 byte ~ 350MB cho video 1 giờ.
    """
    CHUNK = 60.0             # tính từng đoạn tối đa 60s để không phình RAM tạm

    def __init__(self, proj):
        self.proj = proj
        self.n = int((proj.duration + 2.0) * SR)
        self.voice = np.zeros(self.n, dtype=np.float16)
        self.bgm = None
        self.bgm_loaded = False
        self.duck = bool(proj.cfg.get("duck"))
        self.nfr = self.n // FRS + 2
        self.gain = np.ones(self.nfr, dtype=np.float32)
        self.sig = {}
        self.rev = 0

    # ---- cấu hình đọc tại thời điểm phát
    @property
    def tv(self):
        return float(self.proj.cfg.get("tts_vol", 100)) / 100.0

    @property
    def bv(self):
        v = float(self.proj.cfg.get("bgm_vol", 65)) / 100.0
        return min(v, 0.35) if self.proj.cfg.get("audio_mode") == E.MODE_KEEP else v

    # ---- tìm vùng thay đổi
    @staticmethod
    def clip_sig(c):
        return (c.src, round(c.start, 4), round(c.src_in, 4), round(c.src_out, 4), round(c.speed, 4),
                round(c.volume, 3), round(c.fade_in, 3), round(c.fade_out, 3), round(c.pad_before, 4),
                round(c.pad_after, 4), bool(c.muted))

    @staticmethod
    def _span(sig):
        start, a, b, sp, pb, pa = sig[1], sig[2], sig[3], sig[4], sig[8], sig[9]
        return start, start + pb + max(0.0, b - a) / max(0.05, sp) + pa

    def diff(self, clips):
        """-> (danh sách (t0,t1) cần tính lại, chữ ký mới). Rỗng nếu không có gì đổi."""
        new, by_id, spans = {}, {}, []
        for c in clips:
            if c.src:
                new[c.id] = self.clip_sig(c)
                by_id[c.id] = c
        for cid, sg in new.items():
            old = self.sig.get(cid)
            if old != sg:
                spans.append(self._span(sg))
                if old is not None:
                    spans.append(self._span(old))
        for cid, old in self.sig.items():
            if cid not in new:
                spans.append(self._span(old))
        return self._merge(spans), new

    def _merge(self, spans):
        end_t = self.n / SR
        sp = sorted((max(0.0, a - 0.01), min(end_t, b + 0.01)) for a, b in spans if b > a)
        out = []
        for a, b in sp:
            if out and a <= out[-1][1] + 1.0:             # vùng cách nhau < 1s gộp lại (ít lần tính hơn)
                out[-1] = (out[-1][0], max(out[-1][1], b))
            else:
                out.append((a, b))
        pieces = []
        for a, b in out:
            while b - a > self.CHUNK:
                pieces.append((a, a + self.CHUNK))
                a += self.CHUNK
            pieces.append((a, b))
        return pieces

    def compute(self, clips, ranges, cancel=None):
        """Luồng nền: tính phần giọng của các vùng + (lần đầu) nạp nhạc nền. KHÔNG sửa bộ đệm."""
        patches = []
        index = self.proj.clip_index(clips)             # dựng một lần, dùng cho mọi vùng
        for a, b in ranges:
            if cancel is not None and cancel.is_set():
                raise E.Cancelled()
            patches.append((int(round(a * SR)), self.proj.mix_voice(a, b, index=index)))
        load = not self.bgm_loaded
        return dict(patches=patches, load_bgm=load, bgm=self.proj.load_bgm_array(self.n, cancel) if load else None)

    def apply(self, res, sig):
        """Luồng giao diện: vá bộ đệm (nhanh, vài ms)."""
        lo, hi = self.n, 0
        for i0, arr in res["patches"]:
            i1 = min(self.n, i0 + arr.size)
            if i1 > i0:
                self.voice[i0:i1] = arr[:i1 - i0].astype(np.float16)
                lo, hi = min(lo, i0), max(hi, i1)
        if res.get("load_bgm"):
            self.bgm, self.bgm_loaded = res["bgm"], True
            self.duck = bool(self.proj.cfg.get("duck")) or self.proj.cfg.get("audio_mode") == E.MODE_KEEP
            lo, hi = 0, self.n
        self.sig = sig
        if hi > lo and self.bgm is not None and self.duck:
            self._regain(lo, hi)
        self.rev += 1
        return (lo / SR, hi / SR) if hi > lo else None

    def _regain(self, lo, hi):
        f0, f1 = max(0, lo // FRS - 25), min(self.nfr - 1, hi // FRS + 25)
        fa, fb = max(0, f0 - 25), min(self.n // FRS, f1 + 25)
        if fb <= fa:
            return
        v = np.abs(self.voice[fa * FRS: fb * FRS].astype(np.float32)).reshape(-1, FRS).max(axis=1)
        act = (v * self.tv > 0.02).astype(np.float32)
        sm = np.clip(np.convolve(act, np.ones(20, np.float32) / 20, mode="same") * 3.0, 0.0, 1.0)
        g = 1.0 - 0.6 * sm
        i0, i1 = f0 - fa, min(g.size, f1 - fa + 1)
        self.gain[f0:f0 + (i1 - i0)] = g[i0:i1]

    def read(self, i0, n):
        """n mẫu (24kHz) của bản trộn cuối từ mẫu i0; ngoài phạm vi = im lặng."""
        out = np.zeros(n, dtype=np.float32)
        a, b = max(0, int(i0)), min(self.n, int(i0) + n)
        if b <= a:
            return out
        seg = self.voice[a:b].astype(np.float32) * self.tv
        if self.bgm is not None:
            g = self.gain[np.arange(a, b) // FRS] if self.duck else 1.0
            seg += self.bgm[a:b].astype(np.float32) * self.bv * g
        out[a - int(i0): b - int(i0)] = seg
        return np.clip(out, -1.0, 1.0)


class Stretcher:
    """Phát với tốc độ x (giữ nguyên cao độ) bằng WSOLA đơn giản — mô phỏng atempo của bản xuất.
    Đọc ngẫu nhiên từ PreviewMix nên seek tức thì; phát liên tục theo từng khối HS mẫu."""
    L, HS, D = 1024, 512, 256

    def __init__(self, mix):
        self.mix = mix
        self.win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(self.L) / self.L)).astype(np.float32)   # Hann tuần hoàn
        self.reset(0, 1.0)

    def reset(self, src_pos, rate):
        self.rate = float(rate)
        self.nom = float(src_pos)
        self.tail = np.zeros(self.HS, dtype=np.float32)
        self.prev = None
        self.buf = np.zeros(0, dtype=np.float32)

    def pull(self, n):
        while self.buf.size < n:
            self._step()
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def _step(self):
        Hs, D, L = self.HS, self.D, self.L
        if abs(self.rate - 1.0) < 1e-3:
            blk = self.mix.read(int(round(self.nom)), Hs)
            self.nom += Hs
            self.buf = np.concatenate([self.buf, blk])
            return
        a = int(round(self.nom))
        delta = 0
        if self.prev is not None:
            seg = self.mix.read(a - D, Hs + 2 * D)
            target = self.mix.read(self.prev + Hs, Hs)
            if float(np.dot(target, target)) > 1e-8:
                cc = np.correlate(seg, target, mode="valid")
                c2 = np.concatenate([[0.0], np.cumsum(seg.astype(np.float64) ** 2)])
                en = c2[Hs:] - c2[:-Hs]
                delta = int(np.argmax(cc / np.sqrt(en + 1e-9))) - D
        p = a + delta
        frame = self.mix.read(p, L) * self.win
        blk = self.tail + frame[:Hs]
        self.tail = frame[Hs:]
        self.prev = p
        self.nom += Hs * self.rate
        self.buf = np.concatenate([self.buf, blk])

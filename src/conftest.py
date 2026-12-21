# -*- coding: utf-8 -*-
"""Cấu hình chung cho bộ test. Chạy:  pip install pytest  rồi  pytest -q   (tại thư mục chứa app.py)

Mọi test dùng thư mục dữ liệu tạm (VTP_HOME) nên KHÔNG đụng vào ~/.video_tool_pro thật của bạn."""
import os
import sys
import shutil
import tempfile
import subprocess
import threading
from pathlib import Path

_TMP_HOME = tempfile.mkdtemp(prefix="vtp_test_home_")
os.environ["VTP_HOME"] = _TMP_HOME                     # phải đặt TRƯỚC khi import engine
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import engine as E


class DummyRep:
    def __init__(self):
        self.logs = []

    def log(self, m):
        self.logs.append(str(m))

    def status(self, m, c=""):
        self.logs.append(str(m))

    def progress(self, f, l=""):
        pass


@pytest.fixture(scope="session", autouse=True)
def _cleanup_home():
    yield
    shutil.rmtree(_TMP_HOME, ignore_errors=True)


@pytest.fixture(scope="session")
def video(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("cần ffmpeg trong PATH")
    p = tmp_path_factory.mktemp("media") / "vid.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=25:duration=20",
                    "-f", "lavfi", "-i", "sine=frequency=300:duration=20", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(p)], check=True)
    return str(p)


@pytest.fixture(scope="session")
def mp3_sample(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("cần ffmpeg trong PATH")
    p = tmp_path_factory.mktemp("mp3") / "one.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=1.2",
                    "-c:a", "libmp3lame", str(p)], check=True)
    return p.read_bytes()


@pytest.fixture
def rep():
    return DummyRep()


@pytest.fixture
def fake_tts(monkeypatch):
    """Thay Edge-TTS bằng sóng sin (độ dài theo số chữ). Trả về danh sách các câu THỰC SỰ được tạo mới (không tính cache)."""
    calls = []

    def fake(self, items, progress):
        for it in items:
            if not it["speak"] or self._cached(it["voice"], it["speak"]) is not None:
                continue
            calls.append(it["speak"])
            p = self._cache_path(it["voice"], it["speak"]).with_suffix(".wav")
            n = int(max(0.6, 0.07 * len(it["speak"])) * E.TTS_SR)
            t = np.arange(n) / E.TTS_SR
            a = np.zeros(n, np.float32)
            lead = int(0.15 * E.TTS_SR)
            a[lead:-lead] = 0.3 * np.sin(2 * np.pi * (200 + len(it["speak"]) % 7 * 40) * t[lead:-lead])
            E.write_wav_mono(p, a, E.TTS_SR)
        progress(1.0)
    monkeypatch.setattr(E.TTSBuilder, "_synth_all", fake)
    return calls


@pytest.fixture
def make_project(video, fake_tts, rep):
    import editor_core as K

    def make(n=5, gap=3.0, mode=None, text="Xin chào đây là câu số {i} của video thử nghiệm"):
        cfg = K.default_cfg(video)
        cfg["audio_mode"] = mode or E.MODE_MUTE
        cues = [dict(id=i + 1, start=1 + i * gap, end=3.4 + i * gap, text=text.format(i=i + 1)) for i in range(n)]
        return K.Project.create(cfg, cues, rep, threading.Event())
    return make

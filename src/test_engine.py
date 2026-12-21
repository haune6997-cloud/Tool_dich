# -*- coding: utf-8 -*-
import os
import sys
import time
import json
import random
import asyncio
import threading
import http.server
from pathlib import Path

import numpy as np
import pytest
import engine as E


def mkcfg(work, **kw):
    cfg = dict(work=Path(work), target="Tiếng Việt", voice=E.TARGETS["Tiếng Việt"]["voices"][0], rate=10, pitch=0,
               auto_sync=True, max_speed=1.2, ai_shorten=True, tts_batch=False, tts_concurrency=1, tts_timeout=30, tts_proxy="")
    cfg.update(kw)
    cfg["work"].mkdir(parents=True, exist_ok=True)
    return cfg


# ------------------------------------------------------------------ cache giọng khi chạy lại
def test_ai_shorten_is_cached_between_runs(tmp_path, fake_tts, rep):
    """Lỗi cũ: AI rút gọn khác nhau mỗi lần -> trượt cache giọng -> phải gọi giọng + AI lại."""
    class Tr:
        calls = 0

        def shorten(self, reqs):
            Tr.calls += 1
            return {r["id"]: r["text"][:len(r["text"]) // 2] + f" {random.randint(100, 999)}" for r in reqs}
    cues = [dict(id=i + 1, start=i * 1.5, end=i * 1.5 + 1.2, text=f"Đây là một câu thoại rất dài cần đọc thật nhanh trong thời gian ngắn số {i}") for i in range(6)]
    cfg = mkcfg(tmp_path)

    def run():
        fake_tts.clear()
        Tr.calls = 0
        E.TTSBuilder(cfg, rep, threading.Event(), Tr()).build([dict(c) for c in cues], 10.0, lambda f: None)
        return len(fake_tts), Tr.calls
    first, second = run(), run()
    assert first[1] == 1 and first[0] > 0
    assert second == (0, 0)                                  # chạy lại: không gọi giọng, không gọi AI


def test_graceful_cancel_keeps_inflight_batches(tmp_path, mp3_sample, rep, monkeypatch):
    pytest.importorskip("edge_tts")
    started = []

    async def slow_fetch(text, voice, rate_s, pitch_s, proxy, deadline, want):
        started.append(text)
        await asyncio.sleep(0.8)
        return mp3_sample, []
    monkeypatch.setattr(E, "edge_fetch", slow_fetch)
    cfg = mkcfg(tmp_path, ai_shorten=False, tts_concurrency=2)
    cancel = threading.Event()
    tb = E.TTSBuilder(cfg, rep, cancel)
    items = tb._prep([dict(id=i + 1, start=i, end=i + 1, text=f"Câu thử nghiệm hủy số {i} nội dung khác nhau") for i in range(10)])
    threading.Timer(1.0, cancel.set).start()
    with pytest.raises(E.Cancelled):
        tb._synth_all(items, lambda f: None)
    stored = len(list((tmp_path / "tts_cache").glob("*.mp3")))
    assert stored == len(started) > 0                         # mọi câu đã gọi đều được lưu cache


def test_status_line_reports_cache_vs_new(tmp_path, mp3_sample, rep, monkeypatch):
    pytest.importorskip("edge_tts")

    async def fast(text, voice, rate_s, pitch_s, proxy, deadline, want):
        return mp3_sample, []
    monkeypatch.setattr(E, "edge_fetch", fast)
    cfg = mkcfg(tmp_path, ai_shorten=False)
    tb = E.TTSBuilder(cfg, rep, threading.Event())
    items = tb._prep([dict(id=i + 1, start=i, end=i + 1, text=f"Câu số {i}") for i in range(4)])
    tb._synth_all(items[:2], lambda f: None)
    rep.logs.clear()
    tb._synth_all(items, lambda f: None)
    assert any("2 câu dùng cache" in m and "gọi mới 2 câu" in m for m in rep.logs)


# ------------------------------------------------------------------ RAM: audio vượt ngân sách nạp lại từ cache
def test_audio_ram_budget_gives_identical_master(tmp_path, fake_tts, rep, monkeypatch):
    cues = [dict(id=i + 1, start=i * 2.0, end=i * 2.0 + 1.8, text=f"Câu số {i} để thử ghép âm thanh") for i in range(6)]
    out = {}
    for name, budget in (("ram", 10 ** 9), ("spill", 0)):
        monkeypatch.setattr(E.TTSBuilder, "AUDIO_RAM_BUDGET", budget)
        cfg = mkcfg(tmp_path / name, ai_shorten=False)
        master, _r, _c = E.TTSBuilder(cfg, rep, threading.Event()).build([dict(c) for c in cues], 15.0, lambda f: None)
        out[name] = E.read_wav_mono_float(master)
    assert out["ram"].size == out["spill"].size
    assert np.allclose(out["ram"], out["spill"], atol=1e-6)


# ------------------------------------------------------------------ TTS dự phòng Azure (máy chủ giả)
class _Handler(http.server.BaseHTTPRequestHandler):
    seen, payload = [], b""

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8")
        _Handler.seen.append((dict(self.headers), body))
        self.send_response(200)
        self.send_header("Content-Type", "audio/mpeg")
        self.end_headers()
        self.wfile.write(_Handler.payload)

    def log_message(self, *a):
        pass


def test_azure_fallback_when_edge_fails(tmp_path, mp3_sample, rep, monkeypatch):
    pytest.importorskip("edge_tts")
    _Handler.seen, _Handler.payload = [], mp3_sample
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("AZURE_TTS_KEY", "khoa-thu-nghiem")
    monkeypatch.setenv("AZURE_TTS_REGION", "southeastasia")
    monkeypatch.setenv("AZURE_TTS_ENDPOINT", f"http://127.0.0.1:{srv.server_port}/v1")

    async def boom(*a, **k):
        raise RuntimeError("Edge hỏng")
    monkeypatch.setattr(E, "edge_fetch", boom)
    monkeypatch.setattr(random, "uniform", lambda a, b: 0.01)
    cfg = mkcfg(tmp_path, ai_shorten=False)
    tb = E.TTSBuilder(cfg, rep, threading.Event())
    items = tb._prep([dict(id=i + 1, start=i, end=i + 1, text=f"Câu dự phòng số {i} & thử") for i in range(3)])
    try:
        tb._synth_all(items, lambda f: None)
    finally:
        srv.shutdown()
    assert all(tb._cached(it["voice"], it["speak"]) for it in items)       # cả 3 câu đều có giọng nhờ Azure
    hdr, body = _Handler.seen[0]
    assert hdr["Ocp-Apim-Subscription-Key"] == "khoa-thu-nghiem"
    assert "vi-VN-" in body and "<prosody" in body and "&amp;" in body                    # SSML đúng, ký tự & đã được thoát
    assert any("Azure" in m for m in rep.logs)


def test_no_azure_when_not_configured(monkeypatch):
    for k in ("AZURE_TTS_KEY", "AZURE_TTS_REGION", "AZURE_TTS_ENDPOINT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setitem(sys.modules, "keyring", None)
    assert E.azure_settings() is None


# ------------------------------------------------------------------ khóa bí mật
@pytest.fixture
def secrets(monkeypatch):
    monkeypatch.setitem(sys.modules, "keyring", None)                     # buộc không có keyring
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(E, "_dpapi", lambda data, protect: bytes(b ^ 0x5A for b in data))   # DPAPI giả, đảo được
    E.save_json(E.SETTINGS_FILE, {})
    return E


def test_secret_is_not_stored_in_plain_text(secrets):
    assert E.store_api_key("sk-bi-mat-123") == "dpapi"
    raw = Path(E.SETTINGS_FILE).read_text(encoding="utf-8")
    assert "sk-bi-mat-123" not in raw and "api_key_dpapi" in raw
    assert E.get_saved_api_key() == "sk-bi-mat-123"


def test_legacy_base64_key_is_migrated(secrets):
    import base64
    E.save_json(E.SETTINGS_FILE, {"api_key_b64": base64.b64encode(b"sk-cu").decode()})
    assert E.get_saved_api_key() == "sk-cu"
    st = E.load_json(E.SETTINGS_FILE)
    assert "api_key_b64" not in st and "api_key_dpapi" in st


def test_weak_fallback_when_dpapi_unavailable(secrets, monkeypatch):
    def broken(data, protect):
        raise OSError("không phải Windows")
    monkeypatch.setattr(E, "_dpapi", broken)
    assert E.secret_set("deepseek", "sk-x") == "file-weak"
    assert E.secret_get("deepseek") == "sk-x"                              # vẫn dùng được, chỉ bị hạ cấp + ghi cảnh báo
    E.forget_api_key()
    assert E.secret_get("deepseek") == ""


# ------------------------------------------------------------------ PATH ffmpeg
def test_ffmpeg_path_only_added_when_real(tmp_path, monkeypatch):
    exe = "ffmpeg.exe" if E.IS_WIN else "ffmpeg"
    good = tmp_path / "bin"
    good.mkdir()
    (good / exe).write_text("x")
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("VTP_FFMPEG_DIR", str(good))
    assert E.setup_ffmpeg_path() == str(good)
    assert os.environ["PATH"].startswith(str(good))
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("VTP_FFMPEG_DIR", str(tmp_path / "khong-ton-tai"))
    before = os.environ["PATH"]
    if not E.IS_WIN:
        assert E.setup_ffmpeg_path() is None and os.environ["PATH"] == before


# ------------------------------------------------------------------ nhật ký lỗi
def test_swallowed_errors_are_logged_with_traceback():
    try:
        {}["thiếu"]
    except KeyError:
        E.swallow("test:khoa-thieu")
    E.file_log("dòng log thử nghiệm")
    for h in E.log.handlers:
        h.flush()
    text = Path(E.LOG_FILE).read_text(encoding="utf-8")
    assert "test:khoa-thieu" in text and "KeyError" in text and "dòng log thử nghiệm" in text


def test_no_silent_pass_left_in_engine():
    """Mọi `except ...: pass/continue` còn lại phải đi qua swallow() để để lại dấu vết."""
    import ast
    src = Path(E.__file__).read_text(encoding="utf-8")
    bad = [n.lineno for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ExceptHandler)
           and len(n.body) == 1 and isinstance(n.body[0], (ast.Pass, ast.Continue)) and n.lineno > 40]
    assert bad == []


# ------------------------------------------------------------------ dọn cache
def test_cleanup_only_removes_regenerable_data(tmp_path):
    work = E.WORK_ROOT
    old, new = work / "video_cu", work / "video_moi"
    for d in (old, new):
        (d / "tts_cache").mkdir(parents=True, exist_ok=True)
        (d / "demucs").mkdir(exist_ok=True)
        (d / "editor").mkdir(exist_ok=True)
        (d / "tts_cache" / "a.mp3").write_bytes(b"x" * 1000)
        (d / "demucs" / "b.wav").write_bytes(b"y" * 2000)
        (d / "source_44k.wav").write_bytes(b"z" * 500)
        (d / "editor" / "project.vtedit.json").write_text("{}")
    past = time.time() - 90 * 86400
    for f in old.rglob("*"):
        os.utime(f, (past, past))
    assert E.cleanup_old_cache(60, dry_run=True)[0] == 1 and (old / "tts_cache").exists()      # chạy thử: chưa xóa
    n, freed = E.cleanup_old_cache(60)
    assert n == 1 and freed == 3500
    assert not (old / "tts_cache").exists() and not (old / "demucs").exists() and not (old / "source_44k.wav").exists()
    assert (old / "editor" / "project.vtedit.json").exists()                  # chỉnh sửa tay được giữ nguyên
    assert (new / "tts_cache" / "a.mp3").exists()                              # video dùng gần đây không bị đụng
    assert E.cleanup_old_cache(0) == (0, 0)                                    # 0 = tắt

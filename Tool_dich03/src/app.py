# -*- coding: utf-8 -*-
"""
Video Tool Pro v3 - Giao diện (CustomTkinter). Lõi xử lý nằm trong engine.py.

Cài đặt:
    pip install customtkinter opencv-python pillow numpy openai "edge-tts>=7.2" faster-whisper demucs num2words
    (khuyên dùng:  pip install -U av keyring)
    Audio Editor (timeline kiểu CapCut):  pip install PySide6
    Cần đặt cùng thư mục: app.py, engine.py, editor_core.py, editor_media.py, editor_timeline.py, editor_window.py
    Cần có ffmpeg + ffprobe trong PATH.

Lưu ý: chỉ dùng cho nội dung bạn sở hữu hoặc có quyền dịch / chỉnh sửa / phát hành.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import *          # noqa: F401,F403  (toàn bộ lõi xử lý; engine tự nạp DLL PyTorch/NVIDIA + PATH ffmpeg)

# ============================================================ GIAO DIỆN
import tkinter as tk
import importlib.util
import traceback
from tkinter import filedialog, messagebox
import cv2
from PIL import Image, ImageTk
import customtkinter as ctk

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

SUB_COLORS = {"Vàng": "#FFE600", "Trắng": "#FFFFFF", "Xanh ngọc": "#00E5FF", "Xanh lá": "#7CFF6B", "Cam": "#FFA500"}
LANG_NAMES = {"zh": "Chinese", "en": "English", "ja": "Japanese", "ko": "Korean", "vi": "Vietnamese",
              None: "the source language (auto-detect it)"}
FONTS = ["Arial", "Segoe UI", "Tahoma", "Verdana", "Times New Roman", "Roboto", "Be Vietnam Pro", "DejaVu Sans"]
PREVIEW_MAX_W, PREVIEW_MAX_H = 720, 420

# Bảng màu giao diện
C = dict(
    bg="#0b0d12", panel="#11141b", card="#181c26", card2="#1f2430", field="#0e1117", border="#2a3041",
    accent="#5b8cff", accent_h="#4673e6", ok="#22b865", ok_h="#1a9a54", danger="#e5484d", danger_h="#c13a3f",
    render="#ee5a2f", render_h="#cf4721", neutral="#2a3042", neutral_h="#394159",
    text="#e8ebf4", muted="#8d96ab", cyan="#2fd4ee",
)
FONT = "Segoe UI"
def F(size=12, weight="normal"):
    return (FONT, size, weight)

# ============================================================ SMART AUDIO SYNC & SUBTITLE EDITOR (giao diện)
SEV_COLOR = {"ok": "#1fa855", "info": "#2f7fd4", "warn": "#e08a1e", "error": "#e5484d"}
SEV_TEXT = {"ok": "#7ee2a8", "info": "#7db8f5", "warn": "#f0b45a", "error": "#ff7b7f"}

def _mmss(t):
    t = max(0.0, float(t))
    return f"{int(t // 60):02d}:{t % 60:05.2f}"

class AudioPlayer:
    """Phát file wav: ưu tiên ffplay, rồi winsound (Windows) / afplay (macOS) / aplay."""
    def __init__(self):
        self.proc = None

    def stop(self):
        try:
            if self.proc and self.proc.poll() is None:
                self.proc.kill()
        except Exception:
            pass
        self.proc = None
        if IS_WIN:
            try:
                import winsound
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass

    def play(self, path):
        self.stop()
        path = str(path)
        if have_tool("ffplay"):
            self.proc = subprocess.Popen(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path], **hide_kw())
        elif IS_WIN:
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        elif sys.platform == "darwin" and have_tool("afplay"):
            self.proc = subprocess.Popen(["afplay", path])
        elif have_tool("aplay"):
            self.proc = subprocess.Popen(["aplay", "-q", path])
        else:
            raise RuntimeError(f"Không tìm thấy trình phát âm thanh. File: {path}")

class SmartSyncWindow(ctk.CTkToplevel):
    PAGE = 40

    def __init__(self, app, cfg, analysis, mode="standalone", ev=None, box=None):
        super().__init__(app)
        self.app, self.cfg, self.mode, self.ev, self.box = app, cfg, mode, ev, box
        self.title("Smart Audio Sync & Subtitle Editor")
        self.geometry("1000x880")
        self.minsize(820, 640)
        self.configure(fg_color=C["bg"])
        self.analysis = analysis
        self.cues = [dict(c) for c in analysis["cues"]]
        self.cancel_ev = threading.Event()
        self.player = AudioPlayer()
        self.alive, self.working, self.decided = True, False, False
        self.only_issues = tk.BooleanVar(value=analysis["summary"]["need_fix"] > 0)
        self.limit = self.PAGE
        self.cards = {}
        self._prog_t = 0.0
        self._build()
        self.render_all()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(250, self.lift)

    # ------------------------------------------------------------ dựng giao diện
    def _build(self):
        a = self.app
        top = ctk.CTkFrame(self, fg_color=C["card"], corner_radius=12, border_width=1, border_color=C["border"])
        top.pack(fill="x", padx=12, pady=(12, 6))
        head = ctk.CTkFrame(top, fg_color="transparent")
        head.pack(fill="x", padx=14, pady=(10, 2))
        ctk.CTkLabel(head, text="Smart Audio Sync", font=F(15, "bold"), text_color=C["text"]).pack(side="left")
        self.badge_holder = ctk.CTkFrame(head, fg_color="transparent")
        self.badge_holder.pack(side="right")
        self.lbl_range = ctk.CTkLabel(top, text="", font=F(11), text_color=C["muted"], anchor="w")
        self.lbl_range.pack(fill="x", padx=14)
        tl = ctk.CTkFrame(top, fg_color="transparent")
        tl.pack(fill="x", padx=14, pady=(2, 0))
        self.lab = tk.Canvas(tl, width=104, height=104, bg=C["card"], highlightthickness=0)
        self.lab.pack(side="left")
        for y, t in ((8, "Timeline video"), (42, "Phụ đề gốc"), (76, "Track giọng đọc")):
            self.lab.create_text(2, y, text=t, anchor="w", fill=C["muted"], font=(FONT, 9))
        self.cv = tk.Canvas(tl, height=104, bg=C["card"], highlightthickness=0)
        self.cv.pack(side="left", fill="x", expand=True)
        self.hbar = ctk.CTkScrollbar(top, orientation="horizontal", command=self.cv.xview, height=12)
        self.hbar.pack(fill="x", padx=(118, 14), pady=(2, 0))
        self.cv.configure(xscrollcommand=self.hbar.set)
        zr = ctk.CTkFrame(top, fg_color="transparent")
        zr.pack(fill="x", padx=14, pady=(2, 8))
        ctk.CTkLabel(zr, text="Phóng to timeline", font=F(10), text_color=C["muted"]).pack(side="left")
        dur = max(1.0, float(analysis_dur(self.analysis)))
        self.zoom = tk.DoubleVar(value=max(4.0, min(60.0, 820.0 / dur)))
        ctk.CTkSlider(zr, from_=3, to=80, variable=self.zoom, width=220, command=lambda v: self._draw_timeline(),
                      progress_color=C["accent"], button_color=C["accent"], fg_color=C["neutral"]).pack(side="left", padx=8)
        ctk.CTkLabel(zr, text="Xanh = tốt · Cam = cảnh báo · Đỏ = lỗi · Bấm vào khối để nhảy tới câu",
                     font=F(10), text_color=C["muted"]).pack(side="right")

        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=14, pady=(2, 2))
        ctk.CTkLabel(bar, text="Danh sách câu thoại", font=F(13, "bold"), text_color=C["text"]).pack(side="left")
        self.btn_reana = a._btn(bar, "🔄 Phân tích lại", "neutral", width=120, height=28, command=self.reanalyze)
        self.btn_reana.pack(side="right", padx=3)
        self.btn_all = a._btn(bar, "🛠 Áp dụng tất cả đề xuất", "primary", width=190, height=28, command=self.apply_all)
        self.btn_all.pack(side="right", padx=3)
        a._switch(bar, "Chỉ hiện câu có vấn đề", self.only_issues, command=self._rebuild_cards).pack(side="right", padx=10)

        self.list = ctk.CTkScrollableFrame(self, fg_color=C["panel"], corner_radius=10, scrollbar_button_color=C["neutral"],
                                           scrollbar_button_hover_color=C["neutral_h"])
        self.list.pack(fill="both", expand=True, padx=12, pady=4)

        bot = ctk.CTkFrame(self, fg_color=C["card"], corner_radius=12, border_width=1, border_color=C["border"])
        bot.pack(fill="x", padx=12, pady=(4, 12))
        self.pb = ctk.CTkProgressBar(bot, height=8, progress_color=C["accent"], fg_color=C["neutral"])
        self.pb.set(0)
        self.pb.pack(fill="x", padx=14, pady=(10, 2))
        self.lbl_state = ctk.CTkLabel(bot, text="", font=F(11), text_color=C["muted"], anchor="w")
        self.lbl_state.pack(fill="x", padx=14)
        row = ctk.CTkFrame(bot, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=(4, 10))
        if self.mode == "review":
            self.btn_ok = a._btn(row, "✅ Xác nhận & tiếp tục render", "render", height=38, command=self.confirm)
            self.btn_ok.pack(side="left", fill="x", expand=True, padx=4)
            a._btn(row, "⛔ Hủy render", "danger", width=120, height=38, command=self.cancel_render).pack(side="left", padx=4)
        else:
            self.btn_ok = a._btn(row, "💾 Áp dụng vào ô phụ đề", "ok", height=38, command=self.apply_to_box)
            self.btn_ok.pack(side="left", fill="x", expand=True, padx=4)
            a._btn(row, "Đóng", "neutral", width=100, height=38, command=self._on_close).pack(side="left", padx=4)
        self.busy_btns = [self.btn_reana, self.btn_all, self.btn_ok]

    # ------------------------------------------------------------ hiển thị
    def render_all(self):
        sm = self.analysis["summary"]
        for w in self.badge_holder.winfo_children():
            w.destroy()
        if sm["need_fix"]:
            text, col = f"Có {sm['need_fix']} lỗi cần xử lý", SEV_COLOR["warn"]
        else:
            text, col = "Tất cả đã đồng bộ", SEV_COLOR["ok"]
        self._badge(self.badge_holder, text, col).pack()
        rows = self.analysis["rows"]
        end = max([r["real_end"] for r in rows if r["has_audio"]] + [analysis_dur(self.analysis)] + [1.0])
        self.lbl_range.configure(text=f"{sm['total']} câu · {sm['errors']} lỗi · {sm['warns']} cảnh báo      00:00 – {_mmss(end)[:5]}")
        self._draw_timeline()
        self._rebuild_cards()

    @staticmethod
    def _badge(parent, text, color):
        f = ctk.CTkFrame(parent, fg_color=color, corner_radius=10)
        ctk.CTkLabel(f, text=text, font=F(10, "bold"), text_color="white").pack(padx=10, pady=1)
        return f

    def _draw_timeline(self):
        cv = self.cv
        cv.delete("all")
        rows = self.analysis["rows"]
        dur = max([analysis_dur(self.analysis), 1.0] + [r["real_end"] for r in rows if r["has_audio"]])
        pps = float(self.zoom.get())
        cv.configure(scrollregion=(0, 0, int(dur * pps) + 30, 104))
        step = next((s for s in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600) if s * pps >= 56), 600)
        t = 0
        while t <= dur + 0.001:
            x = t * pps
            cv.create_line(x, 14, x, 22, fill=C["border"])
            lbl = f"{int(t)}s" if dur < 120 else f"{int(t // 60):02d}:{int(t % 60):02d}"
            cv.create_text(x + 3, 8, text=lbl, anchor="w", fill=C["muted"], font=(FONT, 8))
            t += step
        cv.create_rectangle(0, 24, dur * pps, 28, fill=C["neutral"], outline="")
        for r in rows:
            cv.create_rectangle(r["start"] * pps, 36, max(r["end"] * pps, r["start"] * pps + 2), 48, fill="#3b4a6b", outline="")
        for r in rows:
            if not r["has_audio"]:
                continue
            x0, x1 = r["real_start"] * pps, max(r["real_end"] * pps, r["real_start"] * pps + 3)
            tag = f"b{r['idx']}"
            cv.create_rectangle(x0, 60, x1, 92, fill=SEV_COLOR[r["sev"]], outline=C["bg"], tags=(tag,))
            if x1 - x0 > 36:
                cv.create_text(x0 + 4, 76, text=f"Câu {r['id']}", anchor="w", fill="white", font=(FONT, 9, "bold"), tags=(tag,))
            cv.tag_bind(tag, "<Button-1>", lambda e, i=r["idx"]: self.focus_row(i))
            cv.tag_bind(tag, "<Enter>", lambda e: cv.configure(cursor="hand2"))
            cv.tag_bind(tag, "<Leave>", lambda e: cv.configure(cursor=""))

    def _rebuild_cards(self):
        for w in self.list.winfo_children():
            w.destroy()
        self.cards = {}
        rows = self.analysis["rows"]
        if self.only_issues.get():
            rows = [r for r in rows if r["sev"] in ("warn", "error")]
        if not rows:
            ctk.CTkLabel(self.list, text="✅ Không có câu nào cần xử lý. Bấm 'Xác nhận' để tiếp tục." if self.only_issues.get()
                         else "Không có dữ liệu.", font=F(12), text_color=C["muted"]).pack(pady=30)
            return
        for r in rows[:self.limit]:
            self._make_card(r)
        if len(rows) > self.limit:
            self.app._btn(self.list, f"Hiện thêm ({len(rows) - self.limit} câu nữa)", "neutral", height=30,
                          command=lambda: self._more()).pack(pady=8)

    def _more(self):
        self.limit += self.PAGE
        self._rebuild_cards()

    def _make_card(self, r):
        a = self.app
        card = ctk.CTkFrame(self.list, fg_color=C["card"], corner_radius=10, border_width=1, border_color=C["border"])
        card.pack(fill="x", padx=4, pady=4)
        self.cards[r["idx"]] = card
        head = ctk.CTkFrame(card, fg_color="transparent")
        head.pack(fill="x", padx=12, pady=(8, 0))
        ctk.CTkLabel(head, text=f"Câu {r['id']:02d}", font=F(13, "bold"), text_color=C["text"]).pack(side="left")
        self._badge(head, r["label"], SEV_COLOR[r["sev"]]).pack(side="right")
        ctk.CTkLabel(card, text=r["text"], font=F(12), text_color=C["text"], anchor="w", justify="left",
                     wraplength=880).pack(fill="x", padx=12, pady=(4, 2))
        meta = (f"Bắt đầu: {_mmss(r['start'])} · Kết thúc: {_mmss(r['end'])} · Thời lượng: {r['cue_dur']:.2f} giây")
        ctk.CTkLabel(card, text=meta, font=F(10), text_color=C["muted"], anchor="w").pack(fill="x", padx=12)
        if r["has_audio"]:
            m2 = (f"Giọng đọc: {r['tts_dur']:.2f}s (phát âm {r['voiced']:.2f}s, lặng đầu/cuối {r['lead']:.2f}/{r['tail']:.2f}s) · "
                  f"Tốc độ: {r['speed']:.2f}x · Phát thực tế {_mmss(r['real_start'])} → {_mmss(r['real_end'])}")
            ctk.CTkLabel(card, text=m2, font=F(10), text_color=C["muted"], anchor="w").pack(fill="x", padx=12)
        for it in r["issues"]:
            ctk.CTkLabel(card, text=it["msg"], font=F(11), text_color=SEV_TEXT[it["sev"]], anchor="w", justify="left",
                         wraplength=880).pack(fill="x", padx=12, pady=(1, 0))
        if r["fixes"] and r["sev"] in ("warn", "error"):
            f0 = r["fixes"][0]
            ctk.CTkLabel(card, text=f"💡 {f0['label']} - {f0['desc']}", font=F(10), text_color=C["cyan"], anchor="w",
                         justify="left", wraplength=880).pack(fill="x", padx=12, pady=(1, 0))
        btns = ctk.CTkFrame(card, fg_color="transparent")
        btns.pack(fill="x", padx=10, pady=(6, 8))
        if r["has_audio"]:
            a._btn(btns, "▶ Nghe thử", "neutral", width=100, height=28, command=lambda r=r: self.play_row(r)).pack(side="left", padx=2)
        a._btn(btns, "✏ Chỉnh sửa", "neutral", width=100, height=28, command=lambda r=r: self.edit_row(r)).pack(side="left", padx=2)
        if r["fixes"]:
            b = a._btn(btns, "💡 Đề xuất sửa", "ok", width=120, height=28)
            b.configure(command=lambda r=r, b=b: self.fix_menu(r, b))
            b.pack(side="left", padx=2)

    def focus_row(self, idx):
        row = self.analysis["rows"][idx]
        if self.only_issues.get() and row["sev"] not in ("warn", "error"):
            self.only_issues.set(False)
        while True:
            vis = [r for r in self.analysis["rows"] if not self.only_issues.get() or r["sev"] in ("warn", "error")]
            pos = next((k for k, r in enumerate(vis) if r["idx"] == idx), 0)
            if pos < self.limit:
                break
            self.limit += self.PAGE
        self._rebuild_cards()
        self.update_idletasks()
        card = self.cards.get(idx)
        if not card:
            return
        card.configure(border_color=C["accent"], border_width=2)
        try:
            canvas = self.list._parent_canvas
            bb = canvas.bbox("all")
            total = max(1, bb[3] - bb[1])
            canvas.yview_moveto(max(0.0, (card.winfo_y() - 8) / total))
        except Exception:
            pass

    # ------------------------------------------------------------ thao tác
    def _post(self, fn):
        self.app.q.put(("call", lambda: fn() if self.alive else None))

    def set_busy(self, busy, msg=""):
        self.working = busy
        for b in self.busy_btns:
            b.configure(state="disabled" if busy else "normal")
        self.lbl_state.configure(text=msg)
        if not busy:
            self.pb.set(0)

    def _prog(self, f):
        now = time.monotonic()
        if f < 1.0 and now - self._prog_t < 0.15:
            return
        self._prog_t = now
        self._post(lambda: self.pb.set(max(0.0, min(1.0, f))))

    def play_row(self, r):
        def job():
            try:
                tb = TTSBuilder(self.cfg, self.app.rep, self.cancel_ev)
                p = tb._cached(r["voice"], r["speak"])
                if p is None:
                    self.app.rep.log("⚠ Chưa có file giọng cho câu này - bấm 'Phân tích lại' trước.")
                    return
                a = trim_silence(decode_segment(p, r["speed"] if r["speed"] > 1.01 else 1.0))
                out = Path(self.cfg["work"]) / "sync_preview.wav"
                write_wav_mono(out, a, TTS_SR)
                self.player.play(out)
            except Exception as e:
                self.app.rep.log(f"⚠ Nghe thử lỗi: {e}")
        threading.Thread(target=job, daemon=True).start()

    def fix_menu(self, r, btn):
        if self.working:
            return
        m = tk.Menu(self, tearoff=0)
        for f in r["fixes"]:
            m.add_command(label=f"{f['label']}", command=lambda f=f: self.apply_fix(r, f))
        m.post(btn.winfo_rootx(), btn.winfo_rooty() + btn.winfo_height())

    def apply_fix(self, r, f):
        key = f["key"]
        if key == "shorten":
            return self._run_shorten([r])
        if key == "raise_speed":
            self.cfg["max_speed"] = f["value"]
            self.app.vars["max_speed"].set(f["value"])
            return self.reanalyze()
        self.cues = apply_sync_fix(self.cues, r, key, f)
        self.reanalyze()

    def apply_all(self):
        if self.working:
            return
        todo = [r for r in self.analysis["rows"] if r["sev"] in ("warn", "error") and r["fixes"]]
        if not todo:
            self.lbl_state.configure(text="Không có đề xuất nào để áp dụng.")
            return
        shorten_rows, speed = [], None
        for r in todo:
            f = r["fixes"][0]
            if f["key"] == "shorten":
                shorten_rows.append(r)
            elif f["key"] == "raise_speed":
                speed = max(speed or 0, f["value"])
            else:
                self.cues = apply_sync_fix(self.cues, r, f["key"], f)
        if speed:
            self.cfg["max_speed"] = speed
            self.app.vars["max_speed"].set(speed)
        if shorten_rows:
            self._run_shorten(shorten_rows)
        else:
            self.reanalyze()

    def _run_shorten(self, rows):
        if self.working:
            return
        self.set_busy(True, f"⏳ AI đang rút gọn {len(rows)} câu...")
        base = [dict(c) for c in self.cues]

        def job():
            try:
                new = ai_shorten_rows(self.cfg, self.app.rep, self.cancel_ev, rows)
                cues, n = apply_shortened(base, rows, new)
                self.app.rep.log(f"✂ Smart Sync: AI đã rút gọn {n}/{len(rows)} câu.")
                def done():
                    self.cues = cues
                    self.set_busy(False)
                    self.reanalyze()
                self._post(done)
            except Exception as e:
                msg = str(e).splitlines()[0] if str(e) else type(e).__name__
                self._post(lambda: (self.set_busy(False, f"❌ Rút gọn thất bại: {msg}")))
        threading.Thread(target=job, daemon=True).start()

    def reanalyze(self):
        if self.working:
            return
        self.set_busy(True, "⏳ Đang tạo giọng (dùng cache) & phân tích lại timeline...")
        cues = [dict(c) for c in self.cues]

        def job():
            try:
                res = run_sync_analysis(self.cfg, self.app.rep, self.cancel_ev, cues, self._prog)
                def done():
                    self.analysis, self.cues = res, [dict(c) for c in res["cues"]]
                    self.limit = self.PAGE
                    self.set_busy(False)
                    self.render_all()
                    sm = res["summary"]
                    self.lbl_state.configure(text="✅ Đã phân tích lại." if not sm["need_fix"] else f"⚠ Còn {sm['need_fix']} câu cần xem lại.")
                self._post(done)
            except Cancelled:
                self._post(lambda: self.set_busy(False))
            except Exception as e:
                msg = str(e).splitlines()[0] if str(e) else type(e).__name__
                self._post(lambda: self.set_busy(False, f"❌ Phân tích thất bại: {msg}"))
        threading.Thread(target=job, daemon=True).start()

    def edit_row(self, r):
        if self.working:
            return
        c = self.cues[r["idx"]]
        win = ctk.CTkToplevel(self)
        win.title(f"Chỉnh sửa câu {r['id']:02d}")
        win.geometry("540x340")
        win.configure(fg_color=C["bg"])
        win.transient(self)
        ctk.CTkLabel(win, text="Nội dung (giữ [nam]/[nữ] ở đầu nếu muốn đổi giọng):", font=F(12), text_color=C["text"]).pack(anchor="w", padx=14, pady=(14, 2))
        box = self.app._textbox(win, height=110, font=F(13))
        box.pack(fill="x", padx=14)
        box.insert("0.0", c["text"])
        row = ctk.CTkFrame(win, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=10)
        v1, v2 = tk.StringVar(value=fmt_srt_time(c["start"])), tk.StringVar(value=fmt_srt_time(c["end"]))
        ctk.CTkLabel(row, text="Bắt đầu", font=F(12), text_color=C["text"]).pack(side="left")
        self.app._entry(row, v1, width=120).pack(side="left", padx=(6, 16))
        ctk.CTkLabel(row, text="Kết thúc", font=F(12), text_color=C["text"]).pack(side="left")
        self.app._entry(row, v2, width=120).pack(side="left", padx=6)
        err = ctk.CTkLabel(win, text="", font=F(11), text_color=SEV_TEXT["error"])
        err.pack(anchor="w", padx=14)

        def save():
            s, e = parse_time_str(v1.get()), parse_time_str(v2.get())
            text = box.get("0.0", "end").strip().replace("\n", " ")
            if s is None or e is None or e <= s:
                err.configure(text="Thời gian không hợp lệ (định dạng 00:00:01,200 và kết thúc > bắt đầu).")
                return
            if not text:
                err.configure(text="Nội dung không được để trống.")
                return
            self.cues[r["idx"]].update(start=s, end=e, text=text)
            win.destroy()
            self.reanalyze()
        btns = ctk.CTkFrame(win, fg_color="transparent")
        btns.pack(pady=8)
        self.app._btn(btns, "💾 Lưu & phân tích lại", "ok", width=170, command=save).pack(side="left", padx=6)
        self.app._btn(btns, "Hủy", "neutral", width=90, command=win.destroy).pack(side="left", padx=6)
        win.after(200, win.lift)

    # ------------------------------------------------------------ kết thúc
    def apply_to_box(self):
        self.app.set_subtitles(self.cues)
        self.app.rep.status("🎯 Đã áp dụng kết quả Smart Sync vào ô phụ đề.")
        if self.mode != "review":
            self.lbl_state.configure(text="✅ Đã áp dụng vào ô phụ đề.")

    def confirm(self):
        if self.working:
            return
        n = self.analysis["summary"]["errors"]
        if n and not messagebox.askyesno("Còn lỗi đồng bộ", f"Vẫn còn {n} câu bị lỗi. Vẫn tiếp tục render?", parent=self):
            return
        self.apply_to_box()
        self.decided = True
        self.box.update(action="confirm", cues=[dict(c) for c in self.cues])
        self.ev.set()
        self._destroy()

    def cancel_render(self):
        self.decided = True
        if self.box is not None:
            self.box["action"] = "cancel"
            self.ev.set()
        self._destroy()

    def _on_close(self):
        if self.mode == "review" and not self.decided:
            if not messagebox.askyesno("Hủy render?", "Đóng cửa sổ này sẽ hủy việc render. Tiếp tục?", parent=self):
                return
            return self.cancel_render()
        self._destroy()

    def _destroy(self):
        self.alive = False
        self.cancel_ev.set()
        self.player.stop()
        try:
            self.destroy()
        except Exception:
            pass

def analysis_dur(analysis):
    return analysis.get("duration") or 0.0

class UIStreamSink(StreamSink):
    def __init__(self, app):
        self.app = app
    def begin(self, cues):
        self.app.q.put(("stream_begin", [dict(c) for c in cues]))
    def line(self, cid, text):
        self.app.q.put(("stream_line", cid, text))
    def partial(self, cid, text):
        self.app.q.put(("stream_partial", cid, text))
    def end(self):
        self.app.q.put(("stream_end",))

class UIReporter(Reporter):
    def __init__(self, app):
        self.app = app
    def log(self, msg):
        self.app.q.put(("log", msg))
    def status(self, msg, color="#00ff88"):
        self.app.q.put(("status", msg, color))
        self.app.q.put(("log", msg))
    def progress(self, frac, label=""):
        self.app.q.put(("progress", frac, label))

class VideoReupApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Video Tool Pro v3 - Dịch, tách nhạc nền AI & lồng tiếng")
        self.geometry("1540x930")
        self.minsize(1240, 760)

        self.q = queue.Queue()
        self.rep = UIReporter(self)
        self.cancel = threading.Event()
        self.busy = False
        self.video_path = ""
        self.info = None
        self.work = None
        self.cap = None
        self.total_frames = 0
        self.frame_rgb = None
        self.tk_img = None
        self.prev_w, self.prev_h = 640, 360
        self.zones = [dict(enabled=True, x=0.07, y=0.82, w=0.86, h=0.12),
                      dict(enabled=False, x=0.02, y=0.02, w=0.30, h=0.10)]
        self.drag_start = None
        self.sync_win = None
        self.editor_proc = None
        self.editor_t0 = 0.0
        self._streaming = False
        self._stream_ids = {}
        self._scrub_job = None
        self._dirty = False
        self.vars = {}

        self._make_vars()
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(40, self._drain)
        self.after(30000, self._autosave_tick)
        self.after(300, self._startup_checks)

    def _make_vars(self):
        def S(n, v): self.vars[n] = tk.StringVar(value=v)
        def D(n, v): self.vars[n] = tk.DoubleVar(value=v)
        def B(n, v): self.vars[n] = tk.BooleanVar(value=v)

        D("blur_power", 20); B("flip", False); D("zoom", 1.05); D("speed", 1.05)
        S("encoder", "Tự động"); S("quality", "Chuẩn"); B("strip_meta", True); B("cleanup", True)
        S("model", "deepseek-flash"); S("src_lang", "Tự nhận diện"); S("target", "Tiếng Việt")
        S("style", list(STYLES)[2]); S("extra", ""); S("glossary", "")
        S("audio_mode", AUDIO_MODES[0]); S("demucs_model", "htdemucs"); S("whisper_model", "small")
        S("voice", TARGETS["Tiếng Việt"]["voices"][0]); D("rate", 10); D("pitch", 0)

        B("stream_translate", True); B("sync_review", True)
        B("auto_sync", True); D("max_speed", 1.20); B("ai_shorten", True); B("duck", True)
        D("bgm_vol", 65); D("tts_vol", 100); B("tts_batch", True); S("tts_proxy", "")
        B("sub_burn", True); S("sub_font", "Arial"); D("sub_size", 4.5); S("sub_color", "Vàng")
        D("sub_outline", 2); B("sub_box", False); S("sub_pos", "Theo vùng che 1")

        S("zone_sel", "Vùng 1"); B("z_enabled", True)
        D("z_x", 7); D("z_y", 82); D("z_w", 86); D("z_h", 12)
        S("api_key", ""); B("remember_key", False)
        S("out_dir", ""); S("out_name", "")
        for name, v in self.vars.items():
            if name not in ("api_key",):
                v.trace_add("write", lambda *a: setattr(self, "_dirty", True))

    # ------------------------------------------------------------ widget helpers (chỉ phục vụ giao diện)
    def _card(self, parent, title=None):
        card = ctk.CTkFrame(parent, fg_color=C["card"], corner_radius=12, border_width=1, border_color=C["border"])
        card.pack(fill="x", padx=6, pady=6)
        if title:
            ctk.CTkLabel(card, text=title, font=F(13, "bold"), text_color=C["text"], anchor="w").pack(
                fill="x", padx=12, pady=(10, 4))
        return card

    def _btn(self, parent, text, kind="neutral", **kw):
        fg, hv = {"primary": (C["accent"], C["accent_h"]), "ok": (C["ok"], C["ok_h"]),
                  "danger": (C["danger"], C["danger_h"]), "neutral": (C["neutral"], C["neutral_h"]),
                  "render": (C["render"], C["render_h"])}[kind]
        opts = dict(text=text, fg_color=fg, hover_color=hv, corner_radius=8, height=34,
                    font=F(12, "bold"), text_color="white", text_color_disabled="#9aa3b8")
        opts.update(kw)
        return ctk.CTkButton(parent, **opts)

    def _opt(self, parent, values, variable, **kw):
        opts = dict(values=values, variable=variable, fg_color=C["field"], button_color=C["neutral"],
                    button_hover_color=C["neutral_h"], dropdown_fg_color=C["card2"],
                    dropdown_hover_color=C["neutral_h"], dropdown_text_color=C["text"], text_color=C["text"],
                    corner_radius=8, height=32, font=F(12), dropdown_font=F(12))
        opts.update(kw)
        return ctk.CTkOptionMenu(parent, **opts)

    def _combo(self, parent, values, variable, **kw):
        opts = dict(values=values, variable=variable, fg_color=C["field"], border_color=C["border"],
                    button_color=C["neutral"], button_hover_color=C["neutral_h"], dropdown_fg_color=C["card2"],
                    dropdown_hover_color=C["neutral_h"], dropdown_text_color=C["text"], text_color=C["text"],
                    corner_radius=8, height=32, font=F(12), dropdown_font=F(12))
        opts.update(kw)
        return ctk.CTkComboBox(parent, **opts)

    def _entry(self, parent, variable, **kw):
        opts = dict(textvariable=variable, fg_color=C["field"], border_color=C["border"], border_width=1,
                    text_color=C["text"], placeholder_text_color=C["muted"], corner_radius=8, height=32, font=F(12))
        opts.update(kw)
        return ctk.CTkEntry(parent, **opts)

    def _switch(self, parent, text, variable, **kw):
        opts = dict(text=text, variable=variable, progress_color=C["accent"], button_color="#ffffff",
                    button_hover_color="#dfe6ff", fg_color=C["neutral"], text_color=C["text"], font=F(12))
        opts.update(kw)
        return ctk.CTkSwitch(parent, **opts)

    def _flabel(self, parent, text, padx=10, pady=(6, 0)):
        lbl = ctk.CTkLabel(parent, text=text, anchor="w", font=F(12), text_color=C["text"])
        lbl.pack(fill="x", padx=padx, pady=pady)
        return lbl

    def _sect(self, parent, text, padx=6, pady=(12, 2)):
        lbl = ctk.CTkLabel(parent, text=text, anchor="w", font=F(12, "bold"), text_color=C["accent"])
        lbl.pack(fill="x", padx=padx, pady=pady)
        return lbl

    def _hint(self, parent, text, wrap=270, color=None, **pack):
        lbl = ctk.CTkLabel(parent, text=text, anchor="w", justify="left", wraplength=wrap, font=F(10),
                           text_color=color or C["muted"])
        lbl.pack(fill="x", **(pack or dict(padx=12, pady=(0, 4))))
        return lbl

    def _textbox(self, parent, **kw):
        opts = dict(fg_color=C["field"], border_width=1, border_color=C["border"], corner_radius=8,
                    text_color=C["text"], scrollbar_button_color=C["neutral"],
                    scrollbar_button_hover_color=C["neutral_h"])
        opts.update(kw)
        return ctk.CTkTextbox(parent, **opts)

    def lslider(self, parent, text, var, lo, hi, steps=None, fmt="{:.2f}", command=None):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=(6, 0))
        ctk.CTkLabel(row, text=text, anchor="w", font=F(12), text_color=C["text"]).pack(side="left")
        val = ctk.CTkLabel(row, text="", anchor="e", font=F(12, "bold"), text_color=C["accent"])
        val.pack(side="right")
        def upd(*_):
            try: val.configure(text=fmt.format(var.get()))
            except Exception: pass
        var.trace_add("write", upd)
        upd()
        sl = ctk.CTkSlider(parent, from_=lo, to=hi, number_of_steps=steps, variable=var, command=command,
                           progress_color=C["accent"], button_color=C["accent"], button_hover_color=C["accent_h"],
                           fg_color=C["neutral"], height=16)
        sl.pack(fill="x", padx=10, pady=(2, 4))
        return sl

    # ------------------------------------------------------------ chọn nơi xuất file / tên file
    def choose_out_dir(self):
        init = self.vars["out_dir"].get().strip()
        if not init or not os.path.isdir(init):
            init = os.path.dirname(self.video_path) if self.video_path else str(Path.home())
        d = filedialog.askdirectory(title="Chọn thư mục lưu video xuất ra", initialdir=init)
        if d:
            self.vars["out_dir"].set(os.path.normpath(d))

    def clear_out_dir(self):
        self.vars["out_dir"].set("")

    def _refresh_outpath(self):
        try:
            if not self.video_path:
                self.lbl_outpath.configure(text="Chọn video để xem đường dẫn file xuất ra")
                return
            p = resolve_output_path(self.video_path, self.vars["out_dir"].get(), self.vars["out_name"].get())
            self.lbl_outpath.configure(text=f"➜ {p}")
        except Exception:
            pass

    # ------------------------------------------------------------ dựng giao diện
    def _build_ui(self):
        self.configure(fg_color=C["bg"])
        self.grid_columnconfigure(0, weight=0, minsize=330)
        self.grid_columnconfigure(1, weight=1, minsize=640)
        self.grid_columnconfigure(2, weight=0, minsize=430)
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=1)
        self._build_header()
        self._build_left()
        self._build_center()
        self._build_right()

    def _build_header(self):
        hd = ctk.CTkFrame(self, fg_color=C["card"], corner_radius=0, height=60, border_width=0)
        hd.grid(row=0, column=0, columnspan=3, sticky="ew")
        hd.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(hd, text="🎬", font=(FONT, 28)).grid(row=0, column=0, padx=(18, 8), pady=8)
        tb = ctk.CTkFrame(hd, fg_color="transparent")
        tb.grid(row=0, column=1, sticky="w")
        ctk.CTkLabel(tb, text="Video Tool Pro", font=F(19, "bold"), text_color=C["text"]).pack(anchor="w")
        ctk.CTkLabel(tb, text="Dịch  •  Tách nhạc nền AI  •  Lồng tiếng video", font=F(11),
                     text_color=C["muted"]).pack(anchor="w")
        steps = ctk.CTkFrame(hd, fg_color="transparent")
        steps.grid(row=0, column=2, padx=18)
        for i, t in enumerate(("① Chọn video", "② Tách sub + Dịch", "③ Render")):
            ctk.CTkLabel(steps, text=t, width=140, height=28, corner_radius=14, fg_color=C["card2"],
                         text_color=C["accent"], font=F(11, "bold")).pack(side="left", padx=4)
        tk.Frame(self, height=1, bg=C["border"]).grid(row=0, column=0, columnspan=3, sticky="sew")

    def _build_left(self):
        lp = ctk.CTkScrollableFrame(self, label_text="⚙  Video & Biến đổi hình ảnh", width=310,
                                    fg_color=C["panel"], corner_radius=14, border_width=1, border_color=C["border"],
                                    label_fg_color=C["card2"], label_text_color=C["text"], label_font=F(13, "bold"),
                                    scrollbar_button_color=C["neutral"], scrollbar_button_hover_color=C["neutral_h"])
        lp.grid(row=1, column=0, padx=(10, 5), pady=10, sticky="nsew")
        self.left = lp
        self._btn(lp, "📂  1. Chọn Video Gốc", "primary", height=42, font=F(13, "bold"),
                  command=self.load_video).pack(pady=(8, 4), padx=8, fill="x")
        self.lbl_video = ctk.CTkLabel(lp, text="Chưa chọn video", text_color=C["muted"], wraplength=290,
                                      font=F(11), justify="center")
        self.lbl_video.pack(pady=2)
        row = ctk.CTkFrame(lp, fg_color="transparent")
        row.pack(fill="x", padx=8)
        self._btn(row, "💾 Lưu dự án", width=130, command=self.save_project_as).pack(side="left", padx=2, expand=True, fill="x")
        self._btn(row, "📁 Mở dự án", width=130, command=self.open_project).pack(side="left", padx=2, expand=True, fill="x")

        f = self._card(lp, "🫥  Làm mờ phụ đề cứng của video gốc")
        self._hint(f, "Kéo chuột trên khung xem trước để vẽ vùng")
        self.seg_zone = ctk.CTkSegmentedButton(f, values=["Vùng 1", "Vùng 2"], variable=self.vars["zone_sel"],
                                               command=self._zone_select, selected_color=C["accent"],
                                               selected_hover_color=C["accent_h"], unselected_color=C["field"],
                                               unselected_hover_color=C["neutral"], fg_color=C["field"],
                                               font=F(12, "bold"), height=30)
        self.seg_zone.pack(pady=4, padx=10, fill="x")
        self._switch(f, "Bật làm mờ vùng này", self.vars["z_enabled"], command=self._zone_from_vars).pack(pady=4, padx=10, anchor="w")
        for key, text in (("z_x", "Vị trí X (trái → phải %)"), ("z_y", "Vị trí Y (trên → dưới %)"),
                          ("z_w", "Chiều rộng (%)"), ("z_h", "Chiều cao (%)")):
            self.lslider(f, text, self.vars[key], 0, 100, 200, "{:.0f}", command=lambda v: self._zone_from_vars())
        self.lslider(f, "Độ mờ", self.vars["blur_power"], 5, 40, 35, "{:.0f}", command=lambda v: self.update_preview())
        self._btn(f, "🔍 Dò gợi ý vùng phụ đề (thử nghiệm)", "neutral", command=self.start_detect_zone).pack(
            pady=(8, 10), padx=10, fill="x")

        f2 = self._card(lp, "🎞  Biến đổi khung hình")
        self._switch(f2, "Lật gương ngang (Flip)", self.vars["flip"]).pack(pady=4, padx=10, anchor="w")
        self.lslider(f2, "Phóng to viền (Zoom)", self.vars["zoom"], 1.0, 1.3, 30, "{:.2f}x")
        self.lslider(f2, "Tốc độ phát video", self.vars["speed"], 0.8, 1.3, 50, "{:.2f}x")
        ctk.CTkFrame(f2, fg_color="transparent", height=6).pack()

        f3 = self._card(lp, "📤  Xuất video")
        self._flabel(f3, "Bộ mã hoá")
        self._opt(f3, ["Tự động", "GPU NVIDIA", "CPU"], self.vars["encoder"]).pack(padx=10, pady=2, fill="x")
        self._flabel(f3, "Chất lượng")
        self._opt(f3, ["Cao", "Chuẩn", "Nhẹ"], self.vars["quality"]).pack(padx=10, pady=2, fill="x")

        self._flabel(f3, "Thư mục lưu file", pady=(10, 0))
        dr = ctk.CTkFrame(f3, fg_color="transparent")
        dr.pack(fill="x", padx=10, pady=2)
        dr.grid_columnconfigure(0, weight=1)
        self.entry_outdir = self._entry(dr, self.vars["out_dir"], placeholder_text="Cùng thư mục video gốc")
        self.entry_outdir.grid(row=0, column=0, sticky="ew")
        self._btn(dr, "📁", "primary", width=36, height=32, command=self.choose_out_dir).grid(row=0, column=1, padx=(6, 0))
        self._btn(dr, "✕", "neutral", width=32, height=32, command=self.clear_out_dir).grid(row=0, column=2, padx=(4, 0))
        self._hint(f3, "Để trống = lưu cùng thư mục với video gốc")

        self._flabel(f3, "Tên file xuất ra", pady=(4, 0))
        nr = ctk.CTkFrame(f3, fg_color="transparent")
        nr.pack(fill="x", padx=10, pady=2)
        nr.grid_columnconfigure(0, weight=1)
        self.entry_outname = self._entry(nr, self.vars["out_name"], placeholder_text="Tên file (không cần gõ .mp4)")
        self.entry_outname.grid(row=0, column=0, sticky="ew")
        ctk.CTkLabel(nr, text=".mp4", font=F(12, "bold"), text_color=C["muted"]).grid(row=0, column=1, padx=(6, 0))
        self.lbl_outpath = self._hint(f3, "Chọn video để xem đường dẫn file xuất ra", color=C["cyan"])
        self._hint(f3, "Nếu trùng tên file có sẵn, tự thêm _2, _3... để không ghi đè", color=C["muted"])
        self.vars["out_dir"].trace_add("write", lambda *a: self._refresh_outpath())
        self.vars["out_name"].trace_add("write", lambda *a: self._refresh_outpath())

        self._switch(f3, "Xoá metadata gốc", self.vars["strip_meta"]).pack(pady=(10, 4), padx=10, anchor="w")
        self._switch(f3, "Tự dọn file tạm sau khi xong", self.vars["cleanup"]).pack(pady=4, padx=10, anchor="w")
        self._btn(f3, "🧹 Xoá toàn bộ cache video này", "neutral", command=self.clear_cache).pack(pady=(6, 12), padx=10, fill="x")

    def _build_center(self):
        cp = ctk.CTkFrame(self, fg_color=C["panel"], corner_radius=14, border_width=1, border_color=C["border"])
        cp.grid(row=1, column=1, padx=5, pady=10, sticky="nsew")
        cp.grid_columnconfigure(0, weight=1)
        cp.grid_rowconfigure(5, weight=1)
        ctk.CTkLabel(cp, text="🖼  Khung xem trước & căn chỉnh vùng che", font=F(14, "bold"),
                     text_color=C["text"]).grid(row=0, column=0, pady=(12, 6))
        holder = ctk.CTkFrame(cp, fg_color="#080a0e", corner_radius=12, border_width=1, border_color=C["border"],
                              height=PREVIEW_MAX_H + 6)
        holder.grid(row=1, column=0, pady=4)
        self.canvas = tk.Canvas(holder, width=self.prev_w, height=self.prev_h, bg="#111111", highlightthickness=1,
                                highlightbackground=C["border"])
        self.canvas.pack(padx=8, pady=8, expand=True)
        self.canvas.bind("<ButtonPress-1>", self._canvas_down)
        self.canvas.bind("<B1-Motion>", self._canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._canvas_up)
        self.lbl_time = ctk.CTkLabel(cp, text="Kéo thanh trượt để xem các khung hình khác nhau (00:00)",
                                     font=F(11), text_color=C["muted"])
        self.lbl_time.grid(row=2, column=0)
        self.slider_tl = ctk.CTkSlider(cp, from_=0, to=100, command=self.scrub_video, progress_color=C["accent"],
                                       button_color=C["accent"], button_hover_color=C["accent_h"],
                                       fg_color=C["neutral"])
        self.slider_tl.set(10)
        self.slider_tl.grid(row=3, column=0, sticky="ew", padx=40, pady=4)

        pf = ctk.CTkFrame(cp, fg_color=C["card"], corner_radius=12, border_width=1, border_color=C["border"])
        pf.grid(row=4, column=0, sticky="ew", padx=20, pady=(8, 8))
        pf.grid_columnconfigure(0, weight=1)
        self.pbar = ctk.CTkProgressBar(pf, height=10, corner_radius=5, progress_color=C["accent"], fg_color=C["neutral"])
        self.pbar.set(0)
        self.pbar.grid(row=0, column=0, sticky="ew", padx=(14, 0), pady=(14, 4))
        self.btn_cancel = self._btn(pf, "⛔ Hủy", "danger", width=80, height=30, state="disabled", command=self.cancel_task)
        self.btn_cancel.grid(row=0, column=1, padx=(10, 12), pady=(10, 0))
        self.lbl_prog = ctk.CTkLabel(pf, text="", anchor="w", font=F(11), text_color=C["muted"])
        self.lbl_prog.grid(row=1, column=0, columnspan=2, sticky="w", padx=14)
        self.lbl_status = ctk.CTkLabel(pf, text="Sẵn sàng", text_color="#00ff88", font=F(13, "bold"), wraplength=600,
                                       justify="left", anchor="w")
        self.lbl_status.grid(row=2, column=0, columnspan=2, sticky="w", padx=14, pady=(2, 10))
        self.log_box = self._textbox(cp, font=("Consolas", 11), height=160, text_color="#c9d1e6", corner_radius=10)
        self.log_box.grid(row=5, column=0, sticky="nsew", padx=20, pady=(0, 14))

    def _build_right(self):
        rp = ctk.CTkFrame(self, fg_color=C["panel"], corner_radius=14, border_width=1, border_color=C["border"])
        rp.grid(row=1, column=2, padx=(5, 10), pady=10, sticky="nsew")
        rp.grid_rowconfigure(0, weight=1)
        rp.grid_columnconfigure(0, weight=1)
        self.tabs = ctk.CTkTabview(rp, fg_color=C["card"], corner_radius=12, border_width=1, border_color=C["border"],
                                   segmented_button_fg_color=C["field"], segmented_button_selected_color=C["accent"],
                                   segmented_button_selected_hover_color=C["accent_h"],
                                   segmented_button_unselected_color=C["field"],
                                   segmented_button_unselected_hover_color=C["neutral"], text_color="white")
        self.tabs.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        t1 = self.tabs.add("Dịch & Phụ đề")
        t2 = self.tabs.add("Giọng & Âm thanh")
        t3 = self.tabs.add("Hiển thị phụ đề")

        # ---------- tab 1
        t1.grid_columnconfigure(0, weight=1)
        r = 0
        key_row = ctk.CTkFrame(t1, fg_color="transparent")
        key_row.grid(row=r, column=0, sticky="ew", pady=3)
        key_row.grid_columnconfigure(0, weight=1)
        self.entry_key = self._entry(key_row, self.vars["api_key"], show="*", placeholder_text="DeepSeek API Key...")
        self.entry_key.grid(row=0, column=0, sticky="ew")
        ctk.CTkCheckBox(key_row, text="Nhớ", width=50, variable=self.vars["remember_key"], fg_color=C["accent"],
                        hover_color=C["accent_h"], border_color=C["border"], text_color=C["text"],
                        font=F(12)).grid(row=0, column=1, padx=8)
        r += 1
        self._combo(t1, ["deepseek-flash", "deepseek-v4-pro"], self.vars["model"]).grid(row=r, column=0, sticky="ew", pady=3)
        r += 1
        lang_row = ctk.CTkFrame(t1, fg_color="transparent")
        lang_row.grid(row=r, column=0, sticky="ew", pady=3)
        lang_row.grid_columnconfigure((0, 1), weight=1)
        self._opt(lang_row, list(SOURCE_LANGS), self.vars["src_lang"]).grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self._opt(lang_row, list(TARGETS), self.vars["target"], command=self._target_changed).grid(row=0, column=1, sticky="ew", padx=(3, 0))
        r += 1
        self._opt(t1, list(STYLES), self.vars["style"]).grid(row=r, column=0, sticky="ew", pady=3)
        r += 1
        self._entry(t1, self.vars["extra"], placeholder_text="Yêu cầu thêm cho AI (tuỳ chọn)...").grid(row=r, column=0, sticky="ew", pady=3)
        r += 1
        self._switch(t1, "⚡ Streaming bản dịch (hiện từng câu ngay khi AI viết)", self.vars["stream_translate"],
                     text_color=C["cyan"]).grid(row=r, column=0, sticky="w", pady=3)
        r += 1
        self.txt_gloss = self._textbox(t1, height=54, font=("Consolas", 11))
        self.txt_gloss.grid(row=r, column=0, sticky="ew", pady=3)
        r += 1
        gl = ctk.CTkLabel(t1, text="↑ Bảng tên nhân vật/địa danh (mỗi dòng: gốc=dịch). AI cũng tự học thêm khi dịch.",
                          text_color=C["muted"], font=F(10), wraplength=390, justify="left")
        gl.grid(row=r, column=0, sticky="w")
        r += 1
        btns = ctk.CTkFrame(t1, fg_color="transparent")
        btns.grid(row=r, column=0, sticky="ew", pady=5)
        btns.grid_columnconfigure(0, weight=1)
        self.btn_auto = self._btn(btns, "🎙️ 2. Tách Sub + Dịch", "ok", height=38, command=self.start_transcribe)
        self.btn_auto.grid(row=0, column=0, sticky="ew", padx=2)
        self.btn_loadsrt = self._btn(btns, "📄 Nạp SRT", "neutral", width=80, height=38, command=self.load_srt)
        self.btn_loadsrt.grid(row=0, column=1, padx=2)
        self.btn_transonly = self._btn(btns, "🌐 Dịch ô bên dưới", "primary", width=110, height=38, command=self.start_translate_only)
        self.btn_transonly.grid(row=0, column=2, padx=2)
        r += 1
        ctk.CTkLabel(t1, text="✏️ Sửa phụ đề trước khi tạo giọng (gắn [nam] / [nữ] đầu câu để đổi giọng):",
                     font=F(11, "bold"), text_color=C["text"], wraplength=400, justify="left").grid(row=r, column=0, sticky="w")
        r += 1
        self.txt_sub = self._textbox(t1, font=("Consolas", 12), undo=True)
        self.txt_sub.grid(row=r, column=0, sticky="nsew", pady=4)
        t1.grid_rowconfigure(r, weight=1)
        self.txt_sub.tag_config("tr_done", foreground="#8be9b0")
        self.txt_sub.tag_config("tr_live", foreground=C["cyan"])
        self.txt_sub.bind("<KeyRelease>", lambda e: setattr(self, "_dirty", True))
        r += 1
        tools = ctk.CTkFrame(t1, fg_color="transparent")
        tools.grid(row=r, column=0, sticky="ew")
        tools.grid_columnconfigure((0, 1, 2, 3), weight=1)
        self._btn(tools, "✔ Kiểm tra", width=60, command=self.check_srt).grid(row=0, column=0, padx=2, sticky="ew")
        self._btn(tools, "🛠 Tự sửa", width=60, command=self.fix_srt).grid(row=0, column=1, padx=2, sticky="ew")
        self._btn(tools, "🔈 Nghe thử", width=60, command=self.preview_line).grid(row=0, column=2, padx=2, sticky="ew")
        self._btn(tools, "💾 Lưu SRT", width=60, command=self.save_srt).grid(row=0, column=3, padx=2, sticky="ew")
        r += 1
        self.btn_sync = self._btn(t1, "🎯 Smart Sync: kiểm tra đồng bộ giọng ↔ video", "primary", height=34, command=self.start_smart_sync)
        self.btn_sync.grid(row=r, column=0, sticky="ew", pady=(4, 0))
        r += 1
        erow = ctk.CTkFrame(t1, fg_color="transparent")
        erow.grid(row=r, column=0, sticky="ew", pady=(4, 0))
        erow.grid_columnconfigure(0, weight=1)
        self.btn_editor = self._btn(erow, "🎬 Mở Audio Editor (timeline · kéo thả · waveform)", "render", height=34,
                                    command=self.open_audio_editor)
        self.btn_editor.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self._btn(erow, "📥 Nạp từ Editor", "neutral", width=120, height=34,
                  command=self.import_editor_export).grid(row=0, column=1)

        # ---------- tab 2
        sf = ctk.CTkScrollableFrame(t2, fg_color="transparent", scrollbar_button_color=C["neutral"],
                                    scrollbar_button_hover_color=C["neutral_h"])
        sf.pack(fill="both", expand=True)
        self._sect(sf, "🎚  Âm thanh gốc", pady=(4, 2))
        self._opt(sf, AUDIO_MODES, self.vars["audio_mode"]).pack(fill="x", padx=6, pady=2)
        self._flabel(sf, "Chất lượng tách nhạc (Demucs)", padx=6)
        self._opt(sf, ["htdemucs", "htdemucs_ft", "mdx_extra"], self.vars["demucs_model"]).pack(fill="x", padx=6, pady=2)
        self._flabel(sf, "Model nhận diện lời thoại (Whisper)", padx=6)
        self._opt(sf, ["tiny", "base", "small", "medium", "large-v3"], self.vars["whisper_model"]).pack(fill="x", padx=6, pady=2)
        self._sect(sf, "🗣  Giọng đọc", pady=(14, 2))
        self.combo_voice = self._combo(sf, TARGETS["Tiếng Việt"]["voices"], self.vars["voice"])
        self.combo_voice.pack(fill="x", padx=6, pady=2)
        self.lslider(sf, "Tốc độ đọc cơ bản", self.vars["rate"], -20, 50, 70, "{:+.0f}%")
        self.lslider(sf, "Cao độ giọng", self.vars["pitch"], -30, 30, 60, "{:+.0f} Hz")
        self.lslider(sf, "Âm lượng giọng đọc", self.vars["tts_vol"], 20, 250, 230, "{:.0f}%")
        self._switch(sf, "Khớp tốc độ đọc theo mốc SRT (Auto-Sync)", self.vars["auto_sync"], text_color=C["cyan"]).pack(anchor="w", padx=8, pady=(10, 2))
        self.lslider(sf, "Tăng tốc đọc tối đa (1.20 là chuẩn)", self.vars["max_speed"], 1.0, 1.4, 40, "{:.2f}x")
        self._switch(sf, "AI tự rút gọn câu đọc không kịp (cần API Key)", self.vars["ai_shorten"]).pack(anchor="w", padx=8, pady=3)
        self._switch(sf, "🎯 Smart Sync: dừng cho tôi nghe & xác nhận nếu có lỗi đồng bộ", self.vars["sync_review"], text_color=C["cyan"]).pack(anchor="w", padx=8, pady=3)
        self._switch(sf, "Gộp nhiều câu mỗi lần gọi Edge TTS (chống bị chặn)", self.vars["tts_batch"], text_color=C["cyan"]).pack(anchor="w", padx=8, pady=3)
        self._flabel(sf, "Proxy cho Edge TTS (tuỳ chọn, nhiều proxy cách nhau dấu phẩy)", padx=6, pady=(8, 0))
        self._entry(sf, self.vars["tts_proxy"], placeholder_text="http://user:pass@host:port").pack(fill="x", padx=6, pady=2)
        self._sect(sf, "🎵  Nhạc nền", pady=(14, 2))
        self.lslider(sf, "Âm lượng nhạc nền / tiếng động", self.vars["bgm_vol"], 0, 100, 100, "{:.0f}%")
        self._switch(sf, "Tự hạ nhạc nền khi có giọng đọc (ducking)", self.vars["duck"]).pack(anchor="w", padx=8, pady=6)

        # ---------- tab 3
        sf3 = ctk.CTkScrollableFrame(t3, fg_color="transparent", scrollbar_button_color=C["neutral"],
                                     scrollbar_button_hover_color=C["neutral_h"])
        sf3.pack(fill="both", expand=True)
        self._switch(sf3, "In phụ đề lên video", self.vars["sub_burn"]).pack(anchor="w", padx=8, pady=8)
        self._flabel(sf3, "Font chữ", padx=8)
        self._combo(sf3, FONTS, self.vars["sub_font"]).pack(fill="x", padx=8, pady=2)
        self.lslider(sf3, "Cỡ chữ (% chiều cao video)", self.vars["sub_size"], 2, 9, 70, "{:.1f}%", command=lambda v: self.update_preview())
        self._flabel(sf3, "Màu chữ", padx=8, pady=(8, 0))
        self._opt(sf3, list(SUB_COLORS), self.vars["sub_color"], command=lambda v: self.update_preview()).pack(fill="x", padx=8, pady=2)
        self.lslider(sf3, "Độ dày viền chữ", self.vars["sub_outline"], 0, 6, 12, "{:.1f}")
        self._switch(sf3, "Nền hộp mờ phía sau chữ", self.vars["sub_box"]).pack(anchor="w", padx=8, pady=8)
        self._flabel(sf3, "Vị trí phụ đề", padx=8)
        self._opt(sf3, ["Theo vùng che 1", "Đáy khung hình"], self.vars["sub_pos"], command=lambda v: self.update_preview()).pack(fill="x", padx=8, pady=2)

        self.btn_render = self._btn(rp, "🚀  3. TẠO GIỌNG ĐỌC & RENDER VIDEO", "render", height=48,
                                    font=F(14, "bold"), corner_radius=10, command=self.start_render)
        self.btn_render.grid(row=1, column=0, sticky="ew", padx=10, pady=(2, 4))
        self.btn_batch = self._btn(rp, "📦  Xử lý hàng loạt (tự động toàn bộ)", "neutral", height=36, command=self.start_batch)
        self.btn_batch.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 10))
        self.busy_buttons = [self.btn_auto, self.btn_render, self.btn_batch, self.btn_transonly, self.btn_loadsrt, self.btn_sync]

    def _drain(self):
        pend_partial = None
        try:
            for _ in range(200):
                item = self.q.get_nowait()
                kind = item[0]
                if kind == "stream_begin":
                    self._stream_begin(item[1])
                elif kind == "stream_line":
                    if pend_partial and pend_partial[0] == item[1]:
                        pend_partial = None
                    self._stream_set(item[1], item[2], "tr_done")
                elif kind == "stream_partial":
                    pend_partial = (item[1], item[2])
                elif kind == "stream_end":
                    pend_partial = None
                    self._stream_end()
                elif kind == "log":
                    self.log_box.insert("end", item[1] + "\n")
                    if int(self.log_box.index("end").split(".")[0]) > 600:
                        self.log_box.delete("1.0", "100.0")
                    self.log_box.see("end")
                elif kind == "status":
                    self.lbl_status.configure(text=item[1], text_color=item[2])
                elif kind == "progress":
                    self.pbar.set(max(0.0, min(1.0, item[1])))
                    self.lbl_prog.configure(text=item[2])
                elif kind == "subs":
                    self.set_subtitles(item[1])
                elif kind == "busy":
                    self._apply_busy(item[1])
                elif kind == "zone":
                    self._apply_detected_zone(item[1])
                elif kind == "call":
                    item[1]()
        except queue.Empty:
            pass
        if pend_partial:
            self._stream_set(pend_partial[0], pend_partial[1], "tr_live")
        self.after(40, self._drain)

    # ------------------------------------------------------------ streaming bản dịch -> ô phụ đề
    def _stream_begin(self, cues):
        self._stream_ids = {c["id"]: k for k, c in enumerate(cues)}
        self._streaming = False
        self.set_subtitles(cues)
        self._streaming = True
        self.txt_sub.configure(state="disabled")

    def _stream_set(self, cid, text, tag):
        k = self._stream_ids.get(cid)
        if k is None or not self._streaming:
            return
        ln = 4 * k + 3                      # khối SRT thứ k: dòng số, dòng giờ, dòng chữ, dòng trống
        self.txt_sub.configure(state="normal")
        try:
            self.txt_sub.delete(f"{ln}.0", f"{ln}.end")
            self.txt_sub.insert(f"{ln}.0", text, tag)
            self.txt_sub.see(f"{ln}.0")
        finally:
            self.txt_sub.configure(state="disabled" if self._streaming else "normal")

    def _stream_end(self):
        self._streaming = False
        self.txt_sub.configure(state="normal")

    # ------------------------------------------------------------ Smart Sync
    def open_sync_window(self, cfg, analysis, mode, ev=None, box=None):
        self._close_sync_window()
        self.sync_win = SmartSyncWindow(self, cfg, analysis, mode, ev, box)

    def _close_sync_window(self):
        w = self.sync_win
        self.sync_win = None
        if w is not None and w.alive:
            w.decided = True
            w._destroy()

    def sync_review_cb(self, cfg, analysis):
        """Chạy ở luồng worker: mở cửa sổ Smart Sync và chờ người dùng xác nhận."""
        ev, box = threading.Event(), {}
        self.q.put(("call", lambda: self.open_sync_window(cfg, analysis, "review", ev, box)))
        try:
            while not ev.wait(0.3):
                check_cancel(self.cancel)
        except Cancelled:
            self.q.put(("call", self._close_sync_window))
            raise
        if box.get("action") != "confirm":
            raise Cancelled()
        return box.get("cues")

    def start_smart_sync(self):
        if not self._need_video(): return
        cues = self.get_cues()
        if not cues:
            messagebox.showwarning("Phụ đề trống", "Ô phụ đề đang trống hoặc sai định dạng SRT!")
            return
        self._remember_key()
        cfg = self.make_cfg()
        def fn():
            pl = Pipeline(cfg, self.rep, self.cancel)
            self.rep.status("⏳ Smart Sync: tạo giọng đọc & đo thời lượng thực tế...", "#00d2ff")
            res = pl.sync_check(cues)
            sm = res["summary"]
            self.q.put(("call", lambda: self.open_sync_window(cfg, res, "standalone")))
            self.rep.status("🎯 Smart Sync: tất cả câu đã đồng bộ." if not sm["need_fix"]
                            else f"🎯 Smart Sync: {sm['need_fix']} câu cần xử lý (xem cửa sổ Smart Sync).",
                            "#00ff88" if not sm["need_fix"] else "#ffcc00")
            self.rep.progress(1.0, "Hoàn tất 100%")
        self.run_task(fn, "Smart Sync")

    # ------------------------------------------------------------ Audio Editor (PySide6, tiến trình riêng)
    def open_audio_editor(self):
        if not self._need_video(): return
        if self.editor_proc is not None and self.editor_proc.poll() is None:
            messagebox.showinfo("Audio Editor", "Audio Editor đang mở. Hãy chuyển sang cửa sổ đó.")
            return
        script = Path(__file__).resolve().with_name("editor_window.py")
        need = ("editor_window.py", "editor_core.py", "editor_media.py", "editor_timeline.py", "engine.py")
        missing = [f for f in need if not script.with_name(f).exists()]
        if missing:
            messagebox.showerror("Thiếu file", "Cần đặt các file sau cùng thư mục với app.py:\n\n  " + "\n  ".join(missing))
            return
        if importlib.util.find_spec("PySide6") is None:
            messagebox.showerror("Thiếu PySide6", "Audio Editor dùng PySide6. Cài bằng lệnh:\n\n    pip install PySide6")
            return
        self._remember_key()
        cfg = self.make_cfg()
        cfg.pop("api_key", None)
        ed = self.work / "editor"
        ed.mkdir(parents=True, exist_ok=True)
        launch = ed / "launch.json"
        save_json(launch, {"cfg": {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.items()},
                           "cues": self.get_cues()})
        self._autosave()
        self.editor_t0 = time.time()
        self._editor_log = ed / "editor_stderr.log"
        try:
            # tiến trình con tự nhân đôi handle nên app chính đóng bản của mình ngay sau khi spawn (không rò file handle)
            with open(self._editor_log, "w", encoding="utf-8") as logf:
                self.editor_proc = subprocess.Popen(
                    [sys.executable, str(script), "--launch", str(launch)], cwd=str(script.parent),
                    env=dict(os.environ, PYTHONIOENCODING="utf-8"), stderr=logf)
        except Exception as e:
            messagebox.showerror("Không mở được Editor", str(e))
            return
        self.rep.status("🎬 Đã mở Audio Editor. Chỉnh xong có thể xuất video ngay trong Editor, hoặc gửi phụ đề về đây.", "#00d2ff")
        self.after(1500, self._poll_editor)

    def _poll_editor(self):
        p = self.editor_proc
        if p is None: return
        if p.poll() is None:
            self.after(1500, self._poll_editor)
            return
        self.editor_proc = None
        if p.returncode not in (0, None):
            tail = ""
            try: tail = Path(self._editor_log).read_text(encoding="utf-8", errors="replace")[-700:]
            except Exception: pass
            messagebox.showerror("Audio Editor thoát với lỗi", f"Mã lỗi {p.returncode}\n\n{tail}")
            return
        self.import_editor_export(auto=True)

    def import_editor_export(self, auto=False):
        if not self.work: return
        path = self.work / "editor" / "editor_export.json"
        data = load_json(path) if path.exists() else None
        if not data or not data.get("cues"):
            if not auto: messagebox.showinfo("Nạp từ Editor", "Chưa có phụ đề nào từ Editor. Trong Editor chọn Tệp → Gửi phụ đề về app chính (hoặc Lưu).")
            return
        new = data["cues"]
        for i, c in enumerate(new, 1): c["id"] = i
        if cues_to_srt(new) == cues_to_srt(self.get_cues()):
            if not auto: messagebox.showinfo("Nạp từ Editor", "Phụ đề trong ô đã giống Editor.")
            return
        if messagebox.askyesno("Nạp từ Editor", f"Editor có {len(new)} dòng phụ đề khác với ô phụ đề hiện tại.\nNạp vào ô phụ đề (ghi đè)?"):
            self.set_subtitles(new)
            self.rep.status("📥 Đã nạp phụ đề từ Audio Editor.")

    def _apply_busy(self, busy):
        self.busy = busy
        for b in self.busy_buttons:
            b.configure(state="disabled" if busy else "normal")
        self.btn_cancel.configure(state="normal" if busy else "disabled")

    def _startup_checks(self):
        try: check_ffmpeg()
        except RuntimeError as e: messagebox.showerror("Thiếu FFmpeg", str(e))
        missing = []
        for mod, pipname in (("faster_whisper", "faster-whisper"), ("demucs", "demucs"), ("edge_tts", "edge-tts"), ("openai", "openai"), ("num2words", "num2words")):
            if importlib.util.find_spec(mod) is None:
                missing.append(pipname)
        if missing:
            self.rep.log("⚠ Thiếu thư viện: " + ", ".join(missing) + "  ->  pip install " + " ".join(missing))
        saved = get_saved_api_key()
        if saved:
            self.vars["api_key"].set(saved)
            if not os.environ.get("DEEPSEEK_API_KEY"):
                self.vars["remember_key"].set(True)
        self._dirty = False

    def load_video(self, path=None):
        if self.busy: return
        path = path or filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.mkv *.mov *.avi *.webm *.flv *.ts"), ("Tất cả", "*.*")])
        if not path: return
        try:
            check_ffmpeg()
            info = probe_video(path)
        except Exception as e:
            messagebox.showerror("Không mở được video", str(e))
            return
        self._autosave()
        if self.cap is not None: self.cap.release()
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            messagebox.showerror("Lỗi", "OpenCV không đọc được video này. Thử chuyển sang mp4/H.264.")
            self.cap = None
            return
        self.video_path, self.info = path, info
        self.work = work_dir_for(path)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        m, s = divmod(int(info["duration"]), 60)
        self.lbl_video.configure(text=f"{os.path.basename(path)}\n{info['width']}x{info['height']} • {m}:{s:02d} • {'có' if info['has_audio'] else 'KHÔNG có'} âm thanh", text_color="white")
        sc = min(PREVIEW_MAX_W / info["width"], PREVIEW_MAX_H / info["height"])
        self.prev_w, self.prev_h = max(2, int(info["width"] * sc)), max(2, int(info["height"] * sc))
        self.canvas.config(width=self.prev_w, height=self.prev_h)
        self.txt_sub.delete("0.0", "end")
        self.vars["out_name"].set(Path(path).stem + "_VI")
        self._refresh_outpath()
        proj = self.work / "project.json"
        if proj.exists() and messagebox.askyesno("Dự án cũ", "Tìm thấy dự án đã lưu cho video này.\nKhôi phục phụ đề & cài đặt?"):
            self._load_project_file(proj, load_video=False)
        self.slider_tl.set(10)
        self.scrub_video(10)
        self.rep.log(f"Đã nạp video: {path}")

    def scrub_video(self, val):
        if self._scrub_job: self.after_cancel(self._scrub_job)
        self._scrub_job = self.after(50, lambda: self._do_scrub(float(val)))

    def _do_scrub(self, val):
        self._scrub_job = None
        if not self.cap or not self.total_frames: return
        fno = max(0, min(self.total_frames - 1, int(val / 100.0 * self.total_frames)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, fno)
        ok, fr = self.cap.read()
        if not ok: return
        fr = cv2.cvtColor(cv2.resize(fr, (self.prev_w, self.prev_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        self.frame_rgb = fr
        t = (val / 100.0) * (self.info["duration"] if self.info else 0)
        self.lbl_time.configure(text=f"Khung hình tại {int(t // 60):02d}:{int(t % 60):02d}")
        self.update_preview()

    def update_preview(self, *_):
        if self.frame_rgb is None: return
        img = self.frame_rgb.copy()
        H0 = self.info["height"] if self.info else self.prev_h
        for z in self.zones:
            if not z["enabled"]: continue
            x0, y0, x1, y1 = self._zone_rect_px(z)
            if x1 - x0 < 2 or y1 - y0 < 2: continue
            sigma = max(1.0, float(self.vars["blur_power"].get()) * max(0.4, H0 / 1080.0) * self.prev_h / H0)
            img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (0, 0), sigma)
        self.tk_img = ImageTk.PhotoImage(Image.fromarray(img))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)
        sel = 0 if self.vars["zone_sel"].get() == "Vùng 1" else 1
        for i, z in enumerate(self.zones):
            if not z["enabled"]: continue
            x0, y0, x1, y1 = self._zone_rect_px(z)
            self.canvas.create_rectangle(x0, y0, x1, y1, outline="#00aaff" if i == sel else "#888888", width=2, dash=(4, 2))
            self.canvas.create_text(x0 + 4, y0 + 2, text=f"Vùng {i + 1}", anchor="nw", fill="#00aaff" if i == sel else "#aaaaaa", font=("Arial", 9, "bold"))
        if self.vars["sub_burn"].get():
            z0 = self.zones[0]
            if self.vars["sub_pos"].get() == "Theo vùng che 1" and z0["enabled"]:
                cx, cy = (z0["x"] + z0["w"] / 2) * self.prev_w, (z0["y"] + z0["h"] / 2) * self.prev_h
            else:
                cx, cy = self.prev_w / 2, self.prev_h * 0.92
            col = SUB_COLORS.get(self.vars["sub_color"].get(), "#FFE600")
            fs = max(8, int(self.prev_h * float(self.vars["sub_size"].get()) / 100.0 * 0.75))
            txt = "Phụ đề tiếng Việt mới hiện ở đây"
            self.canvas.create_text(cx + 1, cy + 1, text=txt, fill="black", font=("Arial", fs, "bold"))
            self.canvas.create_text(cx, cy, text=txt, fill=col, font=("Arial", fs, "bold"))

    def _zone_rect_px(self, z):
        x0, y0 = int(z["x"] * self.prev_w), int(z["y"] * self.prev_h)
        x1, y1 = min(self.prev_w, x0 + int(z["w"] * self.prev_w)), min(self.prev_h, y0 + int(z["h"] * self.prev_h))
        return x0, y0, x1, y1

    def _sel_idx(self):
        return 0 if self.vars["zone_sel"].get() == "Vùng 1" else 1

    def _zone_select(self, *_):
        z = self.zones[self._sel_idx()]
        self.vars["z_enabled"].set(z["enabled"])
        for k in ("x", "y", "w", "h"):
            self.vars["z_" + k].set(round(z[k] * 100, 1))
        self.update_preview()

    def _zone_from_vars(self, *_):
        z = self.zones[self._sel_idx()]
        z["enabled"] = bool(self.vars["z_enabled"].get())
        for k in ("x", "y", "w", "h"):
            z[k] = max(0.0, min(1.0, float(self.vars["z_" + k].get()) / 100.0))
        z["x"] = min(z["x"], 1.0 - 0.02)
        z["y"] = min(z["y"], 1.0 - 0.02)
        z["w"] = min(z["w"], 1.0 - z["x"])
        z["h"] = min(z["h"], 1.0 - z["y"])
        self.update_preview()

    def _canvas_down(self, e):
        if self.frame_rgb is None: return
        self.drag_start = (max(0, min(self.prev_w, e.x)), max(0, min(self.prev_h, e.y)))

    def _canvas_drag(self, e):
        if not self.drag_start: return
        x1, y1 = max(0, min(self.prev_w, e.x)), max(0, min(self.prev_h, e.y))
        x0, y0 = self.drag_start
        z = self.zones[self._sel_idx()]
        z["enabled"] = True
        z["x"], z["y"] = min(x0, x1) / self.prev_w, min(y0, y1) / self.prev_h
        z["w"], z["h"] = max(0.02, abs(x1 - x0) / self.prev_w), max(0.02, abs(y1 - y0) / self.prev_h)
        self.update_preview()

    def _canvas_up(self, e):
        if self.drag_start:
            self.drag_start = None
            self._zone_select()

    def start_detect_zone(self):
        if not self.video_path:
            messagebox.showwarning("Thiếu video", "Hãy chọn video trước.")
            return
        path = self.video_path
        def job():
            try:
                z = detect_subtitle_zone(path)
                self.q.put(("zone", z))
            except Exception as e:
                self.rep.log(f"⚠ Dò vùng lỗi: {e}")
        self.rep.status("⏳ Đang dò vùng phụ đề...", "#ffcc00")
        threading.Thread(target=job, daemon=True).start()

    def _apply_detected_zone(self, z):
        if not z:
            self.rep.status("Không dò được phụ đề cứng rõ ràng - hãy kéo chuột vẽ vùng thủ công.", "#ffcc00")
            return
        self.vars["zone_sel"].set("Vùng 1")
        self.zones[0].update(enabled=True, **z)
        self._zone_select()
        self.rep.status("✓ Đã gợi ý vùng phụ đề (Vùng 1) - hãy kiểm tra trên khung hình và chỉnh nếu cần.", "#00ff88")

    def _target_changed(self, target):
        voices = TARGETS[target]["voices"]
        self.combo_voice.configure(values=voices)
        self.vars["voice"].set(voices[0])

    def get_cues(self):
        return parse_srt(self.txt_sub.get("0.0", "end"))

    def set_subtitles(self, cues):
        self.txt_sub.configure(state="normal")
        self.txt_sub.delete("0.0", "end")
        self.txt_sub.insert("0.0", cues_to_srt(cues))
        self._dirty = True

    def load_srt(self):
        path = filedialog.askopenfilename(filetypes=[("SRT", "*.srt"), ("Tất cả", "*.*")])
        if not path: return
        data = None
        for enc in ("utf-8-sig", "utf-16", "gb18030", "cp1258", "latin-1"):
            try:
                with open(path, "r", encoding=enc) as f:
                    data = f.read()
                break
            except Exception:
                continue
        if data is None:
            messagebox.showerror("Lỗi", "Không đọc được file SRT.")
            return
        cues = parse_srt(data)
        if not cues:
            messagebox.showwarning("SRT", "Không tìm thấy dòng phụ đề hợp lệ trong file.")
            return
        self.set_subtitles(cues)
        self.rep.log(f"Đã nạp {len(cues)} dòng từ {os.path.basename(path)}")

    def save_srt(self):
        cues = self.get_cues()
        if not cues: return
        path = filedialog.asksaveasfilename(defaultextension=".srt", filetypes=[("SRT", "*.srt")])
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(cues_to_srt(cues))

    def check_srt(self):
        cues = self.get_cues()
        dur = self.info["duration"] if self.info else None
        errs, warns = validate_cues(cues, self.vars["target"].get(), dur, float(self.vars["max_speed"].get()))
        self.rep.log(f"--- Kiểm tra SRT: {len(cues)} dòng, {len(errs)} lỗi, {len(warns)} cảnh báo ---")
        for e in errs: self.rep.log("❌ " + e)
        for w in warns: self.rep.log("⚠ " + w)
        if not errs and not warns: self.rep.status("✅ SRT hợp lệ, không có vấn đề.")
        elif errs: self.rep.status(f"❌ SRT có {len(errs)} lỗi cần sửa (xem nhật ký bên dưới).", "red")
        else: self.rep.status(f"⚠ SRT có {len(warns)} cảnh báo (xem nhật ký). Có thể render được.", "#ffcc00")

    def fix_srt(self):
        cues = self.get_cues()
        if not cues: return
        dur = self.info["duration"] if self.info else None
        self.set_subtitles(normalize_cues(cues, dur))
        self.rep.status("🛠 Đã sắp xếp lại, cắt phần chồng lấn và xoá dòng trống.")

    def preview_line(self):
        text = self.txt_sub.get("0.0", "end")
        lines = text.split("\n")
        try: ln = int(self.txt_sub.index("insert").split(".")[0]) - 1
        except Exception: ln = 0
        ln = max(0, min(len(lines) - 1, ln))
        a = ln
        while a > 0 and lines[a - 1].strip(): a -= 1
        b = ln
        while b + 1 < len(lines) and lines[b + 1].strip(): b += 1
        cues = parse_srt("\n".join(lines[a:b + 1]))
        if not cues:
            messagebox.showinfo("Nghe thử", "Hãy đặt con trỏ vào một dòng phụ đề.")
            return
        tag, plain = strip_voice_tag(cues[0]["text"])
        voices = [v.split(" ")[0] for v in TARGETS[self.vars["target"].get()]["voices"]]
        voice = voices[tag] if tag is not None and tag < len(voices) else self.vars["voice"].get().split(" ")[0]
        rate, pitch = int(self.vars["rate"].get()), int(self.vars["pitch"].get())
        speak = tts_sanitize(plain)
        if not speak: return
        out = (self.work or APP_DIR) / "preview_line.mp3"
        out.parent.mkdir(parents=True, exist_ok=True)
        def job():
            try:
                import edge_tts
                proxy = (self.vars["tts_proxy"].get().strip().replace(";", ",").split(",")[0].strip() or None)
                async def go():
                    kw = {"proxy": proxy} if proxy else {}
                    if rate != 0: kw["rate"] = f"{rate:+d}%"
                    if pitch != 0: kw["pitch"] = f"{pitch:+d}Hz"
                    last = None
                    for k in range(3):
                        try:
                            await asyncio.wait_for(edge_tts.Communicate(speak, voice, **kw).save(str(out)), timeout=30)
                            return
                        except Exception as e:
                            last = e
                            await asyncio.sleep(1.5 * (k + 1))
                    raise last
                asyncio.run(go())
                if have_tool("ffplay"): subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(out)], **hide_kw())
                elif IS_WIN: os.startfile(str(out))
                else: self.rep.log(f"Đã tạo file nghe thử: {out}")
            except Exception as e:
                self.rep.log(f"⚠ Nghe thử lỗi: {e}")
        threading.Thread(target=job, daemon=True).start()

    def _collect_settings(self):
        d = {k: v.get() for k, v in self.vars.items() if k not in ("api_key", "remember_key")}
        d["zones"] = self.zones
        d["glossary_text"] = self.txt_gloss.get("0.0", "end").strip()
        return d

    def _apply_settings(self, d):
        for k, val in d.items():
            if k in self.vars and k not in ("api_key", "remember_key"):
                try: self.vars[k].set(val)
                except Exception: pass
        if isinstance(d.get("zones"), list) and len(d["zones"]) == 2:
            self.zones = d["zones"]
        self.txt_gloss.delete("0.0", "end")
        self.txt_gloss.insert("0.0", d.get("glossary_text", ""))
        self._target_changed_keep_voice()
        self._zone_select()

    def _target_changed_keep_voice(self):
        voices = TARGETS.get(self.vars["target"].get(), TARGETS["Tiếng Việt"])["voices"]
        self.combo_voice.configure(values=voices)

    def _project_data(self):
        return {"video": self.video_path, "settings": self._collect_settings(), "srt": self.txt_sub.get("0.0", "end").strip(), "saved": time.time()}

    def _autosave(self):
        if self.video_path and self.work:
            try:
                save_json(self.work / "project.json", self._project_data())
                self._dirty = False
            except Exception: pass

    def _autosave_tick(self):
        if self._dirty and not self.busy: self._autosave()
        self.after(30000, self._autosave_tick)

    def save_project_as(self):
        if not self.video_path:
            messagebox.showwarning("Thiếu video", "Hãy chọn video trước.")
            return
        default = Path(self.video_path).with_suffix(".vtproj.json")
        path = filedialog.asksaveasfilename(initialfile=default.name, initialdir=str(default.parent), defaultextension=".json", filetypes=[("Dự án", "*.json")])
        if path:
            save_json(path, self._project_data())
            self._autosave()
            self.rep.status(f"💾 Đã lưu dự án: {os.path.basename(path)}")

    def open_project(self):
        path = filedialog.askopenfilename(filetypes=[("Dự án", "*.json")])
        if path: self._load_project_file(Path(path), load_video=True)

    def _load_project_file(self, path, load_video):
        data = load_json(path)
        if not data:
            messagebox.showerror("Lỗi", "Không đọc được file dự án.")
            return
        if load_video:
            vp = data.get("video", "")
            if not vp or not os.path.exists(vp):
                messagebox.showerror("Lỗi", f"Không tìm thấy video của dự án:\n{vp}")
                return
            self.load_video(vp)
            if self.video_path != vp: return
        self._apply_settings(data.get("settings", {}))
        if data.get("srt"):
            self.txt_sub.delete("0.0", "end")
            self.txt_sub.insert("0.0", data["srt"])
        self.update_preview()
        self.rep.status("📁 Đã khôi phục dự án.")

    def clear_cache(self):
        if not self.work: return
        if self.busy:
            messagebox.showinfo("Đang chạy", "Hãy đợi tác vụ hiện tại xong.")
            return
        if messagebox.askyesno("Xoá cache", "Xoá toàn bộ file tạm của video này? Lần sau sẽ phải tách nhạc/tạo giọng lại."):
            keep = (self.work / "project.json")
            data = keep.read_bytes() if keep.exists() else None
            shutil.rmtree(self.work, ignore_errors=True)
            self.work.mkdir(parents=True, exist_ok=True)
            if data: keep.write_bytes(data)
            self.rep.status("🧹 Đã xoá cache.")

    def make_cfg(self, video_path=None, info=None, work=None):
        v = self.vars
        src_label = v["src_lang"].get()
        src_code = SOURCE_LANGS.get(src_label)
        key = v["api_key"].get().strip()
        cfg = dict(
            video=video_path or self.video_path, info=info or self.info, work=work or self.work,
            api_key=key, model=v["model"].get().strip() or "deepseek-flash", target=v["target"].get(),
            style=v["style"].get(), extra_prompt=v["extra"].get(), glossary=self.txt_gloss.get("0.0", "end"),
            src_lang=src_code, src_name=LANG_NAMES.get(src_code, "the source language"),
            audio_mode=v["audio_mode"].get(), demucs_model=v["demucs_model"].get(),
            whisper_model=v["whisper_model"].get(), voice=v["voice"].get(), rate=int(v["rate"].get()),
            pitch=int(v["pitch"].get()), auto_sync=bool(v["auto_sync"].get()), max_speed=float(v["max_speed"].get()),
            ai_shorten=bool(v["ai_shorten"].get()), duck=bool(v["duck"].get()),
            stream=bool(v["stream_translate"].get()), sync_review=bool(v["sync_review"].get()),
            tts_batch=bool(v["tts_batch"].get()), tts_proxy=v["tts_proxy"].get().strip(),
            bgm_vol=float(v["bgm_vol"].get()), tts_vol=float(v["tts_vol"].get()),
            zones=[dict(z) for z in self.zones], blur_power=float(v["blur_power"].get()),
            flip=bool(v["flip"].get()), zoom=float(v["zoom"].get()), speed=float(v["speed"].get()),
            encoder=v["encoder"].get(), quality=v["quality"].get(), strip_meta=bool(v["strip_meta"].get()),
            cleanup=bool(v["cleanup"].get()), sub_burn=bool(v["sub_burn"].get()), sub_font=v["sub_font"].get(),
            sub_size=float(v["sub_size"].get()), sub_color=SUB_COLORS.get(v["sub_color"].get(), "#FFE600"),
            sub_outline=float(v["sub_outline"].get()), sub_box=bool(v["sub_box"].get()), sub_pos=v["sub_pos"].get(),
            out_dir=v["out_dir"].get().strip(), out_name=v["out_name"].get().strip(),
        )
        return cfg

    def _remember_key(self):
        key = self.vars["api_key"].get().strip()
        if not key: return
        try:
            if self.vars["remember_key"].get(): store_api_key(key)
            else: forget_api_key()
        except Exception: pass

    def cancel_task(self):
        self.cancel.set()
        self.rep.status("⏳ Đang hủy...", "#ffcc00")

    def run_task(self, fn, title):
        if self.busy: return
        self.cancel.clear()
        self.q.put(("busy", True))
        self._apply_busy(True)
        self.pbar.set(0)
        self._autosave()
        def runner():
            try: fn()
            except Cancelled: self.rep.status("⛔ Đã hủy tác vụ.", "#ffcc00")
            except Exception as e:
                msg = str(e)
                self.rep.log(traceback.format_exc())
                hint = "  (Gợi ý: chạy pip install -U av faster-whisper)" if "metadata_errors" in msg else ""
                self.rep.status(f"❌ Lỗi {title}: {msg.splitlines()[0] if msg else type(e).__name__}{hint}", "red")
            finally:
                self.q.put(("busy", False))
        threading.Thread(target=runner, daemon=True).start()

    def _need_video(self):
        if not self.video_path or not self.info:
            messagebox.showwarning("Thiếu video", "Vui lòng chọn video gốc trước!")
            return False
        return True

    def start_transcribe(self):
        if not self._need_video(): return
        if not self.vars["api_key"].get().strip() and not messagebox.askyesno("Chưa có API Key", "Chưa nhập DeepSeek API Key nên sẽ chỉ nhận diện lời thoại gốc, không dịch.\nTiếp tục?"):
            return
        self._remember_key()
        cfg = self.make_cfg()
        def fn():
            pl = Pipeline(cfg, self.rep, self.cancel, sink=UIStreamSink(self))
            src, out, failed = pl.transcribe_and_translate()
            if out is None:
                self.q.put(("subs", src))
                self.rep.status("✅ Đã nhận diện xong (CHƯA dịch vì thiếu API Key).", "#ffcc00")
            else:
                self.q.put(("subs", out))
                msg = "✅ Đã tách sub & dịch xong! Hãy chỉnh lại lời trong ô bên phải rồi bấm Render."
                if failed: msg = f"⚠ Xong nhưng còn {len(failed)} dòng chưa dịch được (đang giữ bản gốc) - hãy sửa tay."
                self.rep.status(msg, "#00ff88" if not failed else "#ffcc00")
            self.rep.progress(1.0, "Hoàn tất 100%")
        self.run_task(fn, "tách sub/dịch")

    def start_translate_only(self):
        if not self._need_video(): return
        cues = self.get_cues()
        if not cues:
            messagebox.showwarning("Trống", "Ô phụ đề đang trống hoặc sai định dạng SRT.")
            return
        if not self.vars["api_key"].get().strip():
            messagebox.showwarning("Thiếu API Key", "Vui lòng nhập DeepSeek API Key để dịch.")
            return
        self._remember_key()
        cfg = self.make_cfg()
        def fn():
            pl = Pipeline(cfg, self.rep, self.cancel, sink=UIStreamSink(self))
            out, failed = pl.translate_only(normalize_cues(cues, cfg["info"]["duration"]))
            self.q.put(("subs", out))
            self.rep.status("✅ Đã dịch xong." if not failed else f"⚠ Còn {len(failed)} dòng chưa dịch được.", "#00ff88" if not failed else "#ffcc00")
            self.rep.progress(1.0, "Hoàn tất 100%")
        self.run_task(fn, "dịch")

    def start_render(self):
        if not self._need_video(): return
        cues = self.get_cues()
        if not cues:
            messagebox.showwarning("Phụ đề trống", "Nội dung SRT trống hoặc không đúng định dạng!")
            return
        errs, warns = validate_cues(cues, self.vars["target"].get(), self.info["duration"], float(self.vars["max_speed"].get()))
        hard = [e for e in errs if "trống" in e or "nằm ngoài" in e or "kết thúc" in e]
        if hard:
            messagebox.showerror("SRT có lỗi", "Cần sửa trước khi render:\n\n" + "\n".join(hard[:10]))
            return
        out_dir = self.vars["out_dir"].get().strip()
        if out_dir:
            try:
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                if not os.access(out_dir, os.W_OK):
                    raise PermissionError("Không có quyền ghi vào thư mục này")
            except Exception as e:
                messagebox.showerror("Thư mục xuất không dùng được", f"{out_dir}\n\n{e}")
                return
        self._remember_key()
        cfg = self.make_cfg()
        def fn():
            pl = Pipeline(cfg, self.rep, self.cancel, review_cb=lambda ana: self.sync_review_cb(cfg, ana))
            out, qa, new_cues = pl.dub_and_render(cues)
            self.q.put(("subs", new_cues))
            self.rep.status(f"🎉 Xuất video thành công: {out.name}", "#00ff88")
            self.q.put(("call", lambda: self._show_report(out, qa)))
        self.run_task(fn, "render")

    def _show_report(self, out, qa):
        win = ctk.CTkToplevel(self)
        win.title("Hoàn tất & báo cáo chất lượng")
        win.geometry("780x560")
        win.configure(fg_color=C["bg"])
        head = ctk.CTkFrame(win, fg_color=C["card"], corner_radius=12, border_width=1, border_color=C["border"])
        head.pack(fill="x", padx=14, pady=(14, 6))
        ctk.CTkLabel(head, text="🎉  Xuất video thành công", font=F(16, "bold"), text_color=C["ok"]).pack(anchor="w", padx=14, pady=(10, 0))
        ctk.CTkLabel(head, text=f"Đã lưu: {out}", wraplength=720, justify="left", font=F(12), text_color=C["text"]).pack(anchor="w", padx=14, pady=(2, 10))
        box = self._textbox(win, font=("Consolas", 12), corner_radius=10)
        box.pack(fill="both", expand=True, padx=14, pady=4)
        box.insert("0.0", qa)
        row = ctk.CTkFrame(win, fg_color="transparent")
        row.pack(pady=10)
        def open_folder():
            try:
                if IS_WIN: subprocess.Popen(["explorer", "/select,", str(out)])
                elif sys.platform == "darwin": subprocess.Popen(["open", "-R", str(out)])
                else: subprocess.Popen(["xdg-open", str(Path(out).parent)])
            except Exception: pass
        self._btn(row, "📂 Mở thư mục", "primary", width=140, command=open_folder).pack(side="left", padx=6)
        self._btn(row, "Đóng", "neutral", width=100, command=win.destroy).pack(side="left", padx=6)
        win.after(200, win.lift)

    def start_batch(self):
        paths = filedialog.askopenfilenames(filetypes=[("Video", "*.mp4 *.mkv *.mov *.avi *.webm *.flv *.ts")])
        if not paths: return
        if not self.vars["api_key"].get().strip():
            messagebox.showwarning("Thiếu API Key", "Chế độ hàng loạt cần DeepSeek API Key để tự dịch.")
            return
        if not messagebox.askyesno("Xử lý hàng loạt", f"Sẽ tự động xử lý {len(paths)} video với cài đặt hiện tại. Tiếp tục?"): return
        self._remember_key()
        base = self.make_cfg(video_path="x", info={"width": 0}, work=Path("x"))
        paths = list(paths)
        def fn():
            n, ok, bad = len(paths), [], []
            for i, p in enumerate(paths):
                check_cancel(self.cancel)
                rep = ScaledReporter(self.rep, i / n, (i + 1) / n, f"[{i + 1}/{n}] ")
                try:
                    info = probe_video(p)
                    cfg = dict(base, video=p, info=info, work=work_dir_for(p), out_name="")
                    pl = Pipeline(cfg, rep, self.cancel)
                    _src, out, failed = pl.transcribe_and_translate()
                    if out is None: raise RuntimeError("Thiếu API Key")
                    path_out, qa, _ = pl.dub_and_render(out)
                    ok.append(path_out.name)
                    rep.log(f"✅ Xong: {path_out.name}" + (f" (còn {len(failed)} dòng chưa dịch)" if failed else ""))
                except Cancelled: raise
                except Exception as e:
                    bad.append((os.path.basename(p), str(e).splitlines()[0] if str(e) else type(e).__name__))
                    rep.log(f"❌ Lỗi {os.path.basename(p)}: {e}")
            self.rep.progress(1.0, "Hoàn tất hàng loạt")
            self.rep.status(f"📦 Hàng loạt xong: {len(ok)} thành công, {len(bad)} lỗi.", "#00ff88" if not bad else "#ffcc00")
        self.run_task(fn, "hàng loạt")

    def on_close(self):
        if self.busy and not messagebox.askyesno("Đang xử lý", "Tác vụ đang chạy. Thoát và hủy nó?"): return
        self.cancel.set()
        self._close_sync_window()
        self._autosave()
        try:
            if self.cap is not None: self.cap.release()
        except Exception: pass
        self.destroy()

def main():
    app = VideoReupApp()
    app.mainloop()

if __name__ == "__main__":
    main()

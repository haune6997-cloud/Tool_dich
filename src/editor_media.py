# -*- coding: utf-8 -*-
"""
editor_media.py - Phát & xem trước cho Audio Editor.

  PreviewAudio : phát bản trộn nghe thử từ BỘ ĐỆM RAM (PreviewMix) qua QAudioSink kiểu đẩy dữ liệu.
                 Sửa clip khi đang phát -> chỉ vá vùng thay đổi trong bộ đệm, không đổi nguồn, không nhảy âm.
                 Có tốc độ phát x (WSOLA giữ cao độ) để nghe giống bản xuất.
  Transport    : đồng hồ chung (âm thanh làm chuẩn, video bám theo).
  Preview      : khung xem mô phỏng đúng thứ tự filter của bản xuất: vùng che (làm mờ) -> lật -> zoom -> phụ đề
                 (kích thước/viền/hộp nền theo công thức ASS của engine) -> tăng tốc.
"""
import time
import bisect

import numpy as np
from PySide6.QtCore import Qt, QTimer, QUrl, Signal, QObject, QSizeF
from PySide6.QtGui import (QColor, QPen, QBrush, QPainter, QFont, QPixmap, QImage, QTransform, QPainterPath,
                           QFontMetricsF)
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput, QAudioSink, QAudioFormat, QMediaDevices
from PySide6.QtMultimediaWidgets import QGraphicsVideoItem
from PySide6.QtWidgets import (QGraphicsView, QGraphicsScene, QGraphicsRectItem, QGraphicsPixmapItem,
                               QGraphicsPathItem)

import editor_core as K

E = K.E
SR = K.SR
try:
    import cv2
except Exception:               # không có OpenCV -> bỏ qua làm mờ vùng che / khung hình dự phòng
    cv2 = None

ASS_EM = 0.91                   # hiệu chỉnh bằng đo thực tế với libass (sai lệch độ rộng chữ ~1%)


# ============================================================ PHÁT ÂM THANH TỪ BỘ ĐỆM RAM
class PreviewAudio(QObject):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.mix, self.st = None, None
        self.rate, self.vol = 1.0, 0.9
        self.sink, self.io, self.fmt = None, None, None
        self.active, self.t0, self.available = False, 0.0, False
        try:
            self.dev = QMediaDevices.defaultAudioOutput()
            self._init_format()
        except Exception:
            self.available = False
        self.timer = QTimer(self)
        self.timer.setInterval(15)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self._pump)

    def _init_format(self):
        if self.dev.isNull():
            return
        SF = QAudioFormat.SampleFormat
        cands = []
        for sr in (48000, 44100):
            f = QAudioFormat()
            f.setSampleRate(sr)
            f.setChannelCount(1)
            f.setSampleFormat(SF.Int16)
            cands.append(f)
        cands.append(self.dev.preferredFormat())
        for f in cands:
            if f.sampleFormat() in (SF.Int16, SF.Float) and self.dev.isFormatSupported(f):
                self.fmt = f
                break
        self.available = self.fmt is not None

    def set_source(self, mix):
        self.mix = mix
        self.st = K.Stretcher(mix)

    def set_volume(self, v):
        self.vol = float(v)
        if self.sink is not None:
            self.sink.setVolume(self.vol)

    def set_rate(self, r):
        r = float(r)
        if abs(r - self.rate) < 1e-4:
            return
        pos = self.position() if self.active else self.t0
        self.rate = r
        if self.active:
            self.start(pos)

    # ---- điều khiển
    def start(self, t):
        if not self.available or self.mix is None:
            return False
        self._stop_sink()
        self.t0 = float(t)
        self.st.reset(int(self.t0 * SR), self.rate)
        self.sink = QAudioSink(self.dev, self.fmt, self)
        self.sink.setVolume(self.vol)
        self.sink.setBufferSize(int(self.fmt.sampleRate() * self.fmt.bytesPerFrame() * 0.2))
        self.io = self.sink.start()
        self.active = True
        self.timer.start()
        self._pump()
        return True

    def pause(self):
        if self.active:
            self.t0 = self.position()
            self._stop_sink()

    def _stop_sink(self):
        self.timer.stop()
        self.active = False
        if self.sink is not None:
            try:
                self.sink.stop()
            except Exception:
                E.swallow("L117")
            self.sink.deleteLater()
        self.sink, self.io = None, None

    def position(self):
        if self.active and self.sink is not None:
            return self.t0 + self.sink.processedUSecs() / 1e6 * self.rate
        return self.t0

    # ---- đẩy dữ liệu
    def _pump(self):
        if not self.active or self.sink is None or self.io is None:
            return
        ratio = self.fmt.sampleRate() / SR
        frames = self.sink.bytesFree() // max(1, self.fmt.bytesPerFrame())
        n24 = int(frames / ratio)
        if n24 < 256 or self.st.nom > self.mix.n + 4096:
            return
        data = self.chunk(n24)
        self.io.write(data)

    def chunk(self, n24):
        """Lấy n24 mẫu 24kHz từ bộ đệm (đã đổi tốc độ), đổi về định dạng thiết bị -> bytes."""
        x = self.st.pull(n24)
        ratio = self.fmt.sampleRate() / SR
        if abs(ratio - 1.0) > 1e-6:
            m = int(n24 * ratio)
            x = np.interp(np.arange(m) / ratio, np.arange(n24), x).astype(np.float32)
        ch = self.fmt.channelCount()
        if self.fmt.sampleFormat() == QAudioFormat.SampleFormat.Int16:
            y = (np.clip(x, -1, 1) * 32767).astype("<i2")
        else:
            y = x.astype("<f4")
        if ch > 1:
            y = np.repeat(y[:, None], ch, axis=1)
        return y.tobytes()


# ============================================================ TRANSPORT
class Transport(QObject):
    tick = Signal(float)
    state = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pa = PreviewAudio(self)
        self.video, self.vout = QMediaPlayer(self), QAudioOutput(self)
        self.vout.setVolume(0.0)                      # tiếng gốc của video luôn tắt: nghe qua bản trộn
        self.video.setAudioOutput(self.vout)
        self.duration, self.t, self.playing, self.rate = 0.0, 0.0, False, 1.0
        self.stop_at = None
        self._last = time.monotonic()
        self.timer = QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self._tick)
        self.timer.start()

    @property
    def audio_clock(self):
        return self.pa.active

    def load_video(self, path, duration):
        self.duration = duration
        self.video.setSource(QUrl.fromLocalFile(str(path)))

    def set_mix(self, mix):
        self.pa.set_source(mix)
        if self.playing and self.pa.available and not self.pa.active:
            self.pa.start(self.t)                     # bản nghe thử đến sau khi đã bấm phát

    def volume(self, v):
        self.pa.set_volume(v)

    def set_rate(self, r):
        self.rate = float(r)
        self.video.setPlaybackRate(self.rate)
        self.pa.set_rate(self.rate)

    def play(self, stop_at=None):
        if self.t >= self.duration - 0.05:
            self.seek(0.0)
        self.stop_at = stop_at
        self.video.setPosition(int(self.t * 1000))
        self.video.play()
        self.pa.start(self.t)
        self._last = time.monotonic()
        self.playing = True
        self.state.emit(True)

    def pause(self):
        self.pa.pause()
        self.video.pause()
        self.playing = False
        self.stop_at = None
        self.state.emit(False)

    def toggle(self):
        self.pause() if self.playing else self.play()

    def seek(self, t):
        self.t = float(max(0.0, min(self.duration, t)))
        self.video.setPosition(int(self.t * 1000))
        if self.playing:
            self.pa.start(self.t)
        else:
            self.pa.t0 = self.t
        self.tick.emit(self.t)

    def _tick(self):
        now = time.monotonic()
        dt, self._last = now - self._last, now
        if not self.playing:
            return
        t = self.pa.position() if self.pa.active else self.t + dt * self.rate
        if t >= self.duration:
            self.t = self.duration
            self.pause()
            self.tick.emit(self.t)
            return
        self.t = t
        if abs(self.video.position() / 1000.0 - t) > 0.25:
            self.video.setPosition(int(t * 1000))
        if self.stop_at is not None and t >= self.stop_at:
            self.pause()
        self.tick.emit(self.t)

    def shutdown(self):
        self.timer.stop()
        self.pa.pause()
        self.video.stop()


# ============================================================ PREVIEW
def qimage_to_rgb(img):
    img = img.convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    arr = np.frombuffer(img.constBits(), np.uint8, count=bpl * h).reshape(h, bpl)[:, :w * 3].reshape(h, w, 3)
    return arr, img                                   # giữ img sống đến khi dùng xong arr


class Preview(QGraphicsView):
    def __init__(self, transport):
        super().__init__()
        self.tr = transport
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QBrush(QColor("#05070a")))
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.W, self.H = 1280, 720
        self.cfg, self.subs, self.starts = {}, [], []
        # clip (khung hình, không biến đổi) -> world (lật/zoom) -> [khung dự phòng, video, vùng che]
        self.clip = QGraphicsRectItem()
        self.clip.setPen(QPen(Qt.NoPen))
        self.clip.setFlag(QGraphicsRectItem.ItemClipsChildrenToShape, True)
        self.world = QGraphicsRectItem(self.clip)
        self.world.setPen(QPen(Qt.NoPen))
        self.fb_item = QGraphicsPixmapItem(self.world)
        self.vitem = QGraphicsVideoItem(self.world)
        self.scene().addItem(self.clip)
        self.zone_items = []
        self.sub_box = QGraphicsRectItem()
        self.sub_bg, self.sub_fg = QGraphicsPathItem(), QGraphicsPathItem()
        self.sub_box.setZValue(10)
        self.sub_bg.setZValue(11)
        self.sub_fg.setZValue(12)
        for it in (self.sub_box, self.sub_bg, self.sub_fg):
            self.scene().addItem(it)
        transport.video.setVideoOutput(self.vitem)
        transport.video.errorOccurred.connect(self._video_error)
        self.vitem.videoSink().videoFrameChanged.connect(self._on_frame)
        self.cap, self.fallback, self._last_fb, self._last_zone = None, False, 0.0, 0.0
        self._got_frame, self._t_load, self._cur_text = False, time.monotonic(), None

    # ---- nạp video
    def set_video(self, cfg):
        self.cfg = cfg
        info = cfg["info"]
        self.W, self.H = int(info["width"]), int(info["height"])
        W, H = self.W, self.H
        for it in (self.clip, self.world):
            it.setRect(0, 0, W, H)
        self.vitem.setSize(QSizeF(W, H))
        self.scene().setSceneRect(0, 0, W, H)
        tr = QTransform()
        zoom = float(cfg.get("zoom", 1.0))
        zoom = zoom if zoom > 1.01 else 1.0
        tr.translate(W / 2, H / 2)
        tr.scale((-1 if cfg.get("flip") else 1) * zoom, zoom)       # đúng thứ tự bản xuất: lật rồi zoom
        tr.translate(-W / 2, -H / 2)
        self.world.setTransform(tr)
        for it in self.zone_items:
            self.scene().removeItem(it)
        self.zone_items = []
        if cv2 is not None:
            for z in cfg.get("zones", []):
                if z.get("enabled"):
                    it = QGraphicsPixmapItem(self.world)
                    it.setZValue(5)
                    self.zone_items.append((it, z))
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
        try:
            self.cap = cv2.VideoCapture(str(cfg["video"])) if cv2 is not None else None
        except Exception:
            self.cap = None
        self._got_frame, self._t_load, self._cur_text = False, time.monotonic(), None
        self._grab(0.0)

    def set_subs(self, subs):
        self.subs = sorted(subs, key=lambda s: s.start)
        self.starts = [s.start for s in self.subs]
        self._cur_text = None

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.scene().sceneRect().width() > 0:
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)

    # ---- khung hình / vùng che
    def _on_frame(self, frame):
        self._got_frame = True
        if not self.zone_items:
            return
        now = time.monotonic()
        if now - self._last_zone < 0.08:               # tối đa ~12 khung/giây cho phần làm mờ
            return
        self._last_zone = now
        img = frame.toImage()
        if img.isNull():
            return
        arr, _keep = qimage_to_rgb(img)
        self._blur_zones(arr)

    def _video_error(self, *a):
        self.fallback = True

    def _grab(self, t):
        if self.cap is None or abs(t - getattr(self, "_grab_t", -9.0)) < 0.03:
            return                                      # cùng một khung hình: không seek lại (seek OpenCV rất tốn)
        self._grab_t = t
        self.cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, fr = self.cap.read()
        if ok:
            fr = np.ascontiguousarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            h, w, _ = fr.shape
            self.fb_item.setPixmap(QPixmap.fromImage(QImage(fr.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()))
            self._blur_zones(fr)

    def _blur_zones(self, arr):
        """Mô phỏng `crop + gblur + overlay` của build_video_filter (làm mờ ở độ phân giải thấp rồi phóng lại)."""
        H, W = arr.shape[:2]
        sx, sy = W / self.W, H / self.H
        sigma0 = max(2.0, float(self.cfg.get("blur_power", 20)) * max(0.4, self.H / 1080.0))
        for it, z in self.zone_items:
            bx, by, bw, bh = E.zone_px(z, self.W, self.H)
            crop = arr[int(by * sy): int((by + bh) * sy), int(bx * sx): int((bx + bw) * sx)]
            if crop.size == 0:
                continue
            d = 4 if min(crop.shape[:2]) >= 32 else 1
            small = cv2.resize(crop, (max(1, crop.shape[1] // d), max(1, crop.shape[0] // d)),
                               interpolation=cv2.INTER_AREA) if d > 1 else crop
            small = cv2.GaussianBlur(small, (0, 0), max(0.5, sigma0 * sx / d))
            out = np.ascontiguousarray(cv2.resize(small, (bw, bh), interpolation=cv2.INTER_LINEAR))
            it.setPixmap(QPixmap.fromImage(QImage(out.data, bw, bh, 3 * bw, QImage.Format.Format_RGB888).copy()))
            it.setPos(bx, by)

    # ---- phụ đề (công thức ASS của engine.build_ass)
    def update_time(self, t):
        if not self._got_frame and not self.fallback and time.monotonic() - self._t_load > 2.5:
            self.fallback = True          # backend video của Qt không giải mã được -> dùng OpenCV hiển thị khung hình
        if self.fallback and (not self.tr.playing or time.monotonic() - self._last_fb > 0.2):
            self._last_fb = time.monotonic()
            self._grab(t)
        text = ""
        i = bisect.bisect_right(self.starts, t) - 1
        for s in self.subs[max(0, i - 3): i + 1][::-1]:
            if s.start <= t < s.end:
                text = s.text
                break
        if text != self._cur_text:
            self._cur_text = text
            self._draw_sub(text)

    @staticmethod
    def _wrap_balanced(text, fm, maxw):
        """Mô phỏng WrapStyle 0 của libass: xuống dòng rồi CÂN BẰNG độ dài các dòng (dòng trên hơi dài hơn)."""
        words = text.split()
        if not words:
            return [""]

        def greedy(width):
            lines, cur = [], ""
            for w in words:
                if cur and fm.horizontalAdvance(cur + " " + w) > width:
                    lines.append(cur)
                    cur = w
                else:
                    cur = (cur + " " + w).strip()
            lines.append(cur)
            return lines
        base = greedy(maxw)
        if len(base) == 1:
            return base
        lo, hi = max(fm.horizontalAdvance(w) for w in words), maxw
        for _ in range(14):                              # độ rộng nhỏ nhất mà vẫn chỉ cần ngần ấy dòng
            mid = (lo + hi) / 2
            if len(greedy(mid)) <= len(base):
                hi = mid
            else:
                lo = mid
        return greedy(hi)

    def _draw_sub(self, text):
        cfg, W, H = self.cfg, self.W, self.H
        for it in (self.sub_box, self.sub_bg, self.sub_fg):
            it.setVisible(bool(text) and bool(cfg.get("sub_burn", True)))
        if not text or not cfg.get("sub_burn", True):
            return
        scale = H / 1080.0
        fsize = max(10, int(H * float(cfg.get("sub_size", 4.5)) / 100.0))
        outline = max(1, int(round(float(cfg.get("sub_outline", 2)) * scale * 1.5)))
        font = QFont(cfg.get("sub_font", "Arial"))
        font.setPixelSize(max(6, int(fsize * ASS_EM)))
        font.setBold(True)
        fm = QFontMetricsF(font)
        lines = self._wrap_balanced(text, fm, W * 0.90)
        lh = fm.height()
        block_h = lh * len(lines)
        anchor = E.sub_anchor(cfg, W, H)
        if anchor:
            cx, top = anchor[0], anchor[1] - block_h / 2
        else:
            cx, top = W / 2.0, H - int(H * 0.06) - block_h
        path = QPainterPath()
        for i, ln in enumerate(lines):
            path.addText(cx - fm.horizontalAdvance(ln) / 2.0, top + i * lh + fm.ascent(), font, ln)
        box = bool(cfg.get("sub_box"))
        self.sub_box.setVisible(box)
        if box:
            pad = max(4, int(10 * scale))
            self.sub_box.setRect(path.boundingRect().adjusted(-pad, -pad, pad, pad))
            self.sub_box.setBrush(QBrush(QColor(0, 0, 0, 143)))
            self.sub_box.setPen(QPen(Qt.NoPen))
            self.sub_bg.setVisible(False)
        else:
            self.sub_bg.setPath(path)
            self.sub_bg.setPen(QPen(QColor(0, 0, 0), outline * 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            self.sub_bg.setBrush(QBrush(QColor(0, 0, 0)))
        self.sub_fg.setPath(path)
        self.sub_fg.setPen(QPen(Qt.NoPen))
        self.sub_fg.setBrush(QBrush(QColor(cfg.get("sub_color", "#FFE600"))))

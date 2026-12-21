# -*- coding: utf-8 -*-
"""
editor_timeline.py - Timeline nhiều track của Audio Editor (đã ảo hóa cho dự án lớn).

  * Chỉ tạo QGraphicsItem cho các clip trong vùng nhìn thấy ± 1 màn hình (cuộn thì nạp tiếp, có độ trễ để không giật).
  * Khi trong màn hình có quá nhiều clip (zoom xa) -> chế độ TỔNG QUAN: một item duy nhất vẽ hàng nghìn khối bằng numpy.
  * Chọn clip lưu theo ID (không phụ thuộc item còn tồn tại) -> Ctrl+A, kéo nhóm vẫn đúng với clip ngoài màn hình.
  * Dạng sóng giọng được nạp ở luồng nền, không bao giờ chặn lúc vẽ.
"""
import bisect

import numpy as np
from PySide6.QtCore import Qt, QRectF, QPointF, QLineF, QObject, QRunnable, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QPen, QBrush, QPainter, QFont, QPolygonF, QFontMetrics
from PySide6.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsItem, QWidget

import editor_core as K

E = K.E

C = dict(bg="#0b0d12", panel="#11141b", card="#181c26", card2="#1f2430", field="#0e1117", border="#2a3041",
         accent="#5b8cff", ok="#22b865", danger="#e5484d", warn="#e08a1e", text="#e8ebf4", muted="#8d96ab",
         cyan="#2fd4ee", voice="#2f6fed", sub="#8a5cf6", wave="#9fc0ff")

# bố cục track (toạ độ scene, px)
RULER_H = 26
V_Y, V_H = 30, 44
O_Y, O_H = 78, 40
LANE_H = 43                  # chiều cao một làn giọng
LANES = K.LANES
A_Y, A_H = 122, LANE_H * LANES
S_Y, S_H = A_Y + A_H + 4, 36
TL_H = S_Y + S_H + 8
EDGE = 7
OVERVIEW_MAX = 500          # quá số clip này trong MÀN HÌNH -> chuyển sang chế độ tổng quan
MIN_PPS, MAX_PPS = 0.05, 1200.0


def fmt_t(t, ms=True):
    t = max(0.0, float(t))
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:06.3f}" if ms else f"{int(m):02d}:{int(s):02d}"


# ============================================================ NẠP DẠNG SÓNG Ở LUỒNG NỀN
class _PeakTask(QRunnable):
    def __init__(self, pool, proj, src):
        super().__init__()
        self.pool, self.proj, self.src = pool, proj, src

    def run(self):
        try:
            self.proj.peaks(self.src, block=True)
        except Exception:
            E.swallow("L52")
        self.pool.done.emit(self.src)


class PeakPool(QObject):
    done = Signal(str)

    def __init__(self, tl):
        super().__init__(tl)
        self.tl, self.pending = tl, set()
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(lambda: tl.viewport().update())
        self.done.connect(self._on_done)

    def request(self, proj, src):
        if src and src not in self.pending:
            self.pending.add(src)
            self.pool.start(_PeakTask(self, proj, src))

    def _on_done(self, src):
        self.pending.discard(src)
        if not self._timer.isActive():
            self._timer.start(120)          # gom nhiều kết quả thành một lần vẽ lại


# ============================================================ CÁC ITEM TĨNH
class TrackLabels(QWidget):
    ROWS = ((V_Y, V_H, "🎞 Video"), (O_Y, O_H, "🔊 Âm thanh gốc"), (A_Y, A_H, "🗣 Giọng đọc\n(làn 1 · làn 2)"), (S_Y, S_H, "💬 Phụ đề"))

    def __init__(self):
        super().__init__()
        self.setFixedSize(104, TL_H)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(C["panel"]))
        p.setPen(QColor(C["muted"]))
        p.setFont(QFont("Segoe UI", 8))
        for y, h, t in self.ROWS:
            p.fillRect(2, y, 98, h, QColor(C["card"]))
            p.drawText(QRectF(8, y, 92, h), Qt.AlignVCenter | Qt.AlignLeft, t)


class RulerItem(QGraphicsItem):
    def __init__(self, tl):
        super().__init__()
        self.tl = tl
        self.setZValue(50)
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)   # bắt buộc để exposedRect đúng (chỉ vẽ phần nhìn thấy)

    def boundingRect(self):
        return QRectF(0, 0, self.tl.width_px(), RULER_H)

    def paint(self, p, opt, w=None):
        r, pps = opt.exposedRect, self.tl.pps
        p.fillRect(r, QColor(C["card"]))
        step = next((s for s in (0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800) if s * pps >= 70), 1800)
        p.setPen(QColor(C["muted"]))
        p.setFont(QFont("Segoe UI", 8))
        t = int(max(0, r.left() / pps) / step) * step
        while t * pps <= r.right() + 80:
            x = t * pps
            p.drawLine(QLineF(x, RULER_H - 9, x, RULER_H))
            p.drawText(QPointF(x + 3, 12), fmt_t(t, ms=False) if step >= 1 else f"{t:.1f}s")
            if step * pps > 120:
                for k in range(1, 5):
                    xx = x + k * step * pps / 5
                    p.drawLine(QLineF(xx, RULER_H - 4, xx, RULER_H))
            t = round(t + step, 6)

    def mousePressEvent(self, e):
        self.tl.seek_x(e.scenePos().x())
        e.accept()

    def mouseMoveEvent(self, e):
        self.tl.seek_x(e.scenePos().x())


class VideoTrackItem(QGraphicsItem):
    def __init__(self, tl):
        super().__init__()
        self.tl = tl
        self.thumbs = []                              # [(t, QPixmap)] theo thời gian
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)   # bắt buộc để exposedRect đúng (chỉ vẽ phần nhìn thấy)
        self.setZValue(1)

    def boundingRect(self):
        return QRectF(0, V_Y, self.tl.width_px(), V_H)

    def paint(self, p, opt, w=None):
        pps, r = self.tl.pps, opt.exposedRect
        dur_px = self.tl.proj.duration * pps if self.tl.proj else 0
        p.fillRect(QRectF(0, V_Y, dur_px, V_H), QColor("#1b2233"))
        if not self.thumbs or dur_px <= 0:
            return
        th = V_H - 4
        tw = max(20, int(th * self.thumbs[0][1].width() / max(1, self.thumbs[0][1].height())))
        ts = [t for t, _ in self.thumbs]
        x = int(max(0, r.left()) // tw) * tw
        while x < min(r.right(), dur_px):
            i = min(len(ts) - 1, max(0, bisect.bisect_left(ts, (x + tw / 2) / pps)))
            pm = self.thumbs[i][1]
            frac = min(1.0, (dur_px - x) / tw)
            p.drawPixmap(QRectF(x, V_Y + 2, tw * frac, th), pm, QRectF(0, 0, pm.width() * frac, pm.height()))
            x += tw


class OrigWaveItem(QGraphicsItem):
    def __init__(self, tl):
        super().__init__()
        self.tl = tl
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)   # bắt buộc để exposedRect đúng (chỉ vẽ phần nhìn thấy)
        self.setZValue(1)

    def boundingRect(self):
        return QRectF(0, O_Y, self.tl.width_px(), O_H)

    def paint(self, p, opt, w=None):
        tl = self.tl
        dur_px = tl.proj.duration * tl.pps if tl.proj else 0
        p.fillRect(QRectF(0, O_Y, dur_px, O_H), QColor("#16202a"))
        pk = tl.proj.orig_peaks if tl.proj else None
        if pk is None or pk.size < 2:
            p.setPen(QColor(C["muted"]))
            p.drawText(QRectF(8, O_Y, 300, O_H), Qt.AlignVCenter, "Đang đọc dạng sóng âm thanh gốc…" if tl.proj else "")
            return
        r = opt.exposedRect
        x0, x1 = int(max(0, r.left())), int(min(r.right(), dur_px)) + 1
        if x1 <= x0:
            return
        cols = np.arange(x0, x1 + 1)
        idx = np.clip((cols / tl.pps * K.ORIG_PPS).astype(np.int64), 0, pk.size - 1)
        vals = np.maximum.reduceat(np.append(pk, 0.0), idx)[:-1]
        mid, half = O_Y + O_H / 2, O_H / 2 - 3
        mx = max(0.15, float(pk.max()))
        p.setPen(QPen(QColor("#4a7d9c"), 1))
        for x, v in zip(cols[:-1], vals):
            h = min(1.0, float(v) / mx) * half
            p.drawLine(QLineF(x, mid - h, x, mid + h))


class PlayheadItem(QGraphicsItem):
    def __init__(self, tl):
        super().__init__()
        self.tl = tl
        self.setZValue(100)
        self.setAcceptedMouseButtons(Qt.NoButton)

    def boundingRect(self):
        return QRectF(-8, 0, 16, TL_H)

    def paint(self, p, opt, w=None):
        p.setPen(QPen(QColor("#ff4d4f"), 2))
        p.drawLine(QLineF(0, 8, 0, TL_H))
        p.setBrush(QColor("#ff4d4f"))
        p.setPen(Qt.NoPen)
        p.drawPolygon(QPolygonF([QPointF(-7, 0), QPointF(7, 0), QPointF(0, 11)]))


class OverviewItem(QGraphicsItem):
    """Chế độ tổng quan: vẽ mọi clip trong vùng lộ ra bằng numpy (không tạo item riêng)."""
    def __init__(self, tl):
        super().__init__()
        self.tl = tl
        self.setZValue(8)
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)   # bắt buộc để exposedRect đúng (chỉ vẽ phần nhìn thấy)
        self.setAcceptedMouseButtons(Qt.NoButton)

    def boundingRect(self):
        return QRectF(0, A_Y, self.tl.width_px(), S_Y + S_H - A_Y)

    def paint(self, p, opt, w=None):
        tl, ex, pps = self.tl, opt.exposedRect, self.tl.pps
        t0, t1 = ex.left() / pps, ex.right() / pps
        sel_v, sel_s = tl.sel_v, tl.sel_s
        for kind, (st, en, ids, y, h, col) in (("v", (tl._vs, tl._ve, tl._vid, A_Y + 2, LANE_H - 4, C["voice"])),
                                               ("s", (tl._ss, tl._se, tl._sid, S_Y + 3, S_H - 6, C["sub"]))):
            if st.size == 0:
                continue
            idx = np.nonzero((en >= t0) & (st <= t1))[0]
            sel = sel_v if kind == "v" else sel_s
            c, cs = QColor(col), QColor("#ffffff")
            for i in idx:
                x = st[i] * pps
                yy = y + (int(tl._vt[i]) * LANE_H if kind == "v" else 0)
                p.fillRect(QRectF(x, yy, max(1.0, (en[i] - st[i]) * pps - 0.5), h), cs if ids[i] in sel else c)
        p.setPen(QColor(C["muted"]))
        p.setFont(QFont("Segoe UI", 8))
        p.drawText(QPointF(max(ex.left(), 0) + 8, A_Y - 6), "Tổng quan — bấm đúp để phóng to và chỉnh từng câu")


# ============================================================ CLIP
class ClipItem(QGraphicsItem):
    """kind='v': clip giọng; kind='s': clip phụ đề."""
    def __init__(self, tl, model, kind):
        super().__init__()
        self.tl, self.m, self.kind = tl, model, kind
        self.num, self.bad, self.drag, self.moved = 0, False, None, False
        self.setFlag(QGraphicsItem.ItemIsSelectable, True)
        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)   # bắt buộc để exposedRect đúng (chỉ vẽ phần nhìn thấy)
        self.setZValue(10)
        self.lane = int(getattr(model, "track", 0)) if kind == "v" else 0
        self.h = (LANE_H - 4) if kind == "v" else (S_H - 6)
        self.t0, self.t1 = (model.start, model.end)
        self._geo()

    @property
    def y0(self):
        return (A_Y + 2 + self.lane * LANE_H) if self.kind == "v" else (S_Y + 3)

    def _geo(self):
        self.setPos(self.t0 * self.tl.pps, self.y0)

    def set_times(self, t0, t1):
        self.prepareGeometryChange()
        self.t0, self.t1 = t0, t1
        self._geo()
        self.update()

    def boundingRect(self):
        return QRectF(0, 0, max(3.0, (self.t1 - self.t0) * self.tl.pps), self.h)

    # ---------- vẽ
    def paint(self, p, opt, w=None):
        r, m, sel = self.boundingRect(), self.m, self.isSelected()
        base = (QColor("#4a5163") if m.muted else QColor(C["voice"])) if self.kind == "v" else QColor(C["sub"])
        p.fillRect(r, base.darker(190))
        if self.kind == "v":
            self._pads(p, r)
            if m.src:
                self._wave(p, r, opt.exposedRect)
            if m.dirty:
                p.fillRect(QRectF(0, 0, r.width(), 4), QColor(C["warn"]))
            if self.bad:
                p.fillRect(QRectF(0, r.height() - 4, r.width(), 4), QColor(C["danger"]))
        p.setPen(QPen(QColor("#ffffff") if sel else base.lighter(135), 2 if sel else 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(r.adjusted(0.5, 0.5, -0.5, -0.5))
        if r.width() > 26:
            p.setPen(QColor("#ffffff"))
            p.setFont(QFont("Segoe UI", 8, QFont.Bold))
            text = m.text if self.kind == "s" else E.strip_voice_tag(m.text)[1]
            head = f"{self.num} · " if self.kind == "v" else ""
            extra = f"  {m.speed:.2f}x" if self.kind == "v" and abs(m.speed - 1) > 0.01 else ""
            fm = QFontMetrics(p.font())
            p.drawText(QRectF(5, 2, r.width() - 8, 14), Qt.AlignLeft | Qt.AlignVCenter,
                       fm.elidedText(head + text + extra, Qt.ElideRight, int(r.width() - 10)))
        if sel and r.width() > 16:
            p.fillRect(QRectF(0, 0, 3, r.height()), QColor("#ffffff"))
            p.fillRect(QRectF(r.width() - 3, 0, 3, r.height()), QColor("#ffffff"))

    def _pads(self, p, r):
        m, pps = self.m, self.tl.pps
        if m.pad_before > 0:
            p.fillRect(QRectF(0, 0, m.pad_before * pps, r.height()), QColor(0, 0, 0, 90))
        if m.pad_after > 0:
            w = m.pad_after * pps
            p.fillRect(QRectF(r.width() - w, 0, w, r.height()), QColor(0, 0, 0, 90))

    def _wave(self, p, r, ex):
        m, pps, tl = self.m, self.tl.pps, self.tl
        pk = tl.proj.peaks(m.src, block=False)
        mid = 14 + (r.height() - 14) / 2
        if pk is None:                                  # chưa có: nạp nền, tạm vẽ đường giữa
            tl.peaks.request(tl.proj, m.src)
            p.setPen(QPen(QColor(C["wave"]).darker(180), 1))
            p.drawLine(QLineF(m.pad_before * pps, mid, r.width() - m.pad_after * pps, mid))
            return
        x0, x1 = int(max(0, ex.left())), int(min(r.width(), ex.right())) + 1
        if x1 <= x0 or pk.size < 2:
            return
        cols = np.arange(x0, x1 + 1)
        tt = cols / pps - m.pad_before
        si = (m.src_in + tt * max(0.05, m.speed)) / K.BIN
        ok = (tt >= 0) & (si < m.src_out / K.BIN)
        idx = np.clip(si.astype(np.int64), 0, pk.size - 1)
        vals = np.maximum.reduceat(np.append(pk, 0.0), idx)[:-1]
        half = (r.height() - 14) / 2 - 3
        mx = max(0.2, float(pk.max()))
        p.setPen(QPen(QColor(C["wave"]) if not m.muted else QColor("#8d96ab"), 1))
        for x, v, k in zip(cols[:-1], vals, ok[:-1]):
            if k:
                h = max(0.5, min(1.0, float(v) / mx) * half)
                p.drawLine(QLineF(x, mid - h, x, mid + h))

    # ---------- chuột
    def hoverMoveEvent(self, e):
        x, w = e.pos().x(), self.boundingRect().width()
        self.setCursor(Qt.SizeHorCursor if (x <= EDGE or x >= w - EDGE) else Qt.OpenHandCursor)

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return super().mousePressEvent(e)
        if not (e.modifiers() & Qt.ControlModifier) and not self.isSelected():
            self.tl.drop_offscreen_selection()
        super().mousePressEvent(e)
        x, w = e.pos().x(), self.boundingRect().width()
        mode = "l" if x <= EDGE else "r" if x >= w - EDGE else "move"
        if self.kind == "v" and (e.modifiers() & Qt.AltModifier) and mode in ("l", "r"):
            mode = "s" + mode
        items = [i for i in self.tl.selected_items() if i.kind == self.kind] if mode == "move" else [self]
        if self not in items:
            items = [self]
        self.drag = dict(mode=mode, sx=e.scenePos().x(), sy=e.scenePos().y(), origs={i: (i.t0, i.t1) for i in items},
                         lanes={i: i.lane for i in items})
        self.tl.begin_drag(items)
        self.moved = False
        e.accept()

    def mouseMoveEvent(self, e):
        d = self.drag
        if not d:
            return
        tl, mode = self.tl, d["mode"]
        dt = (e.scenePos().x() - d["sx"]) / tl.pps
        if abs(dt) * tl.pps < 2 and abs(e.scenePos().y() - d["sy"]) < 3 and not self.moved:
            return                                       # chưa kéo đủ xa (cả ngang lẫn dọc): coi là bấm
        self.moved = True
        a, b = d["origs"][self]
        if mode == "move":
            ns = tl.snap(a + dt, (0.0, b - a))
            dt = max(ns - a, -min(o[0] for o in d["origs"].values()))
            dl = 0
            if self.kind == "v":                         # kéo lên/xuống để đổi làn giọng
                dl = int(round((e.scenePos().y() - d["sy"]) / LANE_H))
            for it, (x, y) in d["origs"].items():
                if self.kind == "v":
                    it.lane = int(max(0, min(LANES - 1, d["lanes"][it] + dl)))
                it.set_times(x + dt, y + dt)
        elif mode.endswith("l"):
            self.set_times(max(0.0, min(tl.snap(a + dt, (0.0,)), b - 0.05)), b)
        else:
            self.set_times(a, max(tl.snap(b + dt, (0.0,)), a + 0.05))
        tl.drag_info(self)

    def mouseReleaseEvent(self, e):
        d, self.drag = self.drag, None
        if not d:
            return super().mouseReleaseEvent(e)
        self.tl.end_drag()
        if self.moved:
            self.tl.commit_drag(d)
        else:
            super().mouseReleaseEvent(e)
        self.moved = False

    def mouseDoubleClickEvent(self, e):
        self.tl.win.focus_text()


# ============================================================ VIEW
class TimelineView(QGraphicsView):
    def __init__(self, win):
        super().__init__()
        self.win, self.proj = win, None
        self.pps, self.snap_on, self.precise = 40.0, True, False
        self.sel_v, self.sel_s = set(), set()
        self.items_v, self.items_s = {}, {}
        self._block, self._snap_pts, self._width = False, None, 1000.0
        self._lo, self._hi, self.in_overview = 0.0, -1.0, False
        self._nums, self._bad = {}, set()
        self._vs = self._ve = self._ss = self._se = self._vt = np.zeros(0)
        self._vid, self._sid = [], []
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QBrush(QColor(C["panel"])))
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setRubberBandSelectionMode(Qt.IntersectsItemShape)
        self.setFixedHeight(TL_H + 14)
        self.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.peaks = PeakPool(self)
        self.ruler, self.vtrack = RulerItem(self), VideoTrackItem(self)
        self.orig, self.head, self.overview = OrigWaveItem(self), PlayheadItem(self), OverviewItem(self)
        for it in (self.ruler, self.vtrack, self.orig, self.head, self.overview):
            self.scene().addItem(it)
        self.overview.setVisible(False)
        self.scene().selectionChanged.connect(self._sel_changed)
        self.horizontalScrollBar().valueChanged.connect(lambda _v: self._load_window())

    def drawBackground(self, painter, rect):
        super().drawBackground(painter, rect)
        for lane in range(LANES):                        # dải nền xen kẽ cho từng làn giọng + phụ đề
            painter.fillRect(QRectF(rect.left(), A_Y + lane * LANE_H, rect.width(), LANE_H),
                             QColor("#141824" if lane % 2 == 0 else "#10131c"))
        painter.fillRect(QRectF(rect.left(), S_Y, rect.width(), S_H), QColor("#141824"))
        painter.setPen(QPen(QColor(C["border"]), 1, Qt.DashLine))
        painter.drawLine(QLineF(rect.left(), A_Y + LANE_H, rect.right(), A_Y + LANE_H))

    # ---------- dữ liệu / bố cục
    def set_project(self, proj):
        self.proj = proj
        self.vtrack.thumbs = []
        self.sel_v, self.sel_s = set(), set()
        self.fit()

    def width_px(self):
        return self._width

    def fit(self):
        if self.proj:
            self.pps = max(MIN_PPS, (self.viewport().width() - 20) / max(1.0, self.proj.duration))
            self.refresh()

    def _rebuild_arrays(self):
        p = self.proj
        cs = sorted(p.clips, key=lambda c: c.start)
        ss = sorted(p.subs, key=lambda s: s.start)
        self._vs = np.array([c.start for c in cs], dtype=float)
        self._ve = np.array([c.end for c in cs], dtype=float)
        self._vt = np.array([c.track for c in cs], dtype=int)
        self._vid = [c.id for c in cs]
        self._vobj = {c.id: c for c in cs}
        self._ss = np.array([s.start for s in ss], dtype=float)
        self._se = np.array([s.end for s in ss], dtype=float)
        self._sid = [s.id for s in ss]
        self._sobj = {s.id: s for s in ss}
        dur = p.duration
        if self._ve.size:
            dur = max(dur, float(self._ve.max()))
        self._width = dur * self.pps + 80

    def refresh(self):
        """Gọi sau mọi thay đổi dữ liệu/zoom: tính lại bố cục và nạp lại các clip trong vùng nhìn thấy."""
        if not self.proj:
            return
        self._rebuild_arrays()
        self._bad, self._nums = self.proj.overlaps(), self.proj.number_map()
        alive_v, alive_s = set(self._vid), set(self._sid)
        self.sel_v &= alive_v
        self.sel_s &= alive_s
        self.scene().setSceneRect(0, 0, self._width, TL_H)
        for it in (self.ruler, self.vtrack, self.orig, self.overview):
            it.prepareGeometryChange()
            it.update()
        self._load_window(force=True)
        self.head.setPos(self.win.transport.t * self.pps, 0)

    def _vis_range(self):
        sb = self.horizontalScrollBar()
        return sb.value() / self.pps, (sb.value() + self.viewport().width()) / self.pps

    def _load_window(self, force=False):
        if not self.proj:
            return
        vlo, vhi = self._vis_range()
        span = max(1e-3, vhi - vlo)
        lo, hi = vlo - span, vhi + span
        n_vis = int(np.count_nonzero((self._ve >= vlo) & (self._vs <= vhi))) + \
            int(np.count_nonzero((self._se >= vlo) & (self._ss <= vhi)))
        if not force:
            if self.in_overview:
                if n_vis > OVERVIEW_MAX:
                    return                            # vẫn quá dày: giữ chế độ tổng quan (tự vẽ theo vùng lộ ra)
            elif self._lo <= vlo - 0.25 * span and vhi + 0.25 * span <= self._hi:
                return                                # còn nằm trong vùng đã nạp: không làm gì (tránh giật khi cuộn)
        self._block = True
        for d in (self.items_v, self.items_s):
            for it in d.values():
                self.scene().removeItem(it)
            d.clear()
        self.in_overview = n_vis > OVERVIEW_MAX
        self.overview.setVisible(self.in_overview)
        if not self.in_overview:
            for i in np.nonzero((self._ve >= lo) & (self._vs <= hi))[0]:
                cid = self._vid[i]
                it = ClipItem(self, self._vobj[cid], "v")
                it.num, it.bad = self._nums.get(cid, 0), cid in self._bad
                it.setSelected(cid in self.sel_v)
                self.scene().addItem(it)
                self.items_v[cid] = it
            for i in np.nonzero((self._se >= lo) & (self._ss <= hi))[0]:
                sid = self._sid[i]
                it = ClipItem(self, self._sobj[sid], "s")
                it.setSelected(sid in self.sel_s)
                self.scene().addItem(it)
                self.items_s[sid] = it
        self._lo, self._hi = lo, hi
        self._block = False

    def set_zoom(self, pps, anchor_t=None, anchor_x=None):
        pps = max(MIN_PPS, min(MAX_PPS, pps))
        if anchor_t is None:
            anchor_t = (self.horizontalScrollBar().value() + self.viewport().width() / 2) / self.pps
            anchor_x = self.viewport().width() / 2
        self.pps = pps
        self._rebuild_arrays()                        # cần độ rộng mới để thanh cuộn đặt đúng trước khi nạp
        self.scene().setSceneRect(0, 0, self._width, TL_H)
        self.horizontalScrollBar().setValue(int(anchor_t * pps - anchor_x))
        self.refresh()

    def wheelEvent(self, e):
        d = e.angleDelta().y() or e.angleDelta().x()
        if e.modifiers() & Qt.ControlModifier:
            x = e.position().x()
            t = (self.horizontalScrollBar().value() + x) / self.pps
            self.set_zoom(self.pps * (1.18 if d > 0 else 1 / 1.18), t, x)
        else:
            sb = self.horizontalScrollBar()
            sb.setValue(sb.value() - int(d * 1.2))

    def mouseDoubleClickEvent(self, e):
        if self.in_overview:
            t = (self.horizontalScrollBar().value() + e.position().x()) / self.pps
            self.set_zoom(self.pps * 8, t, e.position().x())
            return
        super().mouseDoubleClickEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and not (e.modifiers() & Qt.ControlModifier):
            it = self.itemAt(e.position().toPoint())
            if it is None or (isinstance(it, ClipItem) and not it.isSelected()):
                self.drop_offscreen_selection()
        super().mousePressEvent(e)

    # ---------- playhead
    def set_playhead(self, t, follow=False):
        self.head.setPos(t * self.pps, 0)
        if follow:
            x, sb = t * self.pps, self.horizontalScrollBar()
            if x > sb.value() + self.viewport().width() - 40 or x < sb.value():
                sb.setValue(int(x - self.viewport().width() * 0.15))

    def seek_x(self, x):
        self.win.seek(max(0.0, min(self.proj.duration, x / self.pps)))

    # ---------- chọn (lưu theo ID)
    def selected_items(self):
        return [i for i in self.scene().selectedItems() if isinstance(i, ClipItem)]

    def selected_ids(self):
        return set(self.sel_v), set(self.sel_s)

    def drop_offscreen_selection(self):
        self.sel_v &= set(self.items_v)
        self.sel_s &= set(self.items_s)

    def select(self, vids=(), sids=()):
        self.sel_v, self.sel_s = set(vids), set(sids)
        self._block = True
        self.scene().clearSelection()
        for d, sel in ((self.items_v, self.sel_v), (self.items_s, self.sel_s)):
            for cid, it in d.items():
                if cid in sel:
                    it.setSelected(True)
        self._block = False
        self.overview.update()
        self.win.on_selection()

    def _sel_changed(self):
        if self._block:
            return
        sv = {cid for cid, it in self.items_v.items() if it.isSelected()}
        ss = {sid for sid, it in self.items_s.items() if it.isSelected()}
        self.sel_v = (self.sel_v - set(self.items_v)) | sv
        self.sel_s = (self.sel_s - set(self.items_s)) | ss
        self.win.on_selection()

    def center_on(self, t):
        sb = self.horizontalScrollBar()
        x = t * self.pps
        if x < sb.value() or x > sb.value() + self.viewport().width() - 40:
            sb.setValue(int(x - self.viewport().width() / 2))

    # ---------- kéo thả
    def begin_drag(self, items):
        ids = {i.m.id for i in items}
        pts = [0.0, self.proj.duration, self.win.transport.t]
        for c in self.proj.clips:
            if c.id not in ids:
                pts += [c.start, c.end, c.a_start, c.a_end]
        for s in self.proj.subs:
            if s.id not in ids:
                pts += [s.start, s.end]
        self._snap_pts = np.array(sorted(pts), dtype=float)

    def end_drag(self):
        self._snap_pts = None
        self.win.set_hint("")

    def snap(self, t, offsets=(0.0,)):
        q = 0.001 if self.precise else 0.01
        if not self.snap_on or self.precise or self._snap_pts is None or self._snap_pts.size == 0:
            return round(t / q) * q
        thr, best = 8.0 / self.pps, None
        pts = self._snap_pts
        for off in offsets:
            i = int(np.searchsorted(pts, t + off))
            for j in (i - 1, i):
                if 0 <= j < pts.size:
                    d = pts[j] - (t + off)
                    if abs(d) <= thr and (best is None or abs(d) < abs(best)):
                        best = d
        return round((t + best) / 0.0005) * 0.0005 if best is not None else round(t / q) * q

    def drag_info(self, it):
        self.win.set_hint(f"{fmt_t(it.t0)} → {fmt_t(it.t1)}   (dài {it.t1 - it.t0:.3f}s)")

    def commit_drag(self, d):
        proj, mode = self.proj, d["mode"]
        its = list(d["origs"].keys())
        prim = its[0]
        if prim.kind == "v":
            if mode == "move":
                dt = prim.t0 - d["origs"][prim][0]
                ids = set(self.sel_v) | {i.m.id for i in its}       # gồm cả clip đang nằm ngoài màn hình
                starts = {cid: proj.clip(cid).start for cid in ids if proj.clip(cid)}
                dt = max(dt, -min(starts.values()))
                n = proj.number_map().get(prim.m.id, 0)
                dl = prim.lane - d["lanes"][prim]
                tracks = {cid: proj.clip(cid).track + dl for cid in starts} if dl else None
                proj.move_to({cid: st + dt for cid, st in starts.items()},
                             f"Kéo câu {n}" if len(starts) == 1 else f"Kéo {len(starts)} câu", tracks)
            else:
                edits = {i.m.id: (mode, i.t0, i.t1) for i in its}
                proj.apply_edges(edits, "Kéo giãn tốc độ clip" if mode[0] == "s" else "Cắt/kéo cạnh clip giọng")
        else:
            if mode == "move":
                dt = prim.t0 - d["origs"][prim][0]
                ids = set(self.sel_s) | {i.m.id for i in its}
                cur = {sid: proj.sub(sid) for sid in ids if proj.sub(sid)}
                dt = max(dt, -min(s.start for s in cur.values()))
                proj.set_sub_times({sid: (s.start + dt, s.end + dt) for sid, s in cur.items()}, "Kéo phụ đề")
            else:
                proj.set_sub_times({i.m.id: (i.t0, i.t1) for i in its}, "Chỉnh cạnh phụ đề")
        self.refresh()

    # ---------- menu chuột phải
    def contextMenuEvent(self, e):
        it = self.itemAt(e.position().toPoint())
        if isinstance(it, ClipItem) and not it.isSelected():
            self.scene().clearSelection()
            it.setSelected(True)
        self.win.context_menu(e.globalPos(), isinstance(it, ClipItem))

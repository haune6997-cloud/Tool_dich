# -*- coding: utf-8 -*-
"""
editor_window.py - VIDEO TOOL PRO — AUDIO EDITOR (PySide6)

Trình biên tập hậu kỳ độc lập, bố cục gần CapCut: Preview · Timeline nhiều track (video / âm thanh gốc /
giọng đọc / phụ đề) · Playhead · Waveform · Kéo thả/cắt/ghép · Inspector từng câu · Undo/Redo · Autosave.
Dùng chung engine với app.py (qua editor_core.py). Cài đặt:  pip install PySide6

Chạy độc lập:   python editor_window.py [video.mp4]
Chạy từ app:    nút "Mở Audio Editor" (app.py tự truyền cấu hình + phụ đề hiện tại).
"""
import os
import sys
import copy
import time
import argparse
import threading
import traceback
from pathlib import Path

try:
    from PySide6.QtCore import (Qt, QTimer, QUrl, Signal, QObject, QThread, QAbstractTableModel, QModelIndex,
                                QItemSelection, QItemSelectionModel)
    from PySide6.QtGui import QAction, QColor, QKeySequence, QPixmap, QImage, QShortcut, QDesktopServices
    from PySide6.QtWidgets import (QListWidgetItem, QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSplitter, QLabel,
                                   QDoubleSpinBox, QPlainTextEdit, QPushButton, QComboBox, QSlider, QCheckBox,
                                   QDockWidget, QListWidget, QFileDialog, QMessageBox, QProgressBar, QFormLayout,
                                   QInputDialog, QGroupBox, QScrollArea, QMenu, QTableView, QHeaderView, QLineEdit,
                                   QAbstractItemView, QToolButton, QTabWidget, QDialog)
except ImportError as _e:
    sys.stderr.write("Thiếu PySide6. Cài bằng lệnh:  pip install PySide6\n(%s)\n" % _e)
    raise SystemExit(2)

import numpy as np

# import engine SAU PySide6 (tránh xung đột plugin Qt của opencv trên một số hệ điều hành)
import editor_core as K
from editor_media import Transport, Preview
from editor_timeline import C, fmt_t, TimelineView, TrackLabels, TL_H
E = K.E
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

APP_TITLE = "VIDEO TOOL PRO — AUDIO EDITOR"
STYLE = f"""
* {{ font-family: "Segoe UI", "Noto Sans", Arial; font-size: 12px; color: {C['text']}; }}
QMainWindow, QDialog {{ background: {C['bg']}; }}
QWidget#panel {{ background: {C['panel']}; border: 1px solid {C['border']}; border-radius: 8px; }}
QMenuBar {{ background: {C['card']}; }} QMenuBar::item:selected {{ background: {C['card2']}; }}
QMenu {{ background: {C['card2']}; border: 1px solid {C['border']}; }} QMenu::item:selected {{ background: {C['accent']}; }}
QMenu::item:disabled {{ color: {C['muted']}; }}
QPushButton, QToolButton {{ background: #2a3042; border: 0; border-radius: 6px; padding: 5px 10px; }}
QPushButton:hover, QToolButton:hover {{ background: #394159; }}
QPushButton:disabled, QToolButton:disabled {{ color: #66708a; background: #1c202c; }}
QPushButton#primary {{ background: {C['accent']}; font-weight: bold; }} QPushButton#primary:hover {{ background: #4673e6; }}
QPushButton#ok {{ background: {C['ok']}; font-weight: bold; }} QPushButton#render {{ background: #ee5a2f; font-weight: bold; }}
QToolButton:checked {{ background: {C['accent']}; }}
QPlainTextEdit, QLineEdit, QDoubleSpinBox, QComboBox, QTableView, QTableWidget, QListWidget {{
    background: {C['field']}; border: 1px solid {C['border']}; border-radius: 6px; selection-background-color: {C['accent']}; }}
QComboBox QAbstractItemView {{ background: {C['card2']}; selection-background-color: {C['accent']}; }}
QHeaderView::section {{ background: {C['card2']}; border: 0; padding: 4px; color: {C['muted']}; }}
QGroupBox {{ border: 1px solid {C['border']}; border-radius: 8px; margin-top: 12px; padding-top: 8px; background: {C['card']}; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; color: {C['accent']}; font-weight: bold; }}
QScrollBar:horizontal {{ background: {C['panel']}; height: 12px; }} QScrollBar::handle:horizontal {{ background: #394159; border-radius: 5px; min-width: 30px; }}
QScrollBar:vertical {{ background: {C['panel']}; width: 12px; }} QScrollBar::handle:vertical {{ background: #394159; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QProgressBar {{ background: {C['field']}; border: 0; border-radius: 4px; height: 8px; text-align: center; }}
QProgressBar::chunk {{ background: {C['accent']}; border-radius: 4px; }}
QSlider::groove:horizontal {{ background: #2a3042; height: 4px; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {C['accent']}; width: 12px; margin: -5px 0; border-radius: 6px; }}
QSplitter::handle {{ background: {C['bg']}; }}
QTabWidget::pane {{ border: 0; }}
QTabBar::tab {{ background: {C['card2']}; color: {C['muted']}; padding: 6px 12px; margin-right: 3px; border-radius: 6px; min-width: 90px; }}
QTabBar::tab:selected {{ background: {C['accent']}; color: white; font-weight: bold; }}
QTabBar::tab:hover:!selected {{ background: #394159; }}
QListWidget::item {{ padding: 4px 6px; border-bottom: 1px solid {C['border']}; }}
QListWidget::item:selected {{ background: {C['accent']}; }}
QScrollArea, QScrollArea > QWidget > QWidget, #inner {{ background: transparent; }}
QStatusBar {{ background: {C['card']}; }}
QToolTip {{ background: {C['card2']}; color: {C['text']}; border: 1px solid {C['border']}; }}
"""


# ============================================================ LUỒNG NỀN
class QtRep(QObject):
    """Cầu nối Reporter của engine cũ -> tín hiệu Qt (an toàn khi gọi từ luồng nền)."""
    sig_log = Signal(str)
    sig_status = Signal(str)
    sig_prog = Signal(float, str)

    def log(self, msg):
        E.file_log(msg)
        self.sig_log.emit(str(msg))

    def status(self, msg, color="#00ff88"):
        E.file_log(msg)
        self.sig_status.emit(str(msg))
        self.sig_log.emit(str(msg))

    def progress(self, frac, label=""):
        self.sig_prog.emit(float(frac), str(label))


class Job(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn())
        except E.Cancelled:
            self.failed.emit("__cancel__")
        except Exception as ex:
            E.log_exception("tác vụ nền của Editor")
            self.failed.emit(f"{ex}\n{traceback.format_exc()}")


class ThumbJob(QThread):
    thumb = Signal(float, QImage)

    def __init__(self, video, duration, parent=None):
        super().__init__(parent)
        self.video, self.duration, self.stop = video, duration, False

    def run(self):
        try:
            import cv2
            cap = cv2.VideoCapture(self.video)
            if not cap.isOpened():
                return
            n = int(max(4, min(160, self.duration / 2.0)))
            for i in range(n):
                if self.stop:
                    break
                t = self.duration * (i + 0.5) / n
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                ok, fr = cap.read()
                if not ok:
                    continue
                fr = cv2.cvtColor(cv2.resize(fr, (96, int(96 * fr.shape[0] / fr.shape[1]))), cv2.COLOR_BGR2RGB)
                h, w, _ = fr.shape
                self.thumb.emit(t, QImage(fr.data, w, h, 3 * w, QImage.Format_RGB888).copy())
            cap.release()
        except Exception:
            E.swallow("L138")


# ============================================================ TÌM & THAY THẾ / THUẬT NGỮ CỐ ĐỊNH
class ReplaceDialog(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Tìm & thay thế / Thuật ngữ cố định")
        self.resize(560, 520)
        v = QVBoxLayout(self)
        f = QFormLayout()
        self.ed_find, self.ed_repl = QLineEdit(), QLineEdit()
        self.cb_scope = QComboBox()
        for label, key in (("Phụ đề", "sub"), ("Giọng đọc (sẽ cần tạo lại giọng)", "voice"), ("Cả hai", "both")):
            self.cb_scope.addItem(label, key)
        f.addRow("Tìm", self.ed_find)
        f.addRow("Thay bằng", self.ed_repl)
        f.addRow("Áp dụng cho", self.cb_scope)
        v.addLayout(f)
        row = QHBoxLayout()
        self.chk_case, self.chk_word = QCheckBox("Phân biệt hoa/thường"), QCheckBox("Chỉ khớp nguyên từ")
        row.addWidget(self.chk_case)
        row.addWidget(self.chk_word)
        v.addLayout(row)
        self.lbl_count = QLabel("")
        v.addWidget(self.lbl_count)
        b = QPushButton("Thay thế tất cả")
        b.setObjectName("primary")
        b.clicked.connect(self.do_replace)
        v.addWidget(b)
        g = QGroupBox("Thuật ngữ cố định — mỗi dòng:  từ cũ => từ mới   (lưu cùng dự án)")
        gv = QVBoxLayout(g)
        self.ed_gloss = QPlainTextEdit()
        self.ed_gloss.setPlainText("\n".join(f"{a} => {b}" for a, b in win.proj.glossary))
        gv.addWidget(self.ed_gloss)
        b2 = QPushButton("Áp dụng toàn bộ thuật ngữ")
        b2.clicked.connect(self.do_glossary)
        gv.addWidget(b2)
        v.addWidget(g, 1)
        self.lbl_res = QLabel("")
        v.addWidget(self.lbl_res)
        for w_ in (self.ed_find, self.chk_case, self.chk_word):
            (w_.textChanged if hasattr(w_, "textChanged") else w_.toggled).connect(self.update_count)
        self.cb_scope.currentIndexChanged.connect(self.update_count)

    def _opts(self):
        return self.cb_scope.currentData(), self.chk_case.isChecked(), self.chk_word.isChecked()

    def update_count(self, *_):
        scope, case, whole = self._opts()
        n = self.win.proj.count_matches(self.ed_find.text(), scope, case, whole) if self.ed_find.text() else 0
        self.lbl_count.setText(f"Khớp: {n} chỗ" if self.ed_find.text() else "")

    def do_replace(self):
        scope, case, whole = self._opts()
        r = self.win.proj.replace_text([(self.ed_find.text(), self.ed_repl.text())], scope, case, whole)
        self.lbl_res.setText(f"Đã thay {r['sub']} chỗ ở phụ đề, {r['voice']} chỗ ở giọng đọc.")
        self.update_count()

    def parse_glossary(self):
        rules = []
        for line in self.ed_gloss.toPlainText().splitlines():
            for sep in ("=>", "->"):
                if sep in line:
                    a, b = line.split(sep, 1)
                    if a.strip():
                        rules.append([a.strip(), b.strip()])
                    break
        return rules

    def do_glossary(self):
        rules = self.parse_glossary()
        proj = self.win.proj
        proj.glossary = rules
        proj.dirty = True
        scope, case, whole = self._opts()
        r = proj.replace_text([tuple(x) for x in rules], scope, case, whole, label=f"Áp dụng {len(rules)} thuật ngữ")
        self.lbl_res.setText(f"Đã lưu {len(rules)} thuật ngữ; thay {r['sub']} chỗ ở phụ đề, {r['voice']} chỗ ở giọng đọc.")


# ============================================================ MODEL BẢNG DANH SÁCH (ảo hóa)
class ClipTableModel(QAbstractTableModel):
    HEAD = ["#", "Bắt đầu", "Nội dung", ""]

    def __init__(self):
        super().__init__()
        self.rows, self.row_of = [], {}

    def set_rows(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.row_of = {(r[0], r[1]): i for i, r in enumerate(rows)}
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else 4

    def data(self, idx, role=Qt.DisplayRole):
        if not idx.isValid():
            return None
        r = self.rows[idx.row()]
        if role == Qt.DisplayRole:
            return r[2 + idx.column()]
        if role == Qt.ForegroundRole and idx.column() == 3 and r[5]:
            return QColor(C["warn"])
        if role == Qt.ToolTipRole:
            return r[4]
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.HEAD[section]
        return None


# ============================================================ CỬA SỔ CHÍNH
class EditorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1560, 940)
        self.proj = None
        self.job, self._job_cb = None, None
        self.cancel = threading.Event()
        self.cancel_mix = threading.Event()
        self.rep = QtRep()
        self.rep.sig_log.connect(self._on_log)
        self.rep.sig_status.connect(self._on_status)
        self.rep.sig_prog.connect(self._on_prog)
        self.transport = Transport(self)
        self._mixjob, self._mix_again, self._thumbjob, self.pmix = None, False, None, None
        self._from_inspector, self._busy_ui, self._launch = False, False, None
        self._build_ui()
        self._build_actions()
        self.transport.tick.connect(self.on_tick)
        self.transport.state.connect(self._on_play_state)
        self._mix_timer = QTimer(self)
        self._mix_timer.setSingleShot(True)
        self._mix_timer.timeout.connect(self._start_mix)
        self._auto_timer = QTimer(self)
        self._auto_timer.timeout.connect(self._autosave)
        self._auto_timer.start(15000)
        self._last_auto_rev = -1
        self._update_enabled()

    # ------------------------------------------------------------ dựng giao diện
    def _panel(self):
        w = QWidget()
        w.setObjectName("panel")
        return w

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        lay = QVBoxLayout(root)
        lay.setContentsMargins(8, 8, 8, 4)
        lay.setSpacing(6)
        top = QSplitter(Qt.Horizontal)
        lay.addWidget(top, 1)
        top.addWidget(self._build_list())
        top.addWidget(self._build_preview())
        top.addWidget(self._build_inspector())
        top.setSizes([350, 720, 420])
        top.setStretchFactor(1, 1)
        lay.addWidget(self._build_toolbar())
        tlw = QWidget()
        h = QHBoxLayout(tlw)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        self.labels = TrackLabels()
        lbl_box = QVBoxLayout()
        lbl_box.setContentsMargins(0, 0, 0, 0)
        lbl_box.addWidget(self.labels)
        lbl_box.addStretch(1)
        h.addLayout(lbl_box)
        self.timeline = TimelineView(self)
        h.addWidget(self.timeline, 1)
        lay.addWidget(tlw)
        # thanh trạng thái
        sb = self.statusBar()
        self.lbl_status = QLabel("Sẵn sàng")
        self.lbl_hint = QLabel("")
        self.lbl_hint.setStyleSheet(f"color:{C['cyan']}")
        self.lbl_mix = QLabel("")
        self.lbl_mix.setStyleSheet(f"color:{C['muted']}")
        self.pbar = QProgressBar()
        self.pbar.setFixedWidth(220)
        self.pbar.setRange(0, 1000)
        self.pbar.setTextVisible(False)
        self.btn_cancel = QPushButton("⛔ Hủy")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_job)
        sb.addWidget(self.lbl_status, 1)
        sb.addPermanentWidget(self.lbl_hint)
        sb.addPermanentWidget(self.lbl_mix)
        sb.addPermanentWidget(self.pbar)
        sb.addPermanentWidget(self.btn_cancel)
        # lịch sử
        self.hist_list = QListWidget()
        self.hist_list.itemClicked.connect(lambda it: self.proj and self.proj.goto(self.hist_list.row(it)))
        dock = QDockWidget("Lịch sử thao tác (bấm để quay lại bước đó)", self)
        dock.setWidget(self.hist_list)
        dock.setFeatures(QDockWidget.DockWidgetClosable | QDockWidget.DockWidgetMovable)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        dock.hide()
        self.hist_dock = dock
        # nhật ký
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(500)
        ld = QDockWidget("Nhật ký", self)
        ld.setWidget(self.log_box)
        self.addDockWidget(Qt.BottomDockWidgetArea, ld)
        ld.hide()
        self.log_dock = ld

    def _build_list(self):
        w = self._panel()
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 8, 8, 8)
        v.addWidget(QLabel("<b>📋 Danh sách câu thoại</b>"))
        row = QHBoxLayout()
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("Tìm theo nội dung…")
        self.ed_search.textChanged.connect(self.fill_list)
        self.chk_issue = QCheckBox("Chỉ câu có vấn đề")
        self.chk_issue.toggled.connect(self.fill_list)
        row.addWidget(self.ed_search, 1)
        row.addWidget(self.chk_issue)
        v.addLayout(row)
        self.model = ClipTableModel()
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setWordWrap(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        for col in (0, 1, 3):
            hh.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.table.selectionModel().selectionChanged.connect(self._table_sel)
        v.addWidget(self.table, 1)
        self._list_block = False
        self.left_tabs = QTabWidget()
        self.left_tabs.addTab(w, "📋 Danh sách câu")
        self.left_tabs.addTab(self._build_issues(), "🩺 Gợi ý sửa")
        return self.left_tabs

    def _build_issues(self):
        w = self._panel()
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 8, 8, 8)
        self.lbl_issue = QLabel("Chưa có dữ liệu")
        self.lbl_issue.setWordWrap(True)
        v.addWidget(self.lbl_issue)
        self.issue_list = QListWidget()
        self.issue_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.issue_list.setWordWrap(True)
        self.issue_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.issue_list.itemClicked.connect(self._issue_clicked)
        v.addWidget(self.issue_list, 1)
        for text, fn, name in (("🔧 Sửa mục đã chọn", self.fix_selected_issues, ""), ("✨ Sửa tất cả tự động được", self.fix_all_issues, "primary"),
                               ("🔁 Tạo lại giọng các câu đã sửa chữ", self.regen_dirty, "")):
            b = QPushButton(text)
            if name:
                b.setObjectName(name)
            b.clicked.connect(fn)
            v.addWidget(b)
        hint = QLabel("Sửa chồng: ưu tiên đưa sang làn 2 (không làm trôi các câu sau); hết chỗ thì đẩy các câu sau ra xa vừa đủ.")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color:{C['muted']}")
        v.addWidget(hint)
        self._issues = []
        return w

    def _build_preview(self):
        w = self._panel()
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 8, 8, 8)
        self.preview = Preview(self.transport)
        self.preview.setMinimumHeight(260)
        v.addWidget(self.preview, 1)
        row = QHBoxLayout()
        self.lbl_time = QLabel("00:00.000 / 00:00.000")
        self.lbl_time.setStyleSheet("font-size:15px;font-weight:bold;")
        row.addWidget(self.lbl_time)
        row.addStretch(1)
        self.btn_speed = QToolButton()
        self.btn_speed.setCheckable(True)
        self.btn_speed.setText("⏩ Tốc độ xuất ×1.00")
        self.btn_speed.setToolTip("Nghe/xem ở tốc độ chung của bản xuất (giữ nguyên cao độ giọng)")
        self.btn_speed.toggled.connect(self._on_speed_toggle)
        row.addWidget(self.btn_speed)
        self.vol = QSlider(Qt.Horizontal)
        self.vol.setRange(0, 100)
        self.vol.setValue(90)
        self.vol.setFixedWidth(100)
        self.vol.valueChanged.connect(lambda v: self.transport.volume(v / 100.0))
        self.transport.volume(0.9)
        row.addWidget(QLabel("🔊"))
        row.addWidget(self.vol)
        v.addLayout(row)
        return w

    def _spin(self, lo, hi, step, dec=3, suffix=""):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(dec)
        s.setSuffix(suffix)
        s.setKeyboardTracking(False)
        return s

    def _build_inspector(self):
        w = self._panel()
        outer = QVBoxLayout(w)
        outer.setContentsMargins(6, 6, 6, 6)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QScrollArea.NoFrame)
        outer.addWidget(sc)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setObjectName("inner")
        sc.setWidget(inner)
        v = QVBoxLayout(inner)
        self.lbl_sel = QLabel("Chưa chọn clip nào")
        self.lbl_sel.setStyleSheet(f"color:{C['muted']}")
        v.addWidget(self.lbl_sel)
        self.chk_link = QCheckBox("🔗 Liên kết nội dung giọng ↔ phụ đề")
        self.chk_link.setChecked(True)
        v.addWidget(self.chk_link)
        # ---- giọng
        self.g_voice = QGroupBox("🗣  Clip giọng đọc")
        f = QFormLayout(self.g_voice)
        self.txt_voice = QPlainTextEdit()
        self.txt_voice.setFixedHeight(64)
        self.txt_voice.setPlaceholderText("Nội dung đọc (thêm [nam]/[nữ] đầu câu để đổi giọng)")
        f.addRow(self.txt_voice)
        hb = QHBoxLayout()
        self.lbl_dirty = QLabel("")
        self.btn_regen = QPushButton("🔁 Tạo lại giọng")
        self.btn_regen.setToolTip("Ctrl+Enter")
        self.btn_regen.setObjectName("primary")
        self.btn_regen.clicked.connect(self.regen_selected)
        hb.addWidget(self.lbl_dirty, 1)
        hb.addWidget(self.btn_regen)
        f.addRow(hb)
        self.cb_voice = QComboBox()
        f.addRow("Giọng đọc", self.cb_voice)
        self.sp_start = self._spin(0, 99999, 0.01, 3, " s")
        self.sp_dur = self._spin(0.05, 9999, 0.01, 3, " s")
        self.sp_speed = self._spin(0.5, 2.0, 0.01, 2, " x")
        self.sp_vol = self._spin(0, 300, 5, 0, " %")
        self.sp_fi = self._spin(0, 3, 0.01, 2, " s")
        self.sp_fo = self._spin(0, 3, 0.01, 2, " s")
        self.sp_pb = self._spin(0, 10, 0.01, 2, " s")
        self.sp_pa = self._spin(0, 10, 0.01, 2, " s")
        self.sp_in = self._spin(0, 9999, 0.005, 3, " s")
        self.sp_out = self._spin(0, 9999, 0.005, 3, " s")
        for lab, sp in (("Bắt đầu (ms chính xác)", self.sp_start), ("Thời lượng", self.sp_dur), ("Tốc độ clip", self.sp_speed),
                        ("Âm lượng clip", self.sp_vol), ("Fade in", self.sp_fi), ("Fade out", self.sp_fo),
                        ("Lặng trước câu", self.sp_pb), ("Lặng sau câu", self.sp_pa),
                        ("Cắt đầu nguồn tại", self.sp_in), ("Cắt cuối nguồn tại", self.sp_out)):
            f.addRow(lab, sp)
        self.cb_track = QComboBox()
        self.cb_track.addItems([f"Làn {i + 1}" for i in range(K.LANES)])
        self.cb_track.setToolTip("Câu chồng nhau đặt ở hai làn khác nhau sẽ cùng phát (hai người nói cùng lúc)")
        f.addRow("Làn giọng", self.cb_track)
        self.chk_mute = QCheckBox("Tắt tiếng clip này")
        f.addRow(self.chk_mute)
        hb2 = QHBoxLayout()
        for text, fn in (("▶ Nghe", self.play_selected), ("✂ Cắt lặng", self.act_trim_fn), ("⟲ Đặt lại", self.reset_selected)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            hb2.addWidget(b)
        f.addRow(hb2)
        v.addWidget(self.g_voice)
        # ---- phụ đề
        self.g_sub = QGroupBox("💬  Clip phụ đề")
        f2 = QFormLayout(self.g_sub)
        self.txt_sub = QPlainTextEdit()
        self.txt_sub.setFixedHeight(64)
        f2.addRow(self.txt_sub)
        self.sp_s0 = self._spin(0, 99999, 0.01, 3, " s")
        self.sp_s1 = self._spin(0, 99999, 0.01, 3, " s")
        self.sp_soff = self._spin(-5, 5, 0.01, 2, " s")
        f2.addRow("Hiện từ", self.sp_s0)
        f2.addRow("Đến", self.sp_s1)
        hb3 = QHBoxLayout()
        b1 = QPushButton("⟷ Đồng bộ theo giọng")
        b1.clicked.connect(self.sync_sub_sel)
        b2 = QPushButton("↤ Đưa giọng về mốc phụ đề")
        b2.clicked.connect(self.align_voice_sel)
        hb3.addWidget(b1)
        hb3.addWidget(b2)
        f2.addRow(hb3)
        f2.addRow("Lệch sớm(−)/muộn(+) so với giọng", self.sp_soff)
        v.addWidget(self.g_sub)
        v.addStretch(1)
        # kết nối thay đổi
        self.txt_voice.textChanged.connect(self._ed_voice_text)
        self.txt_sub.textChanged.connect(self._ed_sub_text)
        self.cb_voice.activated.connect(self._ed_voice)
        self.cb_track.activated.connect(self._ed_track)
        self.sp_start.valueChanged.connect(lambda v_: self._ed_move(v_))
        self.sp_dur.valueChanged.connect(self._ed_dur)
        for sp, name, conv in ((self.sp_speed, "speed", 1.0), (self.sp_vol, "volume", 0.01), (self.sp_fi, "fade_in", 1.0),
                               (self.sp_fo, "fade_out", 1.0), (self.sp_pb, "pad_before", 1.0), (self.sp_pa, "pad_after", 1.0)):
            sp.valueChanged.connect(lambda val, n=name, cv=conv: self._ed_field(n, val * cv))
        self.sp_in.valueChanged.connect(lambda val: self._ed_trim(s_in=val))
        self.sp_out.valueChanged.connect(lambda val: self._ed_trim(s_out=val))
        self.chk_mute.toggled.connect(lambda on: self._ed_field("muted", bool(on)))
        self.sp_s0.valueChanged.connect(lambda _v: self._ed_sub_time())
        self.sp_s1.valueChanged.connect(lambda _v: self._ed_sub_time())
        self.sp_soff.valueChanged.connect(self._ed_sub_off)
        return w

    def _build_toolbar(self):
        w = self._panel()
        h = QHBoxLayout(w)
        h.setContentsMargins(8, 4, 8, 4)
        self.tool_btns = []

        def tb(text, tip, fn, checkable=False, checked=False):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setCheckable(checkable)
            b.setChecked(checked)
            (b.toggled if checkable else b.clicked).connect(fn)
            h.addWidget(b)
            self.tool_btns.append(b)
            return b

        self.btn_play = tb("▶", "Phát / Dừng (Space)", lambda: self.transport.toggle())
        tb("⏮", "Về đầu (Home)", lambda: self.seek(0))
        tb("⏪", "Lùi 5 giây (Alt+←)", lambda: self.seek(self.transport.t - 5))
        tb("⏩", "Tiến 5 giây (Alt+→)", lambda: self.seek(self.transport.t + 5))
        tb("🎧", "Nghe câu đã chọn (P)", lambda: self.play_selected())
        h.addSpacing(10)
        tb("↶", "Hoàn tác (Ctrl+Z)", lambda: self.proj and self.proj.undo())
        tb("↷", "Làm lại (Ctrl+Y)", lambda: self.proj and self.proj.redo())
        h.addSpacing(10)
        tb("✂ Chia", "Chia clip tại playhead (S)", lambda: self.split_at_playhead())
        tb("🔗 Ghép", "Ghép các clip đã chọn (M)", lambda: self.merge_selected())
        tb("🗑 Xoá", "Xoá clip đã chọn (Delete)", lambda: self.delete_selected(False))
        tb("⇤ Xoá liền", "Xoá & kéo liền các câu sau (Shift+Delete)", lambda: self.delete_selected(True))
        h.addSpacing(10)
        tb("🧲 Bắt dính", "Tự bắt dính vào đầu/cuối câu khác & playhead", lambda on: setattr(self.timeline, "snap_on", on), True, True)
        tb("🎯 Chính xác ms", "Chế độ chỉnh chính xác mili-giây (tắt bắt dính)", lambda on: setattr(self.timeline, "precise", on), True)
        h.addSpacing(10)
        tb("−", "Thu nhỏ timeline (Ctrl+−)", lambda: self.timeline.set_zoom(self.timeline.pps / 1.4))
        tb("+", "Phóng to timeline (Ctrl+=)", lambda: self.timeline.set_zoom(self.timeline.pps * 1.4))
        tb("⛶", "Vừa khít toàn bộ (Ctrl+0)", lambda: self.timeline.fit())
        h.addStretch(1)
        self.btn_prev = QPushButton("🎬 Render thử đoạn")
        self.btn_prev.clicked.connect(self.render_preview_segment)
        self.btn_export = QPushButton("🚀 Xuất video")
        self.btn_export.setObjectName("render")
        self.btn_export.clicked.connect(self.export_video)
        self.btn_save = QPushButton("💾 Lưu")
        self.btn_save.setObjectName("ok")
        self.btn_save.clicked.connect(self.save_project)
        for b in (self.btn_prev, self.btn_export, self.btn_save):
            h.addWidget(b)
        return w

    def _build_actions(self):
        mb = self.menuBar()
        self.acts = {}

        def add(menu, text, fn, key=None, name=None):
            a = QAction(text, self)
            if key:
                a.setShortcut(QKeySequence(key))
            a.triggered.connect(lambda _=False, f=fn: f())
            menu.addAction(a)
            if name:
                self.acts[name] = a
            return a

        m = mb.addMenu("&Tệp")
        add(m, "Mở video…", self.open_video_dialog)
        add(m, "Nhập SRT (giữ chỉnh sửa tay)…", self.import_srt)
        add(m, "Lưu dự án", self.save_project, "Ctrl+S")
        add(m, "Lưu dự án thành…", self.save_as)
        add(m, "Xuất phụ đề SRT…", self.export_srt)
        add(m, "Gửi phụ đề về app chính", self.send_to_app)
        m.addSeparator()
        add(m, "Thoát", self.close)
        m = mb.addMenu("&Sửa")
        add(m, "Hoàn tác", lambda: self.proj and self.proj.undo(), "Ctrl+Z", "undo")
        add(m, "Làm lại", lambda: self.proj and self.proj.redo(), "Ctrl+Y", "redo")
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self, activated=lambda: self.proj and self.proj.redo())
        m.addSeparator()
        add(m, "Chia clip tại playhead", self.split_at_playhead, "S", "split")
        add(m, "Ghép các clip đã chọn", self.merge_selected, "M", "merge")
        add(m, "Xoá", lambda: self.delete_selected(False), "Delete", "del")
        add(m, "Xoá & kéo liền", lambda: self.delete_selected(True), "Shift+Delete", "rdel")
        add(m, "Cắt lặng đầu/cuối", self.act_trim_fn, None, "trim")
        add(m, "Chọn tất cả", self.select_all, "Ctrl+A")
        add(m, "Tìm && thay thế / thuật ngữ cố định…", self.open_replace, "Ctrl+H")
        m = mb.addMenu("&Giọng && phụ đề")
        add(m, "Tạo lại giọng câu đã chọn", self.regen_selected, None, "regen")
        add(m, "Tạo lại tất cả câu đã sửa chữ", self.regen_dirty)
        add(m, "Đồng bộ MỌI phụ đề theo giọng", self.sync_all_subs)
        add(m, "Chia phụ đề tại playhead", self.split_sub_at_playhead)
        add(m, "Tách nhạc nền (Demucs)", self.run_demucs)
        m = mb.addMenu("&Xem")
        add(m, "Phóng to", lambda: self.timeline.set_zoom(self.timeline.pps * 1.4), "Ctrl+=")
        add(m, "Thu nhỏ", lambda: self.timeline.set_zoom(self.timeline.pps / 1.4), "Ctrl+-")
        add(m, "Vừa khít", lambda: self.timeline.fit(), "Ctrl+0")
        add(m, "Lịch sử thao tác", lambda: self.hist_dock.setVisible(not self.hist_dock.isVisible()))
        add(m, "Nhật ký", lambda: self.log_dock.setVisible(not self.log_dock.isVisible()))
        m = mb.addMenu("&Xuất")
        add(m, "Render thử đoạn ngắn…", self.render_preview_segment)
        add(m, "Xuất video hoàn chỉnh…", self.export_video)
        # phím tắt phát / di chuyển
        for key, fn in (("Space", lambda: self.transport.toggle()), ("Home", lambda: self.seek(0)),
                        ("P", self.play_selected), ("Alt+Left", lambda: self.seek(self.transport.t - 5)),
                        ("Alt+Right", lambda: self.seek(self.transport.t + 5)),
                        ("Ctrl+Return", self.regen_selected), ("Ctrl+Enter", self.regen_selected)):
            QShortcut(QKeySequence(key), self, activated=fn)
        for key, d in (("Left", -0.01), ("Right", 0.01), ("Shift+Left", -0.1), ("Shift+Right", 0.1),
                       ("Ctrl+Left", -0.001), ("Ctrl+Right", 0.001)):
            QShortcut(QKeySequence(key), self, activated=lambda d=d: self.nudge(d))
        self.ctx = QMenu(self)

    # ------------------------------------------------------------ khởi động / nạp dự án
    def startup(self, args):
        try:
            if args.launch:
                d = E.load_json(args.launch)
                cfg = K.de_cfg(d["cfg"])
                self._launch = dict(cfg=cfg, cues=d.get("cues") or [])
                return self.open_for(cfg, self._launch["cues"])
            video = args.video
            if not video:
                video, _ = QFileDialog.getOpenFileName(self, "Chọn video", "", "Video (*.mp4 *.mkv *.mov *.avi *.webm *.flv *.ts)")
            if not video:
                self.lbl_status.setText("Chưa mở video. Dùng menu Tệp → Mở video…")
                return
            cfg = K.default_cfg(video)
            self.open_for(cfg, [])
        except Exception as ex:
            QMessageBox.critical(self, "Lỗi khởi động", f"{ex}")

    def open_video_dialog(self):
        if not self.confirm_discard():
            return
        video, _ = QFileDialog.getOpenFileName(self, "Chọn video", "", "Video (*.mp4 *.mkv *.mov *.avi *.webm *.flv *.ts)")
        if video:
            try:
                self.open_for(K.default_cfg(video), [])
            except Exception as ex:
                QMessageBox.critical(self, "Không mở được video", str(ex))

    def open_for(self, cfg, cues):
        tmp = K.Project(cfg)
        pp, ap = tmp.project_path(), tmp.autosave_path()
        # 1) khôi phục bản tự lưu nếu mới hơn bản đã lưu (app bị tắt đột ngột)
        if ap.exists() and (not pp.exists() or ap.stat().st_mtime > pp.stat().st_mtime + 1):
            when = time.strftime("%H:%M:%S %d/%m", time.localtime(ap.stat().st_mtime))
            if QMessageBox.question(self, "Khôi phục", f"Tìm thấy bản tự lưu chưa được lưu lúc {when} "
                                    "(có thể do ứng dụng tắt đột ngột).\nKhôi phục bản đó?") == QMessageBox.Yes:
                try:
                    return self._load_existing(ap, cfg, mark_dirty=True)
                except Exception as ex:
                    QMessageBox.warning(self, "Không khôi phục được", str(ex))
        if pp.exists():
            try:
                old = K.Project.load(pp)
            except Exception:
                old = None
            if old is not None:
                if not cues or [c["text"].strip() for c in old.export_cues()] == [c["text"].strip() for c in cues]:
                    return self._attach(self._merge_cfg(old, cfg))
                box = QMessageBox(self)
                box.setWindowTitle("Dự án đã chỉnh sửa")
                box.setText("Đã có dự án Editor cho video này, và phụ đề trong app chính khác với dự án.")
                b1 = box.addButton("Hợp nhất (giữ chỉnh sửa tay, chỉ tạo lại câu đổi)", QMessageBox.AcceptRole)
                b2 = box.addButton("Mở dự án cũ", QMessageBox.ActionRole)
                b3 = box.addButton("Làm lại từ phụ đề (bỏ chỉnh sửa tay)", QMessageBox.DestructiveRole)
                box.exec()
                clicked = box.clickedButton()
                if clicked == b2:
                    return self._attach(self._merge_cfg(old, cfg))
                if clicked == b1:
                    old = self._merge_cfg(old, cfg)
                    return self.run_job("Hợp nhất phụ đề…", lambda: old.merge_from_cues(cues, self.rep, self.cancel, self._pcb),
                                        self._attach)
        if not cues:
            path, _ = QFileDialog.getOpenFileName(self, "Chọn file SRT để dựng timeline", "", "SRT (*.srt);;Tất cả (*.*)")
            if not path:
                self.lbl_status.setText("Cần phụ đề để dựng timeline: Tệp → Nhập SRT…")
                tmp.history = K.History(tmp._snap())
                return self._attach(tmp)
            cues = self._read_srt(path)
        self.run_job("Dựng timeline (tạo giọng, đo thời lượng)…",
                     lambda: K.Project.create(cfg, cues, self.rep, self.cancel, self._pcb), self._attach)

    def _merge_cfg(self, proj, fresh):
        for k in K.RENDER_KEYS:
            if k in fresh:
                proj.cfg[k] = fresh[k]
        proj.cfg["video"], proj.cfg["info"], proj.cfg["work"] = fresh["video"], fresh["info"], fresh["work"]
        proj.duration = float(fresh["info"]["duration"])
        return proj

    def _load_existing(self, path, fresh, mark_dirty=False):
        p = self._merge_cfg(K.Project.load(path), fresh)
        p.dirty = mark_dirty
        self._attach(p)

    @staticmethod
    def _read_srt(path):
        for enc in ("utf-8-sig", "utf-16", "gb18030", "cp1258", "latin-1"):
            try:
                with open(path, "r", encoding=enc) as f:
                    cues = E.parse_srt(f.read())
                if cues:
                    return cues
            except Exception:
                E.swallow("L655")
                continue
        raise RuntimeError("Không đọc được file SRT.")

    def _pcb(self, f):
        self.rep.progress(f, "")

    def _attach(self, proj):
        if proj is None:
            return
        if self.proj:
            self.proj.listeners.clear()
        self.proj = proj
        proj.listeners.append(self.on_project)
        cfg = proj.cfg
        self.setWindowTitle(f"{APP_TITLE} — {Path(cfg['video']).name}")
        self.transport.load_video(cfg["video"], proj.duration)
        self.preview.set_video(cfg)
        voices = E.TARGETS[cfg["target"]]["voices"]
        self.cb_voice.clear()
        self.cb_voice.addItem("(Theo thẻ [nam]/[nữ] / mặc định)", "")
        for v in voices:
            self.cb_voice.addItem(v, v.split(" ")[0])
        self.timeline.set_project(proj)
        self.preview.set_subs(proj.subs)
        self.pmix = K.PreviewMix(proj)
        self.transport.set_mix(self.pmix)
        sp = float(cfg.get("speed", 1.0))
        self.btn_speed.blockSignals(True)
        self.btn_speed.setText(f"⏩ Tốc độ xuất ×{sp:.2f}")
        self.btn_speed.setChecked(abs(sp - 1.0) > 0.01)
        self.btn_speed.blockSignals(False)
        self.transport.set_rate(sp if abs(sp - 1.0) > 0.01 else 1.0)
        if self._thumbjob:
            self._thumbjob.stop = True
        self._thumbjob = ThumbJob(str(cfg["video"]), proj.duration, self)
        self._thumbjob.thumb.connect(self._on_thumb)
        self._thumbjob.start()
        self.lbl_status.setText(f"Đã nạp {len(proj.clips)} clip giọng, {len(proj.subs)} dòng phụ đề.")
        self.refresh_all()
        self.seek(0)
        self.schedule_mix(30)
        self._peaks_job = Job(proj.load_orig_peaks, self)
        self._peaks_job.done.connect(self._on_peaks)
        self._peaks_job.start()
        self._update_enabled()

    def _on_thumb(self, t, img):
        self.timeline.vtrack.thumbs.append((t, QPixmap.fromImage(img)))
        self.timeline.vtrack.thumbs.sort(key=lambda x: x[0])
        self.timeline.vtrack.update()

    def _on_peaks(self, _):
        self.timeline.orig.update()

    # ------------------------------------------------------------ sự kiện project
    def on_project(self, kind):
        self.refresh_all(skip_inspector=self._from_inspector)
        self.schedule_mix()

    def refresh_issues(self):
        issues = self.proj.analyze()
        self._issues = issues
        self.issue_list.clear()
        for it in issues:
            li = QListWidgetItem(("⚠ " if it["sev"] >= 2 else "ℹ ") + it["msg"] + ("" if it["fix"] else "  (sửa tay)"))
            li.setData(Qt.UserRole, it)
            if it["sev"] >= 2:
                li.setForeground(QColor(C["warn"]))
            self.issue_list.addItem(li)
        auto = sum(1 for i in issues if i["fix"])
        self.left_tabs.setTabText(1, f"🩺 Gợi ý sửa ({len(issues)})" if issues else "🩺 Gợi ý sửa")
        self.lbl_issue.setText(f"{len(issues)} vấn đề, {auto} mục có thể tự sửa." if issues else "✓ Không phát hiện vấn đề nào.")

    def _issue_clicked(self, li):
        it = li.data(Qt.UserRole)
        if not it:
            return
        if it["kind"] in ("desync", "subshort"):
            self.timeline.select(set(), {it["id"]})
        else:
            self.timeline.select({it["id"]}, set())
        self.timeline.center_on(it["t"])
        self.seek(it["t"])

    def fix_selected_issues(self):
        its = [li.data(Qt.UserRole) for li in self.issue_list.selectedItems()]
        if not its:
            return
        if any(i["kind"] == "dirty" for i in its):
            self.regen_dirty()
        n = self.proj.fix_issues([i for i in its if i["fix"]])
        self.lbl_status.setText(f"🔧 Đã sửa {n} mục." if n else "Mục đã chọn cần sửa tay hoặc tạo lại giọng.")

    def fix_all_issues(self):
        n = self.proj.fix_issues([i for i in self.proj.analyze() if i["fix"]])
        left = sum(1 for i in self.proj.analyze() if i["kind"] == "dirty")
        self.lbl_status.setText(f"✨ Đã sửa tự động {n} mục." + (f" Còn {left} câu cần tạo lại giọng." if left else ""))

    def open_replace(self):
        if self.proj:
            ReplaceDialog(self).exec()

    def refresh_all(self, skip_inspector=False):
        if not self.proj:
            return
        self.timeline.refresh()
        self.refresh_issues()
        self.preview.set_subs(self.proj.subs)
        self.preview.update_time(self.transport.t)
        self.fill_list()
        self.fill_history()
        if not skip_inspector:
            self.populate_inspector()
        self._update_enabled()
        mark = "● " if self.proj.dirty else ""
        self.setWindowTitle(f"{mark}{APP_TITLE} — {Path(self.proj.cfg['video']).name}")

    def fill_history(self):
        h = self.proj.history
        self.hist_list.blockSignals(True)
        self.hist_list.clear()
        for i, (label, _s, _k, t) in enumerate(h.items):
            self.hist_list.addItem(f"{'▶ ' if i == h.pos else '   '}{i}. {label}")
        self.hist_list.setCurrentRow(h.pos)
        self.hist_list.blockSignals(False)
        self.acts["undo"].setText(f"Hoàn tác: {h.items[h.pos][0]}" if h.pos > 0 else "Hoàn tác")
        self.acts["redo"].setText(f"Làm lại: {h.items[h.pos + 1][0]}" if h.pos < len(h.items) - 1 else "Làm lại")

    def fill_list(self, *_):
        """Dựng lại các dòng của bảng (model ảo hóa: chỉ vẽ dòng đang hiện nên 3.000+ câu vẫn mượt)."""
        if not self.proj:
            return
        proj = self.proj
        key = self.ed_search.text().strip().lower()
        only = self.chk_issue.isChecked()
        bad, nums = proj.overlaps(), proj.number_map()
        subs_linked = {c.sub_id for c in proj.clips if c.sub_id}
        rows = [("v", c, c.start) for c in proj.clips]
        rows += [("s", s, s.start) for s in proj.subs if not (s.vid and proj.clip(s.vid)) and s.id not in subs_linked]
        rows.sort(key=lambda r: r[2])
        out = []
        for kind, m, st in rows:
            flags = []
            if kind == "v":
                if m.dirty:
                    flags.append("✎ cần tạo lại")
                if m.id in bad:
                    flags.append("⚠ chồng")
                if m.speed > 1.25:
                    flags.append("⚡ nhanh")
                if m.muted:
                    flags.append("🔇")
            text = m.text if kind == "v" else "💬 " + m.text
            if key and key not in text.lower():
                continue
            if only and not flags:
                continue
            out.append((kind, m.id, str(nums.get(m.id, "—")) if kind == "v" else "—", fmt_t(st), text, " ".join(flags)))
        sb = self.table.verticalScrollBar()
        pos = sb.value()
        self._list_block = True
        self.model.set_rows(out)
        sb.setValue(pos)
        self._list_block = False
        self._sync_table_selection(scroll=False)

    def _sync_table_selection(self, scroll=True):
        """Hiện trên bảng đúng các clip đang chọn ở timeline."""
        if not self.proj:
            return
        sel_v, sel_s = self.timeline.selected_ids()
        rows = sorted(r for r in (self.model.row_of.get(("v", i)) for i in sel_v) if r is not None)
        rows += sorted(r for r in (self.model.row_of.get(("s", i)) for i in sel_s) if r is not None)
        rows = sorted(rows)
        sel = QItemSelection()
        i = 0
        while i < len(rows):                          # gộp các dòng liên tiếp thành một vùng
            j = i
            while j + 1 < len(rows) and rows[j + 1] == rows[j] + 1:
                j += 1
            sel.select(self.model.index(rows[i], 0), self.model.index(rows[j], self.model.columnCount() - 1))
            i = j + 1
        was, self._list_block = self._list_block, True
        self.table.selectionModel().select(sel, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)
        if rows and scroll:
            self.table.scrollTo(self.model.index(rows[0], 0))
        self._list_block = was

    def _table_sel(self, *_):
        if self._list_block or not self.proj:
            return
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        vids = {self.model.rows[r][1] for r in rows if self.model.rows[r][0] == "v"}
        sids = {self.model.rows[r][1] for r in rows if self.model.rows[r][0] == "s"}
        self._list_block = True                       # tránh vòng lặp: bảng -> timeline -> bảng
        try:
            self.timeline.select(vids, sids)
        finally:
            self._list_block = False
        if rows:
            kind, i = self.model.rows[rows[0]][:2]
            m = self.proj.clip(i) if kind == "v" else self.proj.sub(i)
            if m:
                self.timeline.center_on(m.start)
                self.seek(m.start)

    # ------------------------------------------------------------ chọn / inspector
    def on_selection(self):
        self.populate_inspector()
        if not self._list_block:
            self._sync_table_selection()
        self._update_enabled()

    def sel(self):
        vids, sids = self.timeline.selected_ids()
        return [c for c in (self.proj.clip(i) for i in vids) if c] if self.proj else [], \
               [s for s in (self.proj.sub(i) for i in sids) if s] if self.proj else []

    def populate_inspector(self):
        cs, ss = self.sel() if self.proj else ([], [])
        self._from_inspector = True
        try:
            for wdg in (self.txt_voice, self.txt_sub, self.cb_voice, self.sp_start, self.sp_dur, self.sp_speed, self.sp_vol,
                        self.sp_fi, self.sp_fo, self.sp_pb, self.sp_pa, self.sp_in, self.sp_out, self.chk_mute, self.cb_track,
                        self.sp_s0, self.sp_s1, self.sp_soff):
                wdg.blockSignals(True)
            self.g_voice.setEnabled(bool(cs))
            self.g_sub.setEnabled(len(ss) == 1)
            n = len(cs) + len(ss)
            self.lbl_sel.setText("Chưa chọn clip nào (bấm vào khối trên timeline)" if not n else
                                 f"Đã chọn {len(cs)} clip giọng, {len(ss)} phụ đề" + ("  — chỉnh thông số áp dụng cho tất cả" if n > 1 else ""))
            if cs:
                c = cs[0]
                self.txt_voice.setEnabled(len(cs) == 1)
                if self.txt_voice.toPlainText() != c.text:
                    self.txt_voice.setPlainText(c.text)
                idx = max(0, self.cb_voice.findData(c.voice.split(" ")[0] if c.voice else ""))
                self.cb_voice.setCurrentIndex(idx)
                for sp, val in ((self.sp_start, c.start), (self.sp_dur, c.dur), (self.sp_speed, c.speed), (self.sp_vol, c.volume * 100),
                                (self.sp_fi, c.fade_in), (self.sp_fo, c.fade_out), (self.sp_pb, c.pad_before),
                                (self.sp_pa, c.pad_after), (self.sp_in, c.src_in), (self.sp_out, c.src_out)):
                    sp.setValue(val)
                self.chk_mute.setChecked(c.muted)
                self.cb_track.setCurrentIndex(int(c.track))
                self.lbl_dirty.setText("✎ Đã sửa chữ/giọng — cần tạo lại" if c.dirty else ("✓ Giọng khớp với chữ" if c.src else "⚠ Chưa có file giọng"))
                self.lbl_dirty.setStyleSheet(f"color:{C['warn'] if c.dirty or not c.src else C['ok']}")
            if len(ss) == 1:
                s = ss[0]
                if self.txt_sub.toPlainText() != s.text:
                    self.txt_sub.setPlainText(s.text)
                self.sp_s0.setValue(s.start)
                self.sp_s1.setValue(s.end)
                v = self.proj.clip(s.vid) if s.vid else None
                self.sp_soff.setEnabled(bool(v))
                self.sp_soff.setValue((s.start - v.a_start) if v else 0.0)
        finally:
            for wdg in (self.txt_voice, self.txt_sub, self.cb_voice, self.sp_start, self.sp_dur, self.sp_speed, self.sp_vol,
                        self.sp_fi, self.sp_fo, self.sp_pb, self.sp_pa, self.sp_in, self.sp_out, self.chk_mute, self.cb_track,
                        self.sp_s0, self.sp_s1, self.sp_soff):
                wdg.blockSignals(False)
            self._from_inspector = False

    def focus_text(self):
        cs, ss = self.sel()
        w = self.txt_voice if cs else self.txt_sub
        w.setFocus()
        w.selectAll()

    # --- chỉnh từ inspector (gộp các thay đổi liên tiếp thành một bước undo)
    def _ids(self):
        return [c.id for c in self.sel()[0]]

    def _guard(self):
        return self.proj is not None and not self._from_inspector

    def _run_inspector(self, fn):
        self._from_inspector = True
        try:
            fn()
        finally:
            self._from_inspector = False
        # cập nhật nhãn thời lượng mà không đụng ô đang gõ
        cs = self.sel()[0]
        if cs:
            self.sp_dur.blockSignals(True)
            self.sp_dur.setValue(cs[0].dur)
            self.sp_dur.blockSignals(False)

    def _ed_voice_text(self):
        cs = self.sel()[0]
        if not self._guard() or len(cs) != 1:
            return
        c = cs[0]
        text = self.txt_voice.toPlainText().replace("\n", " ")
        self._run_inspector(lambda: self.proj.set_clip_text(c.id, text, self.chk_link.isChecked()))
        self.lbl_dirty.setText("✎ Đã sửa chữ — bấm 'Tạo lại giọng'")

    def _ed_sub_text(self):
        ss = self.sel()[1]
        if not self._guard() or len(ss) != 1:
            return
        self._run_inspector(lambda: self.proj.set_sub_text(ss[0].id, self.txt_sub.toPlainText().replace("\n", " "), self.chk_link.isChecked()))

    def _ed_voice(self, _i):
        if self._guard():
            self.proj.set_clip_voice(self._ids(), self.cb_voice.currentData() or "")

    def _ed_track(self, i):
        if self._guard() and self._ids():
            self.proj.set_fields(self._ids(), "Đổi làn giọng", track=int(i))

    def _ed_field(self, name, val):
        if self._guard() and self._ids():
            ids = self._ids()
            self._run_inspector(lambda: self.proj.set_fields(ids, f"Chỉnh {name}", f"f:{name}:{','.join(ids)}", **{name: val}))

    def _ed_move(self, val):
        if self._guard() and self._ids():
            c = self.sel()[0][0]
            ids = self._ids()
            self._run_inspector(lambda: self.proj.shift(ids, val - c.start, "Đặt vị trí chính xác", f"mv:{','.join(ids)}"))

    def _ed_dur(self, val):
        cs = self.sel()[0]
        if self._guard() and len(cs) == 1:
            c = cs[0]
            self._run_inspector(lambda: self.proj.apply_edges({c.id: ("r", c.start, c.start + val)}, "Đặt thời lượng"))

    def _ed_trim(self, s_in=None, s_out=None):
        cs = self.sel()[0]
        if self._guard() and len(cs) == 1:
            self._run_inspector(lambda: self.proj.set_trim(cs[0].id, s_in, s_out, "Cắt nguồn", f"trim:{cs[0].id}"))

    def _ed_sub_time(self):
        ss = self.sel()[1]
        if self._guard() and len(ss) == 1:
            a, b = self.sp_s0.value(), self.sp_s1.value()
            self._run_inspector(lambda: self.proj.set_sub_times({ss[0].id: (a, max(b, a + 0.1))}, "Chỉnh thời gian phụ đề", f"st:{ss[0].id}"))

    def _ed_sub_off(self, off):
        ss = self.sel()[1]
        if self._guard() and len(ss) == 1 and ss[0].vid:
            s = ss[0]

            def f():
                self.proj.sync_sub(s.id, off)
                self.proj.commit("Lệch phụ đề so với giọng", f"so:{s.id}")
            self._run_inspector(f)

    # ------------------------------------------------------------ phát / seek
    def seek(self, t):
        self.transport.seek(t)

    def on_tick(self, t):
        self.timeline.set_playhead(t, self.transport.playing)
        self.preview.update_time(t)
        d = self.proj.duration if self.proj else 0
        self.lbl_time.setText(f"{fmt_t(t)} / {fmt_t(d)}")

    def _on_play_state(self, playing):
        self.btn_play.setText("⏸" if playing else "▶")

    def play_selected(self):
        cs, ss = self.sel()
        if cs:
            a, b = min(c.a_start for c in cs), max(c.a_end for c in cs)
        elif ss:
            a, b = min(s.start for s in ss), max(s.end for s in ss)
        else:
            return self.transport.toggle()
        self.seek(max(0.0, a - 0.1))
        self.transport.play(stop_at=b + 0.1)

    def nudge(self, d):
        if not self.proj:
            return
        cs, ss = self.sel()
        if cs:
            ids = [c.id for c in cs]
            self.proj.shift(ids, d, "Dịch giọng (phím mũi tên)", f"nudge:{','.join(ids)}")
        elif ss:
            self.proj.set_sub_times({s.id: (s.start + d, s.end + d) for s in ss}, "Dịch phụ đề (phím mũi tên)", f"nudges:{len(ss)}")

    # ------------------------------------------------------------ thao tác biên tập
    def split_at_playhead(self):
        if not self.proj:
            return
        t = self.transport.t
        cs, ss = self.sel()
        targets = [c for c in (cs or self.proj.clips) if c.a_start < t < c.a_end] or \
                  [c for c in self.proj.clips if c.a_start < t < c.a_end]
        n = sum(1 for c in targets if self.proj.split_clip(c.id, t))
        if not n:
            self.lbl_status.setText("Đặt playhead vào giữa một clip giọng (không nằm ở đoạn lặng) để chia.")

    def split_sub_at_playhead(self):
        if not self.proj:
            return
        t = self.transport.t
        ss = self.sel()[1] or [s for s in self.proj.subs if s.start < t < s.end]
        for s in ss:
            self.proj.split_sub(s.id, t)

    def merge_selected(self):
        if not self.proj:
            return
        cs, ss = self.sel()
        if len(cs) >= 2:
            self.proj.merge_clips([c.id for c in cs])
        elif len(ss) >= 2:
            self.proj.merge_subs([s.id for s in ss])
        else:
            self.lbl_status.setText("Chọn ít nhất 2 clip cùng loại (Ctrl+bấm hoặc kéo khung chọn) để ghép.")

    def delete_selected(self, ripple):
        if not self.proj:
            return
        cs, ss = self.sel()
        if cs:
            self.proj.delete_clips([c.id for c in cs], ripple)
        elif ss:
            self.proj.delete_subs([s.id for s in ss])

    def act_trim_fn(self):
        cs = self.sel()[0]
        if cs:
            self.proj.auto_trim([c.id for c in cs])

    def reset_selected(self):
        if self.proj and self._ids():
            self.proj.reset_params(self._ids())

    def select_all(self):
        if self.proj:
            self.timeline.select({c.id for c in self.proj.clips}, set())

    def sync_sub_sel(self):
        ss = self.sel()[1]
        if self.proj and ss:
            self.proj.sync_subs({s.id for s in ss}, 0.0)

    def align_voice_sel(self):
        ss = self.sel()[1]
        if self.proj and len(ss) == 1:
            self.proj.align_voice_to_sub(ss[0].id)

    def sync_all_subs(self):
        if self.proj:
            n = self.proj.sync_subs(None, 0.0)
            self.lbl_status.setText(f"Đã đồng bộ {n} phụ đề theo thời gian giọng đọc.")

    def context_menu(self, pos, on_item):
        m = QMenu(self)
        for name in (("split", "merge", "del", "rdel", "trim", "regen") if on_item else ("split",)):
            m.addAction(self.acts[name])
        if on_item:
            m.addSeparator()
            m.addAction("▶ Nghe thử", self.play_selected)
            m.addAction("⟷ Đồng bộ phụ đề theo giọng", self.sync_sub_sel)
        m.exec(pos)

    # ------------------------------------------------------------ tạo lại giọng (chỉ câu cần thiết)
    def regen_selected(self):
        if not self.proj:
            return
        ids = set(self._ids())
        if not ids:
            return
        specs = self.proj.regen_specs(ids, force=True)
        self._regen(specs, f"Tạo lại giọng {len(specs)} câu…")

    def regen_dirty(self):
        if not self.proj:
            return
        specs = self.proj.regen_specs()
        if not specs:
            self.lbl_status.setText("Không có câu nào cần tạo lại.")
            return
        self._regen(specs, f"Tạo lại giọng {len(specs)} câu đã sửa…")

    def _regen(self, specs, title, then=None):
        proj = self.proj

        def apply(res):
            proj.regen_apply(res)
            self.lbl_status.setText(f"✓ Đã tạo lại {len(res)} câu. Các câu còn lại dùng cache, không chạy lại.")
            if then:
                then()
        self.run_job(title, lambda: proj.regen_run(specs, self.rep, self.cancel, self._pcb), apply)

    # ------------------------------------------------------------ bản nghe thử: vá theo vùng thay đổi
    def schedule_mix(self, delay=250):
        if self.proj and self.pmix is not None:
            self._mix_timer.start(delay)

    def _start_mix(self):
        """Tính lại CHỈ vùng thời gian của các clip vừa đổi (luồng nền) rồi vá vào bộ đệm đang phát."""
        if not self.proj or self.pmix is None:
            return
        if self._mixjob and self._mixjob.isRunning():
            self._mix_again = True
            return
        clips = [copy.copy(c) for c in self.proj.clips]
        ranges, sig = self.pmix.diff(clips)
        if not ranges and self.pmix.bgm_loaded:
            self.lbl_mix.setText("🎧 bản nghe thử đã cập nhật")
            return
        pmix = self.pmix
        total = sum(b - a for a, b in ranges)
        self.lbl_mix.setText("⏳ cập nhật bản nghe thử…" if pmix.bgm_loaded else "⏳ dựng bản nghe thử lần đầu…")
        self._mixjob = Job(lambda: (pmix, sig, total, pmix.compute(clips, ranges, self.cancel_mix)), self)
        self._mixjob.done.connect(self._mix_done)
        self._mixjob.failed.connect(self._mix_failed)
        self._mixjob.start()

    def _mix_done(self, packed):
        pmix, sig, total, res = packed
        if pmix is not self.pmix:                       # dự án đã bị thay trong lúc tính
            return
        span = pmix.apply(res, sig)                     # vá bộ đệm trên luồng giao diện (vài ms)
        if span:
            self.lbl_mix.setText(f"🎧 đã cập nhật {total:.1f}s giọng ({fmt_t(span[0], False)}–{fmt_t(span[1], False)})")
        if self._mix_again:
            self._mix_again = False
            self.schedule_mix(80)

    def _mix_failed(self, msg):
        self.lbl_mix.setText("⚠ không dựng được bản nghe thử")
        self._on_log("Mix lỗi: " + msg.splitlines()[0])

    def _on_speed_toggle(self, on):
        sp = float(self.proj.cfg.get("speed", 1.0)) if (self.proj and on) else 1.0
        self.transport.set_rate(sp)

    # ------------------------------------------------------------ công việc nền chung
    def run_job(self, title, fn, on_done):
        if self.job is not None:
            QMessageBox.information(self, "Đang bận", "Một tác vụ khác đang chạy. Hãy đợi hoặc bấm Hủy.")
            return
        self.cancel.clear()
        self._job_cb = on_done
        self.lbl_status.setText(title)
        self.pbar.setValue(0)
        self.btn_cancel.setEnabled(True)
        self._set_busy(True)
        self.job = Job(fn, self)
        self.job.done.connect(self._job_done)
        self.job.failed.connect(self._job_failed)
        self.job.start()

    def _finish_job(self):
        self.job = None
        self.btn_cancel.setEnabled(False)
        self.pbar.setValue(0)
        self._set_busy(False)

    def _job_done(self, res):
        cb = self._job_cb
        self._finish_job()
        if cb:
            try:
                cb(res)
            except Exception as ex:
                QMessageBox.critical(self, "Lỗi", f"{ex}\n\n{traceback.format_exc()[-800:]}")

    def _job_failed(self, msg):
        self._finish_job()
        if msg == "__cancel__":
            self.lbl_status.setText("⛔ Đã hủy tác vụ.")
            return
        self._on_log(msg)
        self.lbl_status.setText("❌ " + msg.splitlines()[0])
        QMessageBox.critical(self, "Tác vụ thất bại", msg.splitlines()[0] + f"\n\nChi tiết đã ghi vào:\n{E.LOG_FILE}")

    def cancel_job(self):
        self.cancel.set()
        self.lbl_status.setText("⏳ Đang hủy…")

    def _set_busy(self, busy):
        self._busy_ui = busy
        for b in (self.btn_prev, self.btn_export, self.btn_regen):
            b.setEnabled(not busy and self.proj is not None)

    def _on_log(self, msg):
        self.log_box.appendPlainText(msg)

    def _on_status(self, msg):
        self.lbl_status.setText(msg)

    def _on_prog(self, f, label):
        self.pbar.setValue(int(max(0.0, min(1.0, f)) * 1000))

    def set_hint(self, t):
        self.lbl_hint.setText(t)

    def _update_enabled(self):
        has = self.proj is not None
        for b in self.tool_btns:
            b.setEnabled(has)
        for b in (self.btn_prev, self.btn_export, self.btn_save):
            b.setEnabled(has and (self.job is None or b is self.btn_save))
        if has:
            self.acts["undo"].setEnabled(self.proj.can_undo())
            self.acts["redo"].setEnabled(self.proj.can_redo())
            cs, ss = self.sel()
            self.acts["merge"].setEnabled(len(cs) >= 2 or len(ss) >= 2)

    # ------------------------------------------------------------ lưu / xuất
    def _autosave(self):
        if self.proj and self.proj.rev != self._last_auto_rev and self.proj.dirty:
            try:
                self.proj.save(self.proj.autosave_path(), mark_clean=False)
                self._last_auto_rev = self.proj.rev
                self.lbl_mix.setText(self.lbl_mix.text().split(" · ")[0] + " · tự lưu " + time.strftime("%H:%M:%S"))
            except Exception as ex:
                self._on_log(f"Tự lưu lỗi: {ex}")

    def save_project(self):
        if not self.proj:
            return
        self.proj.save()
        try:
            self.proj.autosave_path().unlink()
        except OSError:
            E.swallow("L1230")
        self.refresh_all(skip_inspector=True)
        self.lbl_status.setText(f"💾 Đã lưu dự án: {self.proj.project_path()}")

    def save_as(self):
        if not self.proj:
            return
        p, _ = QFileDialog.getSaveFileName(self, "Lưu dự án", str(self.proj.work_dir() / "project_copy.vtedit.json"), "Dự án (*.json)")
        if p:
            self.proj.save(p, mark_clean=False)

    def export_srt(self):
        if not self.proj:
            return
        p, _ = QFileDialog.getSaveFileName(self, "Xuất SRT", str(Path(self.proj.cfg["video"]).with_suffix(".srt")), "SRT (*.srt)")
        if p:
            with open(p, "w", encoding="utf-8") as f:
                f.write(E.cues_to_srt(self.proj.sub_cues()))

    def send_to_app(self):
        if not self.proj:
            return
        self.proj.write_export()
        QMessageBox.information(self, "Đã gửi", "Phụ đề đã được ghi để app chính nạp lại.\n"
                                "Trong app chính bấm '📥 Nạp phụ đề từ Editor' (hoặc đóng Editor để app tự hỏi).\n\n"
                                "Lưu ý: vị trí/tốc độ từng giọng chỉ được giữ khi xuất video ngay từ Editor.")

    def import_srt(self):
        if not self.proj:
            return
        p, _ = QFileDialog.getOpenFileName(self, "Nhập SRT", "", "SRT (*.srt);;Tất cả (*.*)")
        if not p:
            return
        try:
            cues = self._read_srt(p)
        except Exception as ex:
            return QMessageBox.warning(self, "SRT", str(ex))
        proj = self.proj
        self.run_job("Hợp nhất SRT (giữ chỉnh sửa tay, chỉ tạo lại câu đổi)…",
                     lambda: proj.merge_from_cues(cues, self.rep, self.cancel, self._pcb), self._attach)

    def run_demucs(self):
        if not self.proj:
            return
        proj = self.proj

        def done(res):
            self.lbl_status.setText("✓ Đã có nhạc nền." if res[0] else "Không tách được nhạc nền (đã tắt âm thanh gốc).")
            if self.pmix is not None:
                self.pmix.bgm_loaded = False            # nạp lại nhạc nền vào bộ đệm nghe thử
            self.schedule_mix(30)
        self.run_job("Demucs đang tách nhạc nền…", lambda: proj.ensure_bgm(self.rep, self.cancel, self._pcb), done)

    def _snapshot_for_render(self):
        return [copy.copy(c) for c in self.proj.clips], [copy.copy(s) for s in self.proj.subs]

    def render_preview_segment(self):
        if not self.proj or self.job:
            return
        cs, ss = self.sel()
        opts = ["5 giây từ playhead", "10 giây từ playhead", "20 giây từ playhead", "30 giây từ playhead"]
        if cs:
            opts.insert(0, "Các câu đã chọn (+1 giây hai đầu)")
        item, ok = QInputDialog.getItem(self, "Render thử", "Đoạn cần render thử:", opts, 0, False)
        if not ok:
            return
        d = self.proj.duration
        if item.startswith("Các câu"):
            t0, t1 = max(0.0, min(c.a_start for c in cs) - 1), min(d, max(c.a_end for c in cs) + 1)
        else:
            t0 = self.transport.t
            t1 = min(d, t0 + float(item.split()[0]))
        if t1 - t0 < 0.5:
            return QMessageBox.information(self, "Render thử", "Đoạn quá ngắn. Hãy đặt playhead xa cuối video hơn.")
        for f in self.proj.work_dir().glob("preview_seg_*.mp4"):
            try:
                f.unlink()
            except OSError:
                E.swallow("L1308")
        out = self.proj.work_dir() / f"preview_seg_{int(time.time())}.mp4"
        clips, subs, proj = *self._snapshot_for_render(), self.proj

        def done(path):
            self.lbl_status.setText(f"🎬 Render thử xong: {Path(path).name}")
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        self.run_job(f"Render thử {fmt_t(t0, False)} → {fmt_t(t1, False)}…",
                     lambda: proj.render_out(clips, subs, self.rep, self.cancel, self._pcb, (t0, t1), out), done)

    def export_video(self):
        if not self.proj or self.job:
            return
        if self.proj.dirty and QMessageBox.question(self, "Xuất video", "Dự án có thay đổi chưa lưu. Lưu rồi xuất?") == QMessageBox.Yes:
            self.save_project()
        specs = self.proj.regen_specs()
        if specs:
            return self._regen(specs, f"Tạo lại giọng {len(specs)} câu trước khi xuất…", then=self._do_export)
        self._do_export()

    def _do_export(self):
        clips, subs, proj = *self._snapshot_for_render(), self.proj

        def done(path):
            self.lbl_status.setText(f"🎉 Xuất video thành công: {Path(path).name}")
            QMessageBox.information(self, "Hoàn tất", f"Đã lưu:\n{path}")
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent)))
        self.run_job("Đang render video hoàn chỉnh…",
                     lambda: proj.render_out(clips, subs, self.rep, self.cancel, self._pcb), done)

    # ------------------------------------------------------------ đóng
    def confirm_discard(self):
        if self.proj and self.proj.dirty:
            r = QMessageBox.question(self, "Chưa lưu", "Dự án có thay đổi chưa lưu. Lưu trước khi tiếp tục?",
                                     QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if r == QMessageBox.Cancel:
                return False
            if r == QMessageBox.Save:
                self.save_project()
        return True

    def closeEvent(self, e):
        if self.job is not None:
            if QMessageBox.question(self, "Đang xử lý", "Tác vụ đang chạy. Hủy và thoát?") != QMessageBox.Yes:
                return e.ignore()
            self.cancel.set()
            self.job.wait(4000)
        if not self.confirm_discard():
            return e.ignore()
        if self.proj:
            try:
                self.proj.write_export()
            except Exception:
                E.swallow("L1361")
        self.cancel_mix.set()
        if self._thumbjob:
            self._thumbjob.stop = True
            self._thumbjob.wait(1500)
        if self._mixjob and self._mixjob.isRunning():
            self._mixjob.wait(3000)
        self.transport.shutdown()
        e.accept()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?")
    ap.add_argument("--launch", help="file JSON do app chính tạo (cấu hình + phụ đề hiện tại)")
    args = ap.parse_args()
    E.install_excepthooks()
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    win = EditorWindow()
    win.show()
    QTimer.singleShot(150, lambda: win.startup(args))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt, QPoint, QPointF
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import editor_core as K
import editor_window as W
import editor_timeline as T

E = K.E


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(W.STYLE)
    return app


def pump(app, s=0.3, until=None):
    t = time.time()
    while time.time() - t < s:
        app.processEvents()
        time.sleep(0.01)
        if until and until():
            break


@pytest.fixture
def win(qapp, make_project):
    w = W.EditorWindow()
    w.resize(1500, 900)
    w.show()
    w._attach(make_project())
    pump(qapp, 10.0, lambda: w.pmix.bgm_loaded and not (w._mixjob and w._mixjob.isRunning()))
    yield w
    w.proj.dirty = False                      # tránh hộp thoại 'chưa lưu' chặn lúc đóng cửa sổ
    w.transport.shutdown()
    w.close()


def test_window_loads_and_builds_preview_buffer(win):
    assert len(win.proj.clips) == 5 and win.pmix.bgm_loaded and win.pmix.rev >= 1
    assert win.timeline.items_v and win.model.rowCount() == 5


def test_drag_vertically_moves_clip_to_lane_2(win, qapp):
    tl, P = win.timeline, win.proj
    c = P.clips_sorted()[1]
    it = tl.items_v[c.id]
    start = it.scenePos() + QPointF(it.boundingRect().width() / 2, 10)
    vp = tl.viewport()
    p0 = tl.mapFromScene(start)
    QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, p0)
    for dy in range(6, T.LANE_H + 8, 6):
        QTest.mouseMove(vp, p0 + QPoint(0, dy))
    QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, p0 + QPoint(0, T.LANE_H + 6))
    pump(qapp, 0.2)
    assert P.clip(c.id).track == 1
    assert abs(P.clip(c.id).start - c.start) < 0.05                          # chỉ đổi làn, không trôi theo thời gian
    P.undo()
    assert P.clip(c.id).track == 0


def test_issues_tab_lists_and_fixes(win, qapp):
    P = win.proj
    cs = P.clips_sorted()
    assert win.issue_list.count() == 0 and "Không phát hiện" in win.lbl_issue.text()
    P.move_to({cs[1].id: cs[0].start + 0.3})
    P.set_fields([cs[2].id], "x", speed=1.6)
    pump(qapp, 0.1)
    assert win.issue_list.count() >= 2 and "Gợi ý sửa (" in win.left_tabs.tabText(1)
    win.fix_all_issues()
    pump(qapp, 0.1)
    assert win.issue_list.count() == 0 and P.overlaps() == set()


def test_issue_click_selects_and_seeks(win, qapp):
    P = win.proj
    cs = P.clips_sorted()
    P.set_fields([cs[3].id], "x", speed=1.6)
    pump(qapp, 0.1)
    win._issue_clicked(win.issue_list.item(0))
    assert cs[3].id in win.timeline.selected_ids()[0] and abs(win.transport.t - cs[3].start) < 0.01


def test_replace_dialog_replaces_and_saves_glossary(win, qapp):
    P = win.proj
    d = W.ReplaceDialog(win)
    d.ed_find.setText("câu số")
    assert "Khớp: 5" in d.lbl_count.text()
    d.ed_repl.setText("dòng số")
    d.cb_scope.setCurrentIndex(0)                                            # chỉ phụ đề
    d.do_replace()
    assert all("dòng số" in s.text for s in P.subs) and not any(c.dirty for c in P.clips)
    d.ed_gloss.setPlainText("video => phim\nthử nghiệm -> kiểm tra\ndòng không hợp lệ")
    d.do_glossary()
    assert P.glossary == [["video", "phim"], ["thử nghiệm", "kiểm tra"]]
    assert all("phim" in s.text and "kiểm tra" in s.text for s in P.subs)


def test_large_project_is_virtualised(qapp, video):
    cfg = K.default_cfg(video)
    cfg["info"] = dict(cfg["info"], duration=3600.0)
    cfg["audio_mode"] = E.MODE_MUTE
    import tempfile, os
    wav = os.path.join(tempfile.mkdtemp(), "v.wav")
    E.write_wav_mono(wav, (0.3 * np.sin(np.arange(K.SR) / 20)).astype(np.float32), K.SR)
    clips = [K.VClip(id=f"v{i:04d}", text="câu", src=wav, src_dur=1.0, src_in=0, src_out=1.0, start=i * 1.2, sub_id=f"s{i:04d}") for i in range(3000)]
    subs = [K.SClip(id=f"s{i:04d}", text="câu", start=i * 1.2, end=i * 1.2 + 1.0, vid=f"v{i:04d}") for i in range(3000)]
    w = W.EditorWindow()
    w.resize(1500, 900)
    w.show()
    try:
        w._attach(K.Project(cfg, clips, subs))
        tl = w.timeline
        assert tl.in_overview and not tl.items_v                             # zoom xa: một item duy nhất vẽ 6000 khối
        tl.set_zoom(60.0, 1800.0, 700)
        pump(qapp, 0.2)
        assert not tl.in_overview and 0 < len(tl.items_v) < 200              # zoom gần: chỉ vài chục item thật
        w.select_all()
        assert len(tl.sel_v) == 3000                                         # chọn theo ID, không phụ thuộc item có mặt
        t0 = time.time()
        sb = tl.horizontalScrollBar()
        for v in range(0, sb.maximum(), 4000):
            sb.setValue(v)
            qapp.processEvents()
        assert time.time() - t0 < 20                                         # cuộn qua cả giờ video (trước kia hàng trăm giây)
        assert len(tl.items_v) < 400
    finally:
        w.proj.dirty = False
        w.transport.shutdown()
        w.close()

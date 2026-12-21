# -*- coding: utf-8 -*-
import copy
import threading

import numpy as np
import pytest
import editor_core as K

E = K.E
SR = K.SR


def sync_mix(P):
    m = K.PreviewMix(P)
    cl = [copy.copy(c) for c in P.clips]
    r, sig = m.diff(cl)
    m.apply(m.compute(cl, r), sig)
    return m


# ------------------------------------------------------------------ mô hình & lịch sử
def test_split_merge_undo_redo(make_project):
    P = make_project()
    c0 = P.clips_sorted()[0]
    orig_out, orig_start = c0.src_out, c0.start
    nid = P.split_clip(c0.id, c0.a_start + 0.5)
    assert nid and len(P.clips) == 6 and P.clip(c0.id).src_out < orig_out
    P.undo()
    assert len(P.clips) == 5 and P.clip(c0.id).src_out == orig_out
    P.redo()
    assert len(P.clips) == 6
    keep = P.merge_clips([c0.id, nid])                         # ghép lại phần cùng nguồn: lossless
    assert keep and len(P.clips) == 5
    assert abs(P.clip(keep).src_out - orig_out) < 1e-9 and abs(P.clip(keep).start - orig_start) < 1e-9


def test_regen_only_touches_changed_clip(make_project, fake_tts, rep):
    P = make_project()
    c = P.clips_sorted()[2]
    P.set_clip_text(c.id, "Nội dung hoàn toàn mới")
    fake_tts.clear()
    specs = P.regen_specs()
    assert [s["id"] for s in specs] == [c.id]
    P.regen_apply(P.regen_run(specs, rep, threading.Event()))
    assert fake_tts == ["Nội dung hoàn toàn mới"] and not P.clip(c.id).dirty


def test_save_load_roundtrip_keeps_glossary_and_lane(make_project, tmp_path):
    P = make_project()
    P.glossary = [["Tào Tháo", "Tào Tháo"], ["abc", "xyz"]]
    P.set_fields([P.clips[0].id], "x", track=1)
    path = tmp_path / "p.json"
    P.save(path, mark_clean=False)
    Q = K.Project.load(path)
    assert Q.glossary == P.glossary and Q.clips[0].track == 1 and len(Q.subs) == 5


def test_merge_from_cues_keeps_manual_edits(make_project, rep):
    P = make_project()
    c = P.clips_sorted()[0]
    P.move_to({c.id: c.start + 0.4})                          # chỉnh tay câu 1
    moved_start = P.clip(c.id).start
    cues = P.export_cues()
    cues[3]["text"] = "Dòng số bốn đã đổi"
    R = P.merge_from_cues(cues, rep, threading.Event())
    kept = {x.id for x in R.clips} & {x.id for x in P.clips}
    assert len(R.clips) == 5 and len(kept) == 4                # 4 câu giữ nguyên, 1 câu mới
    assert c.id in kept and R.clip(c.id).start == moved_start  # chỉnh sửa tay không mất
    new_clip = [x for x in R.clips if x.id not in kept][0]
    assert "đã đổi" in new_clip.text and new_clip.src          # câu đổi được tạo giọng mới


# ------------------------------------------------------------------ làn giọng & gợi ý sửa
def test_overlap_is_per_lane(make_project):
    P = make_project()
    a, b = P.clips_sorted()[:2]
    P.move_to({b.id: a.start + 0.3})
    assert b.id in P.overlaps()
    P.set_fields([b.id], "đổi làn", track=1)
    assert P.overlaps() == set()                              # khác làn thì không tính là chồng


def test_analyze_finds_each_kind(make_project):
    P = make_project()
    cs = P.clips_sorted()
    P.move_to({cs[1].id: cs[0].start + 0.3})                  # chồng
    P.set_fields([cs[2].id], "nhanh", speed=1.5)              # quá nhanh
    P.set_clip_text(cs[3].id, "Đã sửa chữ")                    # cần tạo lại
    s = P.sub(cs[4].sub_id)
    P.set_sub_times({s.id: (s.start + 1.0, s.end + 1.0)})     # lệch giọng
    kinds = {i["kind"] for i in P.analyze()}
    assert {"overlap", "fast", "dirty", "desync"} <= kinds


def test_fix_overlap_prefers_second_lane_without_shifting_others(make_project):
    P = make_project()
    cs = P.clips_sorted()
    later_start = cs[3].start
    P.move_to({cs[1].id: cs[0].start + 0.3})
    n = P.fix_issues([i for i in P.analyze() if i["kind"] == "overlap"])
    assert n == 1 and P.clip(cs[1].id).track == 1             # sang làn 2
    assert P.clip(cs[3].id).start == later_start               # các câu sau không bị trôi
    assert not [i for i in P.analyze() if i["kind"] == "overlap"]


def test_fix_overlap_pushes_when_no_lane_free(make_project):
    P = make_project()
    cs = P.clips_sorted()
    P.set_fields([cs[2].id], "x", track=1)
    P.move_to({cs[1].id: cs[0].start + 0.3, cs[2].id: cs[0].start + 0.3})   # cả hai làn đều đã bị chiếm
    P.fix_issues(P.analyze())
    assert P.overlaps() == set()


def test_fix_fast_and_desync_and_subshort(make_project):
    P = make_project()
    cs = P.clips_sorted()
    P.set_fields([cs[0].id], "x", speed=1.6)
    s = P.sub(cs[1].sub_id)
    P.set_sub_times({s.id: (s.start + 1.0, s.end + 1.0)})
    s2 = P.sub(cs[2].sub_id)
    P.set_sub_times({s2.id: (s2.start, s2.start + 0.5)})      # chữ dài trong 0,5s
    P.fix_issues(P.analyze(), "test")
    kinds = {i["kind"] for i in P.analyze()}
    assert not kinds & {"fast", "desync", "subshort", "overlap"}
    assert P.clip(cs[0].id).speed <= K.FAST_LIMIT + 1e-9


def test_dirty_is_not_auto_fixable(make_project):
    P = make_project()
    P.set_clip_text(P.clips[0].id, "chữ mới")
    it = [i for i in P.analyze() if i["kind"] == "dirty"][0]
    assert it["fix"] is False and P.fix_issues([it]) == 0


# ------------------------------------------------------------------ tìm & thay thế
def test_replace_scopes_case_and_whole_word(make_project):
    P = make_project(text="Tào Tháo và tào tháo gặp Tào Thảo số {i}")
    assert P.count_matches("tào tháo", "sub") == 10                         # không phân biệt hoa thường
    assert P.count_matches("tào tháo", "sub", case=True) == 5
    assert P.count_matches("Tào Th", "sub", whole=True) == 0               # chỉ khớp nguyên từ
    r = P.replace_text([("Tào Tháo", "Tào Mạnh Đức")], scope="sub")
    assert r == {"sub": 10, "voice": 0}
    assert all(not c.dirty for c in P.clips)                                # chỉ phụ đề: giọng không cần tạo lại
    r = P.replace_text([("Mạnh Đức", "Tháo")], scope="voice")
    assert r["voice"] == 0                                                  # giọng đọc chưa từng đổi sang "Mạnh Đức"


def test_replace_voice_marks_dirty_and_keeps_tag_and_single_undo(make_project):
    P = make_project(text="[nữ] Xin chào câu {i}")
    before = len(P.history.items)
    r = P.replace_text([("Xin chào", "Chào bạn"), ("câu", "dòng")], scope="both")
    assert r["voice"] == 10 and all(c.dirty and c.text.startswith("[nữ] ") for c in P.clips)
    assert len(P.history.items) == before + 1                               # nhiều quy tắc = một bước hoàn tác
    P.undo()
    assert all("Xin chào" in c.text and not c.dirty for c in P.clips)


# ------------------------------------------------------------------ bộ đệm nghe thử
def test_preview_patch_equals_full_rebuild(make_project):
    P = make_project(mode=E.MODE_KEEP)
    M = sync_mix(P)
    cs = P.clips_sorted()
    P.move_to({cs[1].id: cs[1].start + 0.7})
    P.set_fields([cs[2].id], "x", speed=1.4, volume=0.6)
    P.delete_clips([cs[4].id])
    P.split_clip(cs[0].id, cs[0].a_start + 0.5)
    cl = [copy.copy(c) for c in P.clips]
    r, sig = M.diff(cl)
    M.apply(M.compute(cl, r), sig)
    n = int((P.duration + 2) * SR)
    assert float(np.abs(M.read(0, n) - sync_mix(P).read(0, n)).max()) < 2e-3
    assert M.diff([copy.copy(c) for c in P.clips])[0] == []                # không đổi gì -> không tính lại


def test_preview_patch_scales_to_many_clips(video):
    import time
    cfg = K.default_cfg(video)
    cfg["info"] = dict(cfg["info"], duration=3600.0)
    cfg["audio_mode"] = E.MODE_MUTE
    import tempfile, os
    wav = os.path.join(tempfile.mkdtemp(), "v.wav")
    E.write_wav_mono(wav, (0.3 * np.sin(np.arange(SR) / 20)).astype(np.float32), SR)
    clips = [K.VClip(id=f"v{i}", text="x", src=wav, src_dur=1.0, src_in=0, src_out=1.0, start=i * 1.2) for i in range(3000)]
    P = K.Project(cfg, clips, [])
    t = time.time()
    M = sync_mix(P)
    assert time.time() - t < 20                                             # trước đây ~11s CHỈ cho phần tính (O(N²))
    P.shift(["v1500"], 0.3, "x")
    cl = [copy.copy(c) for c in P.clips]
    t = time.time()
    r, sig = M.diff(cl)
    M.apply(M.compute(cl, r), sig)
    assert sum(b - a for a, b in r) < 4 and time.time() - t < 3


@pytest.mark.parametrize("rate", [0.8, 1.05, 1.25])
def test_stretcher_keeps_pitch(make_project, rate):
    P = make_project()
    M = K.PreviewMix(P)
    t = np.arange(M.n) / SR
    M.voice[:] = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float16)
    st = K.Stretcher(M)
    st.reset(2 * SR, rate)
    out = np.concatenate([st.pull(2400) for _ in range(20)])
    f = np.argmax(np.abs(np.fft.rfft(out * np.hanning(out.size)))) * SR / out.size
    assert abs(f - 440) < 6
    assert abs((st.nom - 2 * SR) / SR - 2 * rate) < 0.05                    # 2s đầu ra tiêu thụ ~2*rate giây nguồn

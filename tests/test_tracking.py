from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from sqlmodel import Session

from pbs_lifeguarding.models import CanonicalEvent, ClickMarker, ExpertSession, Video
from pbs_lifeguarding.providers.grounding import HeuristicGroundingProvider
from pbs_lifeguarding.providers.tracking import InterpolatedTrackingProvider
from pbs_lifeguarding.services.tracking import resolve_hybrid_seed


def _seed_video_and_event(
    db: Session,
    *,
    with_click: bool = False,
) -> tuple[Video, CanonicalEvent]:
    video = Video(
        filename="pool_track.mp4",
        sha256=("c" if with_click else "d") * 64,
        raw_path="data/raw/ccc.mp4",
        width=1280,
        height=720,
        fps=30.0,
        frame_count=150,
        duration_s=5.0,
    )
    db.add(video)
    db.commit()
    db.refresh(video)
    assert video.id is not None

    if with_click:
        sess = ExpertSession(video_id=video.id, expert_name="exp_01")
        db.add(sess)
        db.commit()
        db.refresh(sess)
        assert sess.id is not None
        db.add(
            ClickMarker(
                session_id=sess.id,
                x_norm=0.45,
                y_norm=0.52,
                video_time_s=2.0,
                recording_ms=2000,
                note="boy in blue shorts",
            )
        )
        db.commit()

    ev = CanonicalEvent(
        video_id=video.id,
        canonical_label="boy in blue shorts drowning",
        category="drowning",
        start_time_s=1.5,
        end_time_s=3.5,
        expert_count=2,
        total_experts=2,
        agreement_score=1.0,
    )
    db.add(ev)
    db.commit()
    db.refresh(ev)
    return video, ev


def test_hybrid_seed_priority_manual_clicks_vlm(db_session: Session) -> None:
    """Seed priority: manual_seed > expert ClickMarkers > VLM grounding fallback."""
    grounding = HeuristicGroundingProvider()

    video_no_clicks, ev_no_clicks = _seed_video_and_event(db_session, with_click=False)
    assert video_no_clicks.id is not None

    # 1. Explicit manual seed wins
    source_m, box_m, frame_m = resolve_hybrid_seed(
        db_session,
        video=video_no_clicks,
        event=ev_no_clicks,
        grounding_provider=grounding,
        manual_seed=(0.2, 0.3, 0.1, 0.2, 45),
    )
    assert source_m == "manual"
    assert frame_m == 45
    assert box_m == (0.2, 0.3, 0.1, 0.2)

    # 2. VLM fallback when no clicks exist
    source_v, box_v, frame_v = resolve_hybrid_seed(
        db_session,
        video=video_no_clicks,
        event=ev_no_clicks,
        grounding_provider=grounding,
    )
    assert source_v == "vlm_proposal"
    assert 0.0 <= box_v[0] <= 1.0
    assert frame_v >= 0

    # 3. Expert clicks win over VLM fallback
    video_clicks, ev_clicks = _seed_video_and_event(db_session, with_click=True)
    source_c, box_c, frame_c = resolve_hybrid_seed(
        db_session,
        video=video_clicks,
        event=ev_clicks,
        grounding_provider=grounding,
    )
    assert source_c == "expert_clicks"
    assert frame_c == 60
    assert 0.0 <= box_c[0] <= 1.0


def test_bidirectional_tracking_and_api_lifecycle(
    api_client: TestClient,
    synthetic_mp4: Path,
) -> None:
    """Generate full-video & windowed tracks, correct keyframes, and safely delete track."""
    with synthetic_mp4.open("rb") as f:
        vid_resp = api_client.post(
            "/api/videos/upload",
            files={"file": ("track_clip.mp4", f, "video/mp4")},
            data={"normalize_cfr": "false"},
        )
    assert vid_resp.status_code == 201
    video_id = vid_resp.json()["id"]

    engine = api_client.app.state.engine  # type: ignore[union-attr]
    api_client.app.state.grounding_provider = HeuristicGroundingProvider()  # type: ignore[union-attr]
    api_client.app.state.tracking_provider = InterpolatedTrackingProvider()  # type: ignore[union-attr]

    with Session(engine) as db:
        ev = CanonicalEvent(
            video_id=video_id,
            canonical_label="boy in blue shorts drowning",
            category="drowning",
            start_time_s=0.1,
            end_time_s=0.3,
            expert_count=2,
            total_experts=2,
            agreement_score=1.0,
        )
        db.add(ev)
        db.commit()
        db.refresh(ev)
        event_id = ev.id

    # Generate full-video track
    gen_resp = api_client.post(
        f"/api/videos/{video_id}/tracks/generate",
        json={"event_id": event_id, "label": "boy in blue shorts", "full_video": True},
    )
    assert gen_resp.status_code == 201
    track_payload = gen_resp.json()
    track_id = track_payload["track"]["id"]
    keyframes = track_payload["keyframes"]
    assert len(keyframes) >= 2
    assert keyframes[0]["frame_idx"] == 0
    assert keyframes[-1]["frame_idx"] == 14
    for kf in keyframes:
        assert 0.0 <= kf["x_norm"] <= 1.0
        assert 0.0 <= kf["y_norm"] <= 1.0
        assert 0.0 <= kf["w_norm"] <= 1.0
        assert 0.0 <= kf["h_norm"] <= 1.0

    # List & get
    list_resp = api_client.get(f"/api/videos/{video_id}/tracks")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1

    get_resp = api_client.get(f"/api/tracks/{track_id}")
    assert get_resp.status_code == 200
    assert len(get_resp.json()["keyframes"]) == len(keyframes)

    # Re-propagate with positive/negative correction points
    corr_resp = api_client.post(
        f"/api/tracks/{track_id}/correct",
        json={
            "points": [
                {"frame_idx": 7, "x_norm": 0.62, "y_norm": 0.48, "label": 1},
                {"frame_idx": 7, "x_norm": 0.10, "y_norm": 0.10, "label": 0},
            ]
        },
    )
    assert corr_resp.status_code == 200
    updated_kfs = corr_resp.json()["keyframes"]
    mid_kf = min(updated_kfs, key=lambda k: abs(k["frame_idx"] - 7))
    assert abs((mid_kf["x_norm"] + mid_kf["w_norm"] / 2.0) - 0.62) < 0.08

    # Delete track clears CanonicalEvent.track_id safely when unlocked, but rejects if locked
    with Session(engine) as db:
        ev_lock = db.get(CanonicalEvent, event_id)
        assert ev_lock is not None
        ev_lock.is_locked = True
        db.add(ev_lock)
        db.commit()

    assert api_client.delete(f"/api/tracks/{track_id}").status_code == 409

    with Session(engine) as db:
        ev_unlock = db.get(CanonicalEvent, event_id)
        assert ev_unlock is not None
        ev_unlock.is_locked = False
        db.add(ev_unlock)
        db.commit()

    del_resp = api_client.delete(f"/api/tracks/{track_id}")
    assert del_resp.status_code == 204
    assert api_client.get(f"/api/tracks/{track_id}").status_code == 404
    with Session(engine) as db:
        refreshed_ev = db.get(CanonicalEvent, event_id)
        assert refreshed_ev is not None
        assert refreshed_ev.track_id is None

    # Cross-video / missing event_id rejected
    assert (
        api_client.post(
            f"/api/videos/{video_id}/tracks/generate",
            json={"event_id": 99999, "label": "missing"},
        ).status_code
        == 404
    )


def test_upsert_and_delete_track_keyframe_api(
    api_client: TestClient,
    synthetic_mp4: Path,
) -> None:
    """PUT and DELETE /api/tracks/{track_id}/keyframes/{frame_idx} enforce validation."""
    with synthetic_mp4.open("rb") as f:
        vid_resp = api_client.post(
            "/api/videos/upload",
            files={"file": ("kf_edit_clip.mp4", f, "video/mp4")},
            data={"normalize_cfr": "false"},
        )
    assert vid_resp.status_code == 201
    video_id = vid_resp.json()["id"]

    api_client.app.state.grounding_provider = HeuristicGroundingProvider()  # type: ignore[union-attr]
    api_client.app.state.tracking_provider = InterpolatedTrackingProvider()  # type: ignore[union-attr]

    gen_resp = api_client.post(
        f"/api/videos/{video_id}/tracks/generate",
        json={"label": "swimmer", "full_video": True},
    )
    assert gen_resp.status_code == 201
    track_id = gen_resp.json()["track"]["id"]

    # Insert new keyframe at frame 5
    put_resp = api_client.put(
        f"/api/tracks/{track_id}/keyframes/5",
        json={"x_norm": 0.25, "y_norm": 0.30, "w_norm": 0.15, "h_norm": 0.20, "visible": True},
    )
    assert put_resp.status_code == 200
    kf = put_resp.json()
    assert kf["track_id"] == track_id
    assert kf["frame_idx"] == 5
    assert kf["x_norm"] == 0.25
    assert kf["y_norm"] == 0.30
    assert kf["w_norm"] == 0.15
    assert kf["h_norm"] == 0.20
    assert kf["visible"] is True

    # Update same keyframe to visible=False with new box
    upd_resp = api_client.put(
        f"/api/tracks/{track_id}/keyframes/5",
        json={"x_norm": 0.50, "y_norm": 0.40, "w_norm": 0.20, "h_norm": 0.25, "visible": False},
    )
    assert upd_resp.status_code == 200
    kf2 = upd_resp.json()
    assert kf2["id"] == kf["id"]
    assert kf2["x_norm"] == 0.50
    assert kf2["visible"] is False

    # Out-of-range coords rejected with 422
    assert (
        api_client.put(
            f"/api/tracks/{track_id}/keyframes/5",
            json={"x_norm": 1.5, "y_norm": 0.2, "w_norm": 0.1, "h_norm": 0.1, "visible": True},
        ).status_code
        == 422
    )
    assert (
        api_client.put(
            f"/api/tracks/{track_id}/keyframes/5",
            json={"x_norm": 0.2, "y_norm": 0.2, "w_norm": 0.0, "h_norm": 0.1, "visible": True},
        ).status_code
        == 422
    )

    # Missing track -> 404
    assert (
        api_client.put(
            "/api/tracks/99999/keyframes/5",
            json={"x_norm": 0.2, "y_norm": 0.2, "w_norm": 0.1, "h_norm": 0.1, "visible": True},
        ).status_code
        == 404
    )
    assert api_client.delete("/api/tracks/99999/keyframes/5").status_code == 404

    # Delete keyframe at frame 5 -> 204, second delete -> 404
    assert api_client.delete(f"/api/tracks/{track_id}/keyframes/5").status_code == 204
    assert api_client.delete(f"/api/tracks/{track_id}/keyframes/5").status_code == 404


def test_interpolated_tracker_preserves_pinned_keyframes_and_visibility() -> None:
    """InterpolatedTrackingProvider preserves pinned_keyframes including visible=False."""
    from pbs_lifeguarding.providers.tracking import TrackedFrameBox, TrackSeedPoint

    provider = InterpolatedTrackingProvider()
    pinned = [
        TrackedFrameBox(
            frame_idx=0,
            video_time_s=0.0,
            x_norm=0.1,
            y_norm=0.1,
            w_norm=0.2,
            h_norm=0.2,
            visible=True,
        ),
        TrackedFrameBox(
            frame_idx=6,
            video_time_s=0.2,
            x_norm=0.4,
            y_norm=0.4,
            w_norm=0.2,
            h_norm=0.2,
            visible=False,
        ),
        TrackedFrameBox(
            frame_idx=12,
            video_time_s=0.4,
            x_norm=0.6,
            y_norm=0.5,
            w_norm=0.2,
            h_norm=0.2,
            visible=True,
        ),
    ]
    out = provider.track_bidirectional(
        Path("unused.mp4"),
        fps=30.0,
        start_frame=0,
        end_frame=12,
        anchor_frame=0,
        anchor_box=(0.1, 0.1, 0.2, 0.2),
        correction_points=[TrackSeedPoint(frame_idx=10, x_norm=0.7, y_norm=0.6, label=1)],
        pinned_keyframes=pinned,
        sample_fps=10.0,
    )
    by_frame = {b.frame_idx: b for b in out}
    assert by_frame[6].visible is False
    assert by_frame[12].x_norm == 0.6
    assert by_frame[12].visible is True


def test_opencv_csrt_provider_tracks_with_mocked_cv2(
    synthetic_mp4: Path,
    monkeypatch: object,
) -> None:
    """OpenCvCsrtTrackingProvider decodes frames with PyAV and tracks bi-directionally."""
    import sys
    import types

    from pbs_lifeguarding.providers.tracking import OpenCvCsrtTrackingProvider, TrackedFrameBox

    class _FakeTracker:
        def __init__(self) -> None:
            self._box: tuple[int, int, int, int] = (0, 0, 10, 10)

        def init(self, _frame: object, box: tuple[int, int, int, int]) -> bool:
            self._box = box
            return True

        def update(self, _frame: object) -> tuple[bool, tuple[float, float, float, float]]:
            x, y, w, h = self._box
            self._box = (x + 2, y + 1, w, h)
            return True, (float(self._box[0]), float(self._box[1]), float(w), float(h))

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.TrackerCSRT_create = _FakeTracker  # type: ignore[attr-defined]
    fake_cv2.COLOR_RGB2BGR = 4  # type: ignore[attr-defined]
    fake_cv2.cvtColor = lambda img, _code: img  # type: ignore[attr-defined]

    class _FakeArray:
        shape = (240, 320, 3)

    class _FakeFrame:
        def to_ndarray(self, format: str = "rgb24") -> _FakeArray:
            _ = format
            return _FakeArray()

    class _FakeContainer:
        def __enter__(self) -> _FakeContainer:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def decode(self, video: int = 0) -> list[_FakeFrame]:
            _ = video
            return [_FakeFrame() for _ in range(15)]

    import av as _av

    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)  # type: ignore[attr-defined]
    monkeypatch.setattr(_av, "open", lambda _path: _FakeContainer())  # type: ignore[attr-defined]

    provider = OpenCvCsrtTrackingProvider()
    pinned = [
        TrackedFrameBox(
            frame_idx=7,
            video_time_s=round(7 / 30.0, 4),
            x_norm=0.25,
            y_norm=0.25,
            w_norm=0.20,
            h_norm=0.20,
            visible=True,
        )
    ]
    out = provider.track_bidirectional(
        synthetic_mp4,
        fps=30.0,
        start_frame=0,
        end_frame=14,
        anchor_frame=7,
        anchor_box=(0.25, 0.25, 0.20, 0.20),
        pinned_keyframes=pinned,
        sample_fps=15.0,
    )
    assert len(out) >= 3
    by_frame = {b.frame_idx: b for b in out}
    assert by_frame[7].x_norm == 0.25
    assert by_frame[7].y_norm == 0.25
    for b in out:
        assert 0.0 <= b.x_norm <= 1.0
        assert 0.0 <= b.y_norm <= 1.0
        assert 0.0 < b.w_norm <= 1.0
        assert 0.0 < b.h_norm <= 1.0


def test_repropagate_preserves_keyframes_and_retrack_api(
    api_client: TestClient,
    synthetic_mp4: Path,
) -> None:
    """POST /correct preserves pinned keyframes; POST /retrack re-runs from keyframes."""
    with synthetic_mp4.open("rb") as f:
        vid_resp = api_client.post(
            "/api/videos/upload",
            files={"file": ("retrack_clip.mp4", f, "video/mp4")},
            data={"normalize_cfr": "false"},
        )
    assert vid_resp.status_code == 201
    video_id = vid_resp.json()["id"]

    api_client.app.state.grounding_provider = HeuristicGroundingProvider()  # type: ignore[union-attr]
    api_client.app.state.tracking_provider = InterpolatedTrackingProvider()  # type: ignore[union-attr]

    gen_resp = api_client.post(
        f"/api/videos/{video_id}/tracks/generate",
        json={"label": "runner", "full_video": True},
    )
    assert gen_resp.status_code == 201
    track_id = gen_resp.json()["track"]["id"]

    # Pin a manual keyframe at frame 2 with a distinct position
    put_resp = api_client.put(
        f"/api/tracks/{track_id}/keyframes/2",
        json={"x_norm": 0.12, "y_norm": 0.15, "w_norm": 0.18, "h_norm": 0.22, "visible": True},
    )
    assert put_resp.status_code == 200

    # Apply a correction at frame 12 -> frame 2 manual keyframe must be preserved
    corr_resp = api_client.post(
        f"/api/tracks/{track_id}/correct",
        json={"points": [{"frame_idx": 12, "x_norm": 0.70, "y_norm": 0.65, "label": 1}]},
    )
    assert corr_resp.status_code == 200
    kfs_after_corr = {k["frame_idx"]: k for k in corr_resp.json()["keyframes"]}
    assert 2 in kfs_after_corr
    assert kfs_after_corr[2]["x_norm"] == 0.12

    # POST /retrack -> 200, invalid provider -> 422, missing track -> 404
    retrack_resp = api_client.post(f"/api/tracks/{track_id}/retrack")
    assert retrack_resp.status_code == 200
    assert retrack_resp.json()["track"]["tracker_model"] == "interpolated_local_v1"
    assert len(retrack_resp.json()["keyframes"]) >= 2
    assert api_client.post(f"/api/tracks/{track_id}/retrack?provider=bogus").status_code == 422
    assert api_client.post("/api/tracks/99999/retrack").status_code == 404


def test_manual_keyframe_pin_and_retrack_overwrites_auto_frames(
    api_client: TestClient,
    synthetic_mp4: Path,
) -> None:
    """Re-tracking pins only is_manual=True keyframes and overwrites drifted auto frames."""
    from pbs_lifeguarding.models import TrackKeyframe

    with synthetic_mp4.open("rb") as f:
        vid_resp = api_client.post(
            "/api/videos/upload",
            files={"file": ("pin_clip.mp4", f, "video/mp4")},
            data={"normalize_cfr": "false"},
        )
    assert vid_resp.status_code == 201
    video_id = vid_resp.json()["id"]

    api_client.app.state.grounding_provider = HeuristicGroundingProvider()  # type: ignore[union-attr]
    api_client.app.state.tracking_provider = InterpolatedTrackingProvider()  # type: ignore[union-attr]

    gen_resp = api_client.post(
        f"/api/videos/{video_id}/tracks/generate",
        json={"label": "plotter_head", "full_video": True},
    )
    assert gen_resp.status_code == 201
    track_id = gen_resp.json()["track"]["id"]
    assert all(k["is_manual"] is False for k in gen_resp.json()["keyframes"])

    # Pin frames 2 and 12 via PUT -> is_manual=True
    p1 = api_client.put(
        f"/api/tracks/{track_id}/keyframes/2",
        json={"x_norm": 0.10, "y_norm": 0.10, "w_norm": 0.20, "h_norm": 0.20, "visible": True},
    )
    p2 = api_client.put(
        f"/api/tracks/{track_id}/keyframes/12",
        json={"x_norm": 0.50, "y_norm": 0.50, "w_norm": 0.20, "h_norm": 0.20, "visible": True},
    )
    assert p1.status_code == 200 and p1.json()["is_manual"] is True
    assert p2.status_code == 200 and p2.json()["is_manual"] is True

    # Simulate a drifted auto keyframe at frame 7 (is_manual=False)
    engine = api_client.app.state.engine  # type: ignore[union-attr]
    with Session(engine) as db:
        from sqlmodel import select

        kf7 = db.exec(
            select(TrackKeyframe).where(
                TrackKeyframe.track_id == track_id,
                TrackKeyframe.frame_idx == 7,
            )
        ).first()
        if kf7 is not None:
            kf7.x_norm = 0.79
            kf7.y_norm = 0.79
            kf7.is_manual = False
            db.add(kf7)
        else:
            db.add(
                TrackKeyframe(
                    track_id=track_id,
                    frame_idx=7,
                    video_time_s=round(7 / 30.0, 4),
                    x_norm=0.79,
                    y_norm=0.79,
                    w_norm=0.20,
                    h_norm=0.20,
                    visible=True,
                    is_manual=False,
                )
            )
        db.commit()

    # Re-track -> pins frames 2 and 12 only; frame 7 interpolated back to midpoint (0.30, 0.30)
    rt = api_client.post(f"/api/tracks/{track_id}/retrack")
    assert rt.status_code == 200
    kfs = {k["frame_idx"]: k for k in rt.json()["keyframes"]}
    assert kfs[2]["is_manual"] is True and kfs[2]["x_norm"] == 0.10
    assert kfs[12]["is_manual"] is True and kfs[12]["x_norm"] == 0.50
    mid = min(rt.json()["keyframes"], key=lambda k: abs(k["frame_idx"] - 7))
    assert mid["is_manual"] is False
    assert abs(mid["x_norm"] - 0.30) < 0.08


def test_static_asset_url_appends_mtime_version() -> None:
    """static_asset_url appends ?v=<digits> for existing static files and leaves missing bare."""
    from pbs_lifeguarding.ui.shell import static_asset_url

    qc_url = static_asset_url("tracking_qc.js")
    assert qc_url.startswith("/static/tracking_qc.js?v=")
    assert qc_url.split("?v=", 1)[1].isdigit()

    annot_url = static_asset_url("live_annotator.js")
    assert annot_url.startswith("/static/live_annotator.js?v=")
    assert annot_url.split("?v=", 1)[1].isdigit()

    assert static_asset_url("does_not_exist.js") == "/static/does_not_exist.js"


def test_florence2_caches_model_and_processor(
    synthetic_mp4: Path,
    monkeypatch: object,
) -> None:
    """Florence2GroundingProvider loads weights once per (model_id, device) until cleared."""
    import sys
    import types

    from pbs_lifeguarding.providers.grounding import (
        Florence2GroundingProvider,
        clear_florence2_cache,
    )

    counts = {"processor": 0, "model": 0}

    class _FakeImg:
        size = (320, 240)

    class _FakeFrame:
        def to_image(self) -> _FakeImg:
            return _FakeImg()

    class _FakeContainer:
        def __enter__(self) -> _FakeContainer:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def decode(self, video: int = 0) -> list[_FakeFrame]:
            _ = video
            return [_FakeFrame()]

    class _FakeInputs(dict):  # type: ignore[type-arg]
        def to(self, _device: str) -> _FakeInputs:
            return self

    class _FakeProcessor:
        @classmethod
        def from_pretrained(cls, _model_id: str, **_kwargs: object) -> _FakeProcessor:
            counts["processor"] += 1
            return cls()

        def __call__(self, **_kwargs: object) -> _FakeInputs:
            return _FakeInputs(input_ids=[1], pixel_values=[2])

        def batch_decode(self, _ids: object, **_kwargs: object) -> list[str]:
            return ["decoded"]

        def post_process_generation(
            self, _text: str, *, task: str, image_size: tuple[int, int]
        ) -> dict[str, dict[str, list[list[float]]]]:
            _ = image_size
            return {task: {"bboxes": [[32.0, 24.0, 160.0, 120.0]]}}

    class _FakeModel:
        @classmethod
        def from_pretrained(cls, _model_id: str, **_kwargs: object) -> _FakeModel:
            counts["model"] += 1
            return cls()

        def to(self, _device: str) -> _FakeModel:
            return self

        def generate(self, **_kwargs: object) -> list[int]:
            return [1, 2, 3]

    class _FakeNoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: object) -> None:
            return None

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.inference_mode = _FakeNoGrad  # type: ignore[attr-defined]

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoProcessor = _FakeProcessor  # type: ignore[attr-defined]
    fake_transformers.AutoModelForCausalLM = _FakeModel  # type: ignore[attr-defined]

    mp = monkeypatch  # type: ignore[assignment]
    mp.setitem(sys.modules, "torch", fake_torch)
    mp.setitem(sys.modules, "transformers", fake_transformers)
    mp.setattr("av.open", lambda *_a, **_kw: _FakeContainer())

    clear_florence2_cache()
    provider = Florence2GroundingProvider(model_id="microsoft/Florence-2-base")
    b1 = provider.propose_box(synthetic_mp4, frame_idx=0, text_prompt="swimmer")
    b2 = provider.propose_box(synthetic_mp4, frame_idx=0, text_prompt="lifeguard")
    assert counts["processor"] == 1
    assert counts["model"] == 1
    assert abs(b1.x_norm - 0.1) < 1e-4
    assert abs(b2.w_norm - 0.4) < 1e-4

    clear_florence2_cache()
    provider.propose_box(synthetic_mp4, frame_idx=0, text_prompt="swimmer")
    assert counts["processor"] == 2
    assert counts["model"] == 2
    clear_florence2_cache()


def test_batch_auto_track_tracks_only_untracked_events(
    api_client: TestClient,
    synthetic_mp4: Path,
) -> None:
    """POST /api/videos/{id}/tracks/auto-batch tracks only untracked events on the video."""
    with synthetic_mp4.open("rb") as fh:
        vid_id = api_client.post(
            "/api/videos/upload", files={"file": ("batch.mp4", fh, "video/mp4")}
        ).json()["id"]

    engine = api_client.app.state.engine  # type: ignore[attr-defined]
    with Session(engine) as db:
        ev1 = CanonicalEvent(
            video_id=vid_id,
            canonical_label="Event one",
            start_time_s=0.1,
            end_time_s=0.3,
            expert_count=1,
            total_experts=1,
            agreement_score=1.0,
        )
        ev2 = CanonicalEvent(
            video_id=vid_id,
            canonical_label="Event two",
            start_time_s=0.4,
            end_time_s=0.6,
            expert_count=1,
            total_experts=1,
            agreement_score=1.0,
        )
        ev_locked = CanonicalEvent(
            video_id=vid_id,
            canonical_label="Locked untracked",
            start_time_s=0.6,
            end_time_s=0.8,
            expert_count=1,
            total_experts=1,
            agreement_score=1.0,
            is_locked=True,
        )
        db.add(ev1)
        db.add(ev2)
        db.add(ev_locked)
        db.commit()
        db.refresh(ev1)
        db.refresh(ev2)
        db.refresh(ev_locked)
        ev1_id, ev2_id, ev_locked_id = ev1.id, ev2.id, ev_locked.id

    # Manually track event #1 first
    gen1 = api_client.post(
        f"/api/videos/{vid_id}/tracks/generate",
        json={"event_id": ev1_id, "full_video": False},
    )
    assert gen1.status_code == 201
    ev1_track_id = gen1.json()["track"]["id"]

    # Missing video -> 404
    assert api_client.post("/api/videos/99999/tracks/auto-batch", json={}).status_code == 404

    # Batch auto-track should track only event #2
    resp = api_client.post(
        f"/api/videos/{vid_id}/tracks/auto-batch",
        json={"lead_in_s": 0.1, "lead_out_s": 0.1},
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["created_count"] == 1
    assert len(body["tracks"]) == 1
    ev2_track_id = body["tracks"][0]["id"]

    with Session(engine) as db:
        refreshed1 = db.get(CanonicalEvent, ev1_id)
        refreshed2 = db.get(CanonicalEvent, ev2_id)
        refreshed_locked = db.get(CanonicalEvent, ev_locked_id)
        assert refreshed1 is not None and refreshed1.track_id == ev1_track_id
        assert refreshed2 is not None and refreshed2.track_id == ev2_track_id
        assert refreshed_locked is not None and refreshed_locked.track_id is None

    # Second call should be a no-op
    resp2 = api_client.post(f"/api/videos/{vid_id}/tracks/auto-batch", json={})
    assert resp2.status_code == 201
    assert resp2.json()["created_count"] == 0
    assert resp2.json()["tracks"] == []


def test_create_track_passes_expert_clicks_as_point_prompts(
    api_client: TestClient,
    synthetic_mp4: Path,
) -> None:
    """create_track_for_event forwards nearby expert ClickMarkers as positive TrackSeedPoints."""
    from pbs_lifeguarding.models import ClickMarker, ExpertSession
    from pbs_lifeguarding.providers.grounding import HeuristicGroundingProvider
    from pbs_lifeguarding.providers.tracking import TrackedFrameBox, TrackSeedPoint
    from pbs_lifeguarding.services.tracking import create_track_for_event

    with synthetic_mp4.open("rb") as fh:
        vid_id = api_client.post(
            "/api/videos/upload", files={"file": ("clicks.mp4", fh, "video/mp4")}
        ).json()["id"]

    engine = api_client.app.state.engine  # type: ignore[attr-defined]
    with Session(engine) as db:
        sess = ExpertSession(video_id=vid_id, expert_name="expert_a")
        db.add(sess)
        db.commit()
        db.refresh(sess)
        assert sess.id is not None
        db.add(
            ClickMarker(
                session_id=sess.id,
                x_norm=0.25,
                y_norm=0.35,
                video_time_s=0.2,
                recording_ms=200,
                note="swimmer",
            )
        )
        ev = CanonicalEvent(
            video_id=vid_id,
            canonical_label="Swimmer event",
            start_time_s=0.1,
            end_time_s=0.4,
            expert_count=1,
            total_experts=1,
            agreement_score=1.0,
        )
        db.add(ev)
        db.commit()
        db.refresh(ev)
        ev_id = ev.id

    captured: list[TrackSeedPoint] = []

    class _SpyTracker:
        model_name = "spy_v1"

        def track_bidirectional(
            self,
            video_path: Path,
            *,
            fps: float,
            start_frame: int,
            end_frame: int,
            anchor_frame: int,
            anchor_box: tuple[float, float, float, float],
            correction_points: object = (),
            pinned_keyframes: object = (),
            sample_fps: float = 10.0,
        ) -> list[TrackedFrameBox]:
            _ = (video_path, fps, end_frame, anchor_box, pinned_keyframes, sample_fps)
            captured.extend(correction_points)  # type: ignore[arg-type]
            return [
                TrackedFrameBox(
                    frame_idx=start_frame,
                    video_time_s=0.0,
                    x_norm=0.2,
                    y_norm=0.3,
                    w_norm=0.1,
                    h_norm=0.1,
                    visible=True,
                ),
                TrackedFrameBox(
                    frame_idx=anchor_frame,
                    video_time_s=0.2,
                    x_norm=0.2,
                    y_norm=0.3,
                    w_norm=0.1,
                    h_norm=0.1,
                    visible=True,
                ),
            ]

    with Session(engine) as db:
        track, _ = create_track_for_event(
            db,
            video_id=vid_id,
            grounding_provider=HeuristicGroundingProvider(),
            tracking_provider=_SpyTracker(),
            event_id=ev_id,
            full_video=False,
        )
    assert track.seed_source == "expert_clicks"
    assert len(captured) == 1
    assert captured[0].label == 1
    assert abs(captured[0].x_norm - 0.25) < 1e-4
    assert abs(captured[0].y_norm - 0.35) < 1e-4


def test_sam2_provider_tracks_with_mocked_predictor(
    synthetic_mp4: Path,
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    """Sam2TrackingProvider calls add_new_points_or_box with box + points and returns boxes."""
    import sys
    import types

    from pbs_lifeguarding.providers.tracking import (
        Sam2TrackingProvider,
        TrackSeedPoint,
        clear_sam2_cache,
    )

    ckpt = tmp_path / "sam2.1_hiera_tiny.pt"
    ckpt.write_bytes(b"stub")

    calls: dict[str, object] = {}

    class _FakeMask:
        def __init__(self, coords: list[tuple[int, int]]) -> None:
            self._coords = coords

        def squeeze(self) -> _FakeMask:
            return self

        def cpu(self) -> _FakeMask:
            return self

        def numpy(self) -> list[list[bool]]:
            grid = [[False for _ in range(100)] for _ in range(100)]
            for y, x in self._coords:
                grid[y][x] = True
            return grid

        def __gt__(self, _val: float) -> _FakeMask:
            return self

    class _FakePredictor:
        def init_state(self, video_path: str) -> dict[str, str]:
            calls["video_path"] = video_path
            return {"state": "ok"}

        def add_new_points_or_box(
            self,
            inference_state: object,
            frame_idx: int,
            obj_id: int,
            points: object = None,
            labels: object = None,
            box: object = None,
        ) -> tuple[int, list[int], list[_FakeMask]]:
            _ = (inference_state, obj_id)
            calls["frame_idx"] = frame_idx
            calls["points"] = points
            calls["labels"] = labels
            calls["box"] = box
            return frame_idx, [1], [_FakeMask([(20, 10), (59, 49)])]

        def propagate_in_video(
            self,
            inference_state: object,
            start_frame_idx: int | None = None,
            reverse: bool = False,
        ) -> list[tuple[int, list[int], list[_FakeMask]]]:
            _ = (inference_state, start_frame_idx)
            if reverse:
                return [(0, [1], [_FakeMask([(20, 10), (59, 49)])])]
            return [
                (1, [1], [_FakeMask([(20, 10), (59, 49)])]),
                (2, [1], [_FakeMask([])]),
            ]

    class _FakeNoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: object) -> None:
            return None

    class _FakeImg:
        size = (100, 100)

        def save(self, path: str | Path, format: str = "JPEG") -> None:
            _ = format
            Path(path).write_bytes(b"\xff\xd8\xff\xd9")

    class _FakeFrame:
        def to_image(self) -> _FakeImg:
            return _FakeImg()

    class _FakeContainer:
        def __enter__(self) -> _FakeContainer:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def decode(self, video: int = 0) -> list[_FakeFrame]:
            _ = video
            return [_FakeFrame(), _FakeFrame(), _FakeFrame()]

    fake_build_mod = types.ModuleType("sam2.build_sam")
    fake_build_mod.build_sam2_video_predictor = lambda *_a, **_kw: _FakePredictor()  # type: ignore[attr-defined]
    fake_sam2_mod = types.ModuleType("sam2")
    fake_sam2_mod.build_sam = fake_build_mod  # type: ignore[attr-defined]

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.inference_mode = _FakeNoGrad  # type: ignore[attr-defined]

    mp = monkeypatch  # type: ignore[assignment]
    mp.setitem(sys.modules, "sam2", fake_sam2_mod)
    mp.setitem(sys.modules, "sam2.build_sam", fake_build_mod)
    mp.setitem(sys.modules, "torch", fake_torch)
    mp.setattr("av.open", lambda *_a, **_kw: _FakeContainer())

    clear_sam2_cache()
    provider = Sam2TrackingProvider(preset="light", checkpoint_path=str(ckpt))
    out = provider.track_bidirectional(
        synthetic_mp4,
        fps=30.0,
        start_frame=0,
        end_frame=2,
        anchor_frame=1,
        anchor_box=(0.1, 0.2, 0.4, 0.4),
        correction_points=[TrackSeedPoint(frame_idx=1, x_norm=0.3, y_norm=0.4, label=1)],
        sample_fps=30.0,
    )
    assert calls["box"] is not None
    assert calls["points"] is not None
    assert calls["labels"] == [1]
    by_f = {b.frame_idx: b for b in out}
    assert by_f[0].visible is True
    assert by_f[1].visible is True
    assert by_f[2].visible is False
    assert abs(by_f[1].x_norm - 0.1) < 0.02
    assert abs(by_f[1].y_norm - 0.2) < 0.02
    clear_sam2_cache()


def test_opencv_csrt_emits_hidden_keyframe_on_lost_lock(
    synthetic_mp4: Path,
    monkeypatch: object,
) -> None:
    """OpenCvCsrtTrackingProvider emits a visible=False keyframe when update() fails."""
    import sys
    import types

    from pbs_lifeguarding.providers.tracking import OpenCvCsrtTrackingProvider

    class _FakeLostTracker:
        def __init__(self) -> None:
            self._calls = 0

        def init(self, _frame: object, _box: tuple[int, int, int, int]) -> bool:
            return True

        def update(self, _frame: object) -> tuple[bool, tuple[float, float, float, float]]:
            self._calls += 1
            if self._calls <= 2:
                return True, (40.0 + self._calls * 2.0, 40.0, 50.0, 50.0)
            return False, (0.0, 0.0, 0.0, 0.0)

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.TrackerCSRT_create = _FakeLostTracker  # type: ignore[attr-defined]
    fake_cv2.COLOR_RGB2BGR = 4  # type: ignore[attr-defined]
    fake_cv2.cvtColor = lambda img, _code: img  # type: ignore[attr-defined]

    class _FakeArray:
        shape = (240, 320, 3)

    class _FakeFrame:
        def to_ndarray(self, format: str = "rgb24") -> _FakeArray:
            _ = format
            return _FakeArray()

    class _FakeContainer:
        def __enter__(self) -> _FakeContainer:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def decode(self, video: int = 0) -> list[_FakeFrame]:
            _ = video
            return [_FakeFrame() for _ in range(10)]

    mp = monkeypatch  # type: ignore[assignment]
    mp.setitem(sys.modules, "cv2", fake_cv2)
    mp.setattr("av.open", lambda *_a, **_kw: _FakeContainer())

    provider = OpenCvCsrtTrackingProvider()
    out = provider.track_bidirectional(
        synthetic_mp4,
        fps=30.0,
        start_frame=0,
        end_frame=9,
        anchor_frame=0,
        anchor_box=(0.12, 0.16, 0.16, 0.21),
        sample_fps=5.0,
    )
    hidden = [b for b in out if not b.visible]
    assert len(hidden) == 1
    assert hidden[0].frame_idx == 3


def test_analyze_track_qc_detects_ok_jump_and_lost_lock() -> None:
    """analyze_track_qc classifies smooth, jumping, and hidden-frame tracks."""
    from pbs_lifeguarding.models import TrackKeyframe
    from pbs_lifeguarding.services.tracking import analyze_track_qc

    smooth = [
        TrackKeyframe(
            track_id=1,
            frame_idx=i * 3,
            video_time_s=i * 0.1,
            x_norm=0.1 + i * 0.01,
            y_norm=0.2,
            w_norm=0.15,
            h_norm=0.20,
            visible=True,
        )
        for i in range(5)
    ]
    res_ok = analyze_track_qc(smooth)
    assert res_ok.status == "ok"
    assert res_ok.suspect_frames == []
    assert res_ok.hidden_count == 0
    assert res_ok.jump_count == 0

    jumping = list(smooth)
    jumping[3] = TrackKeyframe(
        track_id=1,
        frame_idx=9,
        video_time_s=0.3,
        x_norm=0.65,
        y_norm=0.60,
        w_norm=0.15,
        h_norm=0.20,
        visible=True,
    )
    res_jump = analyze_track_qc(jumping)
    assert res_jump.status == "needs_review"
    assert 9 in res_jump.suspect_frames
    assert res_jump.jump_count >= 1

    lost = list(smooth)
    lost[4] = TrackKeyframe(
        track_id=1,
        frame_idx=12,
        video_time_s=0.4,
        x_norm=0.14,
        y_norm=0.2,
        w_norm=0.15,
        h_norm=0.20,
        visible=False,
    )
    res_lost = analyze_track_qc(lost)
    assert res_lost.status == "lost_lock"
    assert 12 in res_lost.suspect_frames
    assert res_lost.hidden_count == 1


def test_get_track_qc_endpoint(
    api_client: TestClient,
    synthetic_mp4: Path,
) -> None:
    """GET /api/tracks/{id}/qc returns QC summary and 404 on missing track."""
    assert api_client.get("/api/tracks/99999/qc").status_code == 404

    with synthetic_mp4.open("rb") as fh:
        vid_id = api_client.post(
            "/api/videos/upload", files={"file": ("qc.mp4", fh, "video/mp4")}
        ).json()["id"]

    gen = api_client.post(f"/api/videos/{vid_id}/tracks/generate", json={"full_video": True})
    assert gen.status_code == 201
    track_id = gen.json()["track"]["id"]

    qc_ok = api_client.get(f"/api/tracks/{track_id}/qc")
    assert qc_ok.status_code == 200
    assert qc_ok.json()["status"] == "ok"

    api_client.put(
        f"/api/tracks/{track_id}/keyframes/5",
        json={"x_norm": 0.2, "y_norm": 0.2, "w_norm": 0.1, "h_norm": 0.1, "visible": False},
    )
    qc_lost = api_client.get(f"/api/tracks/{track_id}/qc")
    assert qc_lost.status_code == 200
    assert qc_lost.json()["status"] == "lost_lock"
    assert 5 in qc_lost.json()["suspect_frames"]
    assert qc_lost.json()["hidden_count"] == 1

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import inspect
from sqlmodel import Session, select

from pbs_lifeguarding.models import (
    CanonicalEvent,
    ClickMarker,
    ExpertSession,
    PlaybackEvent,
    ProcessingJob,
    Track,
    TrackKeyframe,
    TranscriptSegment,
    Video,
)


def test_all_domain_tables_created(db_session: Session) -> None:
    """All canonical domain tables from AGENTS.md must exist in SQLite."""
    bind = db_session.get_bind()
    table_names = set(inspect(bind).get_table_names())
    expected = {
        "videos",
        "expert_sessions",
        "transcript_segments",
        "click_markers",
        "playback_events",
        "canonical_events",
        "tracks",
        "track_keyframes",
        "processing_jobs",
    }
    assert expected.issubset(table_names)


def test_video_session_click_roundtrip(db_session: Session) -> None:
    """Round-trip CRUD across Video -> ExpertSession -> ClickMarker -> Track -> CanonicalEvent."""
    video = Video(
        filename="pool_01.mp4",
        sha256="a" * 64,
        raw_path="data/raw/aaa.mp4",
        width=1920,
        height=1080,
        fps=30.0,
        frame_count=900,
        duration_s=30.0,
    )
    db_session.add(video)
    db_session.commit()
    db_session.refresh(video)
    assert video.id is not None

    expert_session = ExpertSession(
        video_id=video.id,
        expert_name="lifeguard_expert_01",
        allow_pause=True,
        allow_rewind=False,
        allow_scrub=False,
    )
    db_session.add(expert_session)
    db_session.commit()
    db_session.refresh(expert_session)
    assert expert_session.id is not None

    click = ClickMarker(
        session_id=expert_session.id,
        x_norm=0.42,
        y_norm=0.55,
        video_time_s=12.5,
        recording_ms=12500,
        note="boy in blue shorts",
    )
    playback = PlaybackEvent(
        session_id=expert_session.id,
        recording_ms=12500,
        video_time_s=12.5,
        state="playing",
    )
    segment = TranscriptSegment(
        session_id=expert_session.id,
        start_video_s=12.0,
        end_video_s=14.2,
        start_rec_ms=12000,
        end_rec_ms=14200,
        text="boy in blue shorts struggling",
    )
    track = Track(
        video_id=video.id,
        label="boy in blue shorts",
        seed_source="expert_clicks",
        tracker_model="sam2.1_hiera_small",
    )
    db_session.add_all([click, playback, segment, track])
    db_session.commit()
    db_session.refresh(track)
    assert track.id is not None

    keyframe = TrackKeyframe(
        track_id=track.id,
        frame_idx=375,
        video_time_s=12.5,
        x_norm=0.40,
        y_norm=0.50,
        w_norm=0.05,
        h_norm=0.10,
        visible=True,
    )
    canonical = CanonicalEvent(
        video_id=video.id,
        track_id=track.id,
        canonical_label="boy in blue shorts drowning",
        category="drowning",
        start_time_s=12.0,
        end_time_s=20.0,
        expert_count=4,
        total_experts=5,
        agreement_score=0.80,
    )
    job = ProcessingJob(
        job_type="asr",
        target_id=str(expert_session.id),
        status="queued",
        progress=0.0,
    )
    db_session.add_all([keyframe, canonical, job])
    db_session.commit()

    fetched_clicks = db_session.exec(
        select(ClickMarker).where(ClickMarker.session_id == expert_session.id)
    ).all()
    assert len(fetched_clicks) == 1
    assert fetched_clicks[0].note == "boy in blue shorts"


def test_health_endpoint(api_client: TestClient) -> None:
    """GET /api/health returns 200 OK with status and version."""
    response = api_client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "preset" in payload

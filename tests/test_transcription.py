from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from sqlmodel import Session

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.models import ExpertSession, PlaybackEvent, TranscriptSegment, Video
from pbs_lifeguarding.providers.transcription import (
    MockTranscriptionProvider,
    RawTranscriptSegment,
    WordTimestamp,
)
from pbs_lifeguarding.services.transcription import (
    align_segments_to_video_time,
    list_transcript_segments,
    run_transcription_job,
)


def _create_video_and_session(
    db: Session,
    tmp_settings: AppSettings,
    *,
    with_audio: bool = True,
) -> tuple[Video, ExpertSession]:
    video = Video(
        filename="pool_clip.mp4",
        sha256="b" * 64,
        raw_path="data/raw/bbb.mp4",
        width=1280,
        height=720,
        fps=30.0,
        frame_count=900,
        duration_s=30.0,
    )
    db.add(video)
    db.commit()
    db.refresh(video)
    assert video.id is not None

    audio_path: str | None = None
    if with_audio:
        session_dir = tmp_settings.sessions_dir / "seed"
        session_dir.mkdir(parents=True, exist_ok=True)
        audio_file = session_dir / "audio.webm"
        audio_file.write_bytes(b"fake-audio-bytes")
        audio_path = str(audio_file)

    expert_session = ExpertSession(
        video_id=video.id,
        expert_name="expert_asr_01",
        audio_path=audio_path,
    )
    db.add(expert_session)
    db.commit()
    db.refresh(expert_session)
    return video, expert_session


def test_align_segments_to_video_time_with_pauses() -> None:
    """Segments and word timestamps map accurately across paused intervals."""
    playback = [
        PlaybackEvent(session_id=1, recording_ms=0, video_time_s=0.0, state="playing"),
        PlaybackEvent(session_id=1, recording_ms=2000, video_time_s=2.0, state="paused"),
        PlaybackEvent(session_id=1, recording_ms=5000, video_time_s=2.0, state="playing"),
        PlaybackEvent(session_id=1, recording_ms=8000, video_time_s=5.0, state="playing"),
    ]
    raw = [
        RawTranscriptSegment(
            start_rec_ms=1000,
            end_rec_ms=6000,
            text="boy in blue shorts",
            words=[
                WordTimestamp(word="boy", start_rec_ms=1000, end_rec_ms=1500, probability=0.95),
                WordTimestamp(word="shorts", start_rec_ms=5500, end_rec_ms=6000, probability=0.92),
            ],
        )
    ]
    aligned = align_segments_to_video_time(session_id=1, raw_segments=raw, playback_events=playback)
    assert len(aligned) == 1
    seg = aligned[0]
    assert seg.start_video_s == 1.0
    assert seg.end_video_s == 3.0
    assert seg.words_json is not None
    words = json.loads(seg.words_json)
    assert words[0]["video_time_s"] == 1.0
    assert words[1]["video_time_s"] == 2.5


def test_run_transcription_job_persists_segments_and_job(
    db_session: Session,
    tmp_settings: AppSettings,
) -> None:
    """Running a transcription job updates ProcessingJob and persists TranscriptSegments."""
    _, expert_session = _create_video_and_session(db_session, tmp_settings, with_audio=True)
    assert expert_session.id is not None

    db_session.add_all(
        [
            PlaybackEvent(
                session_id=expert_session.id, recording_ms=0, video_time_s=0.0, state="playing"
            ),
            PlaybackEvent(
                session_id=expert_session.id, recording_ms=5000, video_time_s=5.0, state="playing"
            ),
        ]
    )
    db_session.commit()

    provider = MockTranscriptionProvider()
    job = run_transcription_job(
        db_session,
        session_id=expert_session.id,
        provider=provider,
    )
    assert job.status == "completed"
    assert job.progress == 1.0

    segments = list_transcript_segments(db_session, expert_session.id)
    assert len(segments) >= 1
    assert isinstance(segments[0], TranscriptSegment)
    assert segments[0].words_json is not None


def test_transcription_api_endpoints_and_lock_guards(
    api_client: TestClient,
    tmp_settings: AppSettings,
    synthetic_mp4: Path,
) -> None:
    """POST /transcribe, GET /transcripts, GET /jobs, missing audio 400, locked 409."""
    # Upload video via API
    with synthetic_mp4.open("rb") as f:
        vid_resp = api_client.post(
            "/api/videos/upload",
            files={"file": ("asr_clip.mp4", f, "video/mp4")},
            data={"normalize_cfr": "false"},
        )
    assert vid_resp.status_code == 201
    video_id = vid_resp.json()["id"]

    # Create session without audio -> 400 on transcribe
    s_resp = api_client.post(
        "/api/sessions",
        json={"video_id": video_id, "expert_name": "expert_no_audio"},
    )
    assert s_resp.status_code == 201
    s_id = s_resp.json()["id"]

    no_audio_resp = api_client.post(f"/api/sessions/{s_id}/transcribe?sync=true")
    assert no_audio_resp.status_code == 400

    # Missing session -> 404
    assert api_client.post("/api/sessions/99999/transcribe?sync=true").status_code == 404

    # Upload audio and inject MockTranscriptionProvider
    api_client.app.state.transcription_provider = MockTranscriptionProvider()  # type: ignore[union-attr]
    audio_resp = api_client.post(
        f"/api/sessions/{s_id}/audio",
        files={"file": ("rec.webm", b"fake-webm-audio", "audio/webm")},
    )
    assert audio_resp.status_code == 200

    # Run synchronous transcription
    tx_resp = api_client.post(f"/api/sessions/{s_id}/transcribe?sync=true")
    assert tx_resp.status_code == 202
    job = tx_resp.json()
    assert job["status"] == "completed"
    assert job["job_type"] == "asr"

    # Fetch transcripts & jobs
    segs_resp = api_client.get(f"/api/sessions/{s_id}/transcripts")
    assert segs_resp.status_code == 200
    assert len(segs_resp.json()) >= 1

    jobs_resp = api_client.get("/api/jobs")
    assert jobs_resp.status_code == 200
    assert any(j["id"] == job["id"] for j in jobs_resp.json())

    job_resp = api_client.get(f"/api/jobs/{job['id']}")
    assert job_resp.status_code == 200
    assert job_resp.json()["status"] == "completed"

    # Lock session -> re-transcribing when transcripts exist returns 409
    assert api_client.post(f"/api/sessions/{s_id}/finalize").status_code == 200
    locked_resp = api_client.post(f"/api/sessions/{s_id}/transcribe?sync=true")
    assert locked_resp.status_code == 409


def test_append_live_transcript_segment_api(
    api_client: TestClient,
    synthetic_mp4: Path,
) -> None:
    """POST /api/sessions/{id}/transcripts persists live segments and enforces guards."""
    with synthetic_mp4.open("rb") as f:
        vid_resp = api_client.post(
            "/api/videos/upload",
            files={"file": ("live_tx_clip.mp4", f, "video/mp4")},
            data={"normalize_cfr": "false"},
        )
    assert vid_resp.status_code == 201
    video_id = vid_resp.json()["id"]

    s_resp = api_client.post(
        "/api/sessions",
        json={"video_id": video_id, "expert_name": "expert_live"},
    )
    assert s_resp.status_code == 201
    s_id = s_resp.json()["id"]

    # Append valid live utterance
    post_resp = api_client.post(
        f"/api/sessions/{s_id}/transcripts",
        json={
            "start_video_s": 0.1,
            "end_video_s": 0.35,
            "start_rec_ms": 100,
            "end_rec_ms": 350,
            "text": "  boy in blue shorts struggling  ",
        },
    )
    assert post_resp.status_code == 201
    seg = post_resp.json()
    assert seg["text"] == "boy in blue shorts struggling"
    assert seg["start_video_s"] == 0.1

    # Appears in GET /transcripts
    list_resp = api_client.get(f"/api/sessions/{s_id}/transcripts")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1

    # Empty/whitespace text rejected with 422
    empty_resp = api_client.post(
        f"/api/sessions/{s_id}/transcripts",
        json={
            "start_video_s": 0.1,
            "end_video_s": 0.2,
            "start_rec_ms": 100,
            "end_rec_ms": 200,
            "text": "   ",
        },
    )
    assert empty_resp.status_code == 422

    # Unknown session -> 404
    missing_resp = api_client.post(
        "/api/sessions/99999/transcripts",
        json={
            "start_video_s": 0.1,
            "end_video_s": 0.2,
            "start_rec_ms": 100,
            "end_rec_ms": 200,
            "text": "hello",
        },
    )
    assert missing_resp.status_code == 404

    # Locked session -> 409
    assert api_client.post(f"/api/sessions/{s_id}/finalize").status_code == 200
    locked_resp = api_client.post(
        f"/api/sessions/{s_id}/transcripts",
        json={
            "start_video_s": 0.4,
            "end_video_s": 0.5,
            "start_rec_ms": 400,
            "end_rec_ms": 500,
            "text": "too late",
        },
    )
    assert locked_resp.status_code == 409


def test_transcribe_live_audio_chunk_endpoint(
    api_client: TestClient,
    synthetic_mp4: Path,
) -> None:
    """POST /api/sessions/{id}/transcribe-chunk aligns chunk ASR and enforces guards."""
    with synthetic_mp4.open("rb") as f:
        vid_resp = api_client.post(
            "/api/videos/upload",
            files={"file": ("chunk_clip.mp4", f, "video/mp4")},
            data={"normalize_cfr": "false"},
        )
    assert vid_resp.status_code == 201
    video_id = vid_resp.json()["id"]

    s_resp = api_client.post(
        "/api/sessions",
        json={"video_id": video_id, "expert_name": "expert_chunk"},
    )
    assert s_resp.status_code == 201
    s_id = s_resp.json()["id"]

    # Unknown session -> 404
    assert (
        api_client.post(
            "/api/sessions/99999/transcribe-chunk",
            files={"file": ("chunk.webm", b"fake-chunk", "audio/webm")},
            data={"start_video_s": "10.0", "end_video_s": "15.0", "start_rec_ms": "10000"},
        ).status_code
        == 404
    )

    # Provider missing dependency (RuntimeError) -> 503
    class _UnavailableProvider:
        def transcribe(self, audio_path: Path) -> list[RawTranscriptSegment]:
            _ = audio_path
            raise RuntimeError("faster-whisper is not installed.")

    api_client.app.state.transcription_provider = _UnavailableProvider()  # type: ignore[union-attr]
    unavail_resp = api_client.post(
        f"/api/sessions/{s_id}/transcribe-chunk",
        files={"file": ("chunk.webm", b"fake-chunk", "audio/webm")},
        data={"start_video_s": "10.0", "end_video_s": "15.0", "start_rec_ms": "10000"},
    )
    assert unavail_resp.status_code == 503

    # Valid chunk with MockTranscriptionProvider -> 201
    api_client.app.state.transcription_provider = MockTranscriptionProvider()  # type: ignore[union-attr]
    ok_resp = api_client.post(
        f"/api/sessions/{s_id}/transcribe-chunk",
        files={"file": ("chunk.webm", b"fake-chunk", "audio/webm")},
        data={"start_video_s": "10.0", "end_video_s": "15.0", "start_rec_ms": "10000"},
    )
    assert ok_resp.status_code == 201
    segs = ok_resp.json()
    assert len(segs) >= 1
    assert segs[0]["start_video_s"] >= 10.0

    # Locked session -> 409
    assert api_client.post(f"/api/sessions/{s_id}/finalize").status_code == 200
    assert (
        api_client.post(
            f"/api/sessions/{s_id}/transcribe-chunk",
            files={"file": ("chunk.webm", b"fake-chunk", "audio/webm")},
            data={"start_video_s": "15.0", "end_video_s": "20.0", "start_rec_ms": "15000"},
        ).status_code
        == 409
    )


def test_update_and_delete_transcript_segment_api(
    api_client: TestClient,
    synthetic_mp4: Path,
) -> None:
    """PATCH and DELETE /api/sessions/{id}/transcripts/{seg_id} enforce validation and locks."""
    with synthetic_mp4.open("rb") as f:
        vid_resp = api_client.post(
            "/api/videos/upload",
            files={"file": ("edit_tx_clip.mp4", f, "video/mp4")},
            data={"normalize_cfr": "false"},
        )
    assert vid_resp.status_code == 201
    video_id = vid_resp.json()["id"]

    s1_resp = api_client.post(
        "/api/sessions",
        json={"video_id": video_id, "expert_name": "expert_edit_1"},
    )
    assert s1_resp.status_code == 201
    s1_id = s1_resp.json()["id"]

    s2_resp = api_client.post(
        "/api/sessions",
        json={"video_id": video_id, "expert_name": "expert_edit_2"},
    )
    assert s2_resp.status_code == 201
    s2_id = s2_resp.json()["id"]

    # Create segment in s1
    create_resp = api_client.post(
        f"/api/sessions/{s1_id}/transcripts",
        json={
            "start_video_s": 2.0,
            "end_video_s": 5.0,
            "start_rec_ms": 2000,
            "end_rec_ms": 5000,
            "text": "toolhead homes",
        },
    )
    assert create_resp.status_code == 201
    seg_id = create_resp.json()["id"]

    # PATCH text only -> 200, trimmed text persisted, words_json cleared to None
    patch_text_resp = api_client.patch(
        f"/api/sessions/{s1_id}/transcripts/{seg_id}",
        json={"text": "  Now the tool head is homing.  "},
    )
    assert patch_text_resp.status_code == 200
    assert patch_text_resp.json()["text"] == "Now the tool head is homing."
    assert patch_text_resp.json()["words_json"] is None
    assert patch_text_resp.json()["start_video_s"] == 2.0
    assert patch_text_resp.json()["end_video_s"] == 5.0

    # PATCH start_video_s and end_video_s -> 200
    patch_time_resp = api_client.patch(
        f"/api/sessions/{s1_id}/transcripts/{seg_id}",
        json={"start_video_s": 11.01, "end_video_s": 12.73},
    )
    assert patch_time_resp.status_code == 200
    assert patch_time_resp.json()["start_video_s"] == 11.01
    assert patch_time_resp.json()["end_video_s"] == 12.73

    # Validation errors
    assert (
        api_client.patch(
            f"/api/sessions/{s1_id}/transcripts/{seg_id}",
            json={"text": "   "},
        ).status_code
        == 422
    )
    assert (
        api_client.patch(
            f"/api/sessions/{s1_id}/transcripts/{seg_id}",
            json={"start_video_s": -1.0},
        ).status_code
        == 422
    )
    assert (
        api_client.patch(
            f"/api/sessions/{s1_id}/transcripts/{seg_id}",
            json={"start_video_s": 10.0, "end_video_s": 5.0},
        ).status_code
        == 422
    )
    # Partial patch resulting in end < existing start -> 400
    assert (
        api_client.patch(
            f"/api/sessions/{s1_id}/transcripts/{seg_id}",
            json={"end_video_s": 5.0},
        ).status_code
        == 400
    )
    # Partial patch resulting in start > existing end -> 400
    assert (
        api_client.patch(
            f"/api/sessions/{s1_id}/transcripts/{seg_id}",
            json={"start_video_s": 20.0},
        ).status_code
        == 400
    )

    # Not-found guards
    assert (
        api_client.patch(
            f"/api/sessions/99999/transcripts/{seg_id}",
            json={"text": "nope"},
        ).status_code
        == 404
    )
    assert (
        api_client.patch(
            f"/api/sessions/{s1_id}/transcripts/99999",
            json={"text": "nope"},
        ).status_code
        == 404
    )
    # Segment belonging to another session -> 404
    assert (
        api_client.patch(
            f"/api/sessions/{s2_id}/transcripts/{seg_id}",
            json={"text": "cross-session"},
        ).status_code
        == 404
    )
    assert api_client.delete(f"/api/sessions/{s2_id}/transcripts/{seg_id}").status_code == 404

    # DELETE -> 204 and removed from GET
    del_resp = api_client.delete(f"/api/sessions/{s1_id}/transcripts/{seg_id}")
    assert del_resp.status_code == 204
    list_after_del = api_client.get(f"/api/sessions/{s1_id}/transcripts")
    assert list_after_del.status_code == 200
    assert list_after_del.json() == []

    # Create another segment, finalize/lock session -> PATCH and DELETE return 409
    seg2_resp = api_client.post(
        f"/api/sessions/{s1_id}/transcripts",
        json={
            "start_video_s": 17.0,
            "end_video_s": 18.0,
            "start_rec_ms": 17000,
            "end_rec_ms": 18000,
            "text": "Select file",
        },
    )
    assert seg2_resp.status_code == 201
    seg2_id = seg2_resp.json()["id"]

    assert api_client.post(f"/api/sessions/{s1_id}/finalize").status_code == 200
    assert (
        api_client.patch(
            f"/api/sessions/{s1_id}/transcripts/{seg2_id}",
            json={"text": "edited after lock"},
        ).status_code
        == 409
    )
    assert api_client.delete(f"/api/sessions/{s1_id}/transcripts/{seg2_id}").status_code == 409

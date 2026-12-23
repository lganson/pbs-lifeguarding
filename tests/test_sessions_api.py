from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.models import PlaybackEvent
from pbs_lifeguarding.services.sessions import map_recording_ms_to_video_time


def _upload_sample_video(api_client: TestClient, synthetic_mp4: Path) -> int:
    with synthetic_mp4.open("rb") as f:
        resp = api_client.post(
            "/api/videos/upload",
            files={"file": ("pool_session.mp4", f, "video/mp4")},
            data={"normalize_cfr": "false"},
        )
    assert resp.status_code == 201
    return int(resp.json()["id"])


def test_map_recording_ms_to_video_time() -> None:
    """Telemetry mapper interpolates while playing and holds position while paused."""
    events = [
        PlaybackEvent(session_id=1, recording_ms=0, video_time_s=0.0, state="playing"),
        PlaybackEvent(session_id=1, recording_ms=2000, video_time_s=2.0, state="paused"),
        PlaybackEvent(session_id=1, recording_ms=5000, video_time_s=2.0, state="playing"),
        PlaybackEvent(session_id=1, recording_ms=7000, video_time_s=4.0, state="playing"),
    ]
    assert map_recording_ms_to_video_time(events, 1000) == 1.0
    assert map_recording_ms_to_video_time(events, 3500) == 2.0
    assert map_recording_ms_to_video_time(events, 6000) == 3.0
    assert map_recording_ms_to_video_time(events, 9000) == 4.0
    assert map_recording_ms_to_video_time([], 1000) == 0.0


def test_session_lifecycle_clicks_telemetry_audio_and_lock(
    api_client: TestClient,
    tmp_settings: AppSettings,
    synthetic_mp4: Path,
) -> None:
    """Full ExpertSession lifecycle: create, clicks, telemetry, audio, edit, finalize lock."""
    # Unknown video returns 404
    bad_create = api_client.post(
        "/api/sessions",
        json={"video_id": 99999, "expert_name": "expert_a"},
    )
    assert bad_create.status_code == 404

    video_id = _upload_sample_video(api_client, synthetic_mp4)

    create_resp = api_client.post(
        "/api/sessions",
        json={
            "video_id": video_id,
            "expert_name": "lifeguard_01",
            "allow_pause": True,
            "allow_rewind": False,
            "allow_scrub": False,
        },
    )
    assert create_resp.status_code == 201
    session_data = create_resp.json()
    session_id = session_data["id"]
    assert session_data["allow_rewind"] is False
    assert session_data["is_locked"] is False

    # Invalid normalized coordinates rejected (422)
    invalid_click = api_client.post(
        f"/api/sessions/{session_id}/clicks",
        json={
            "x_norm": 1.25,
            "y_norm": 0.5,
            "video_time_s": 0.2,
            "recording_ms": 200,
            "note": "out of bounds",
        },
    )
    assert invalid_click.status_code == 422

    # Valid click marker
    click_resp = api_client.post(
        f"/api/sessions/{session_id}/clicks",
        json={
            "x_norm": 0.42,
            "y_norm": 0.58,
            "video_time_s": 0.25,
            "recording_ms": 250,
            "note": "boy in blue shorts",
        },
    )
    assert click_resp.status_code == 201
    click_id = click_resp.json()["id"]

    # Update click note during unlocked post-watch refinement
    patch_resp = api_client.patch(
        f"/api/sessions/{session_id}/clicks/{click_id}",
        json={"note": "boy in blue shorts struggling"},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["note"] == "boy in blue shorts struggling"

    # Batch playback telemetry
    telemetry_resp = api_client.post(
        f"/api/sessions/{session_id}/telemetry",
        json={
            "events": [
                {"recording_ms": 0, "video_time_s": 0.0, "state": "playing"},
                {"recording_ms": 250, "video_time_s": 0.25, "state": "playing"},
            ]
        },
    )
    assert telemetry_resp.status_code == 201
    assert telemetry_resp.json()["inserted"] == 2

    # Upload recorded audio
    audio_resp = api_client.post(
        f"/api/sessions/{session_id}/audio",
        files={"file": ("recording.webm", b"fake-webm-audio-bytes", "audio/webm")},
    )
    assert audio_resp.status_code == 200
    audio_path = Path(audio_resp.json()["audio_path"])
    assert audio_path.exists()
    assert str(tmp_settings.sessions_dir) in str(audio_path)

    # Delete a second click marker before locking
    click2 = api_client.post(
        f"/api/sessions/{session_id}/clicks",
        json={"x_norm": 0.1, "y_norm": 0.1, "video_time_s": 0.1, "recording_ms": 100},
    ).json()
    del_resp = api_client.delete(f"/api/sessions/{session_id}/clicks/{click2['id']}")
    assert del_resp.status_code == 204

    # Finalize/lock session
    fin_resp = api_client.post(f"/api/sessions/{session_id}/finalize")
    assert fin_resp.status_code == 200
    assert fin_resp.json()["is_locked"] is True
    assert fin_resp.json()["finalized_at"] is not None

    # Locked session rejects mutations with 409 Conflict
    locked_click = api_client.post(
        f"/api/sessions/{session_id}/clicks",
        json={"x_norm": 0.5, "y_norm": 0.5, "video_time_s": 0.3, "recording_ms": 300},
    )
    assert locked_click.status_code == 409
    locked_patch = api_client.patch(
        f"/api/sessions/{session_id}/clicks/{click_id}",
        json={"note": "should fail"},
    )
    assert locked_patch.status_code == 409
    locked_del = api_client.delete(f"/api/sessions/{session_id}/clicks/{click_id}")
    assert locked_del.status_code == 409


def test_delete_expert_session_cascades_and_respects_lock(
    api_client: TestClient,
    tmp_settings: AppSettings,
    synthetic_mp4: Path,
) -> None:
    """DELETE /api/sessions/{id} removes unlocked session + children, rejects locked with 409."""
    video_id = _upload_sample_video(api_client, synthetic_mp4)

    unlocked = api_client.post(
        "/api/sessions",
        json={"video_id": video_id, "expert_name": "accidental_expert"},
    ).json()
    u_id = unlocked["id"]

    # Add click, telemetry, transcript, and audio
    assert (
        api_client.post(
            f"/api/sessions/{u_id}/clicks",
            json={"x_norm": 0.2, "y_norm": 0.3, "video_time_s": 0.1, "recording_ms": 100},
        ).status_code
        == 201
    )
    assert (
        api_client.post(
            f"/api/sessions/{u_id}/telemetry",
            json={"events": [{"recording_ms": 0, "video_time_s": 0.0, "state": "playing"}]},
        ).status_code
        == 201
    )
    assert (
        api_client.post(
            f"/api/sessions/{u_id}/transcripts",
            json={
                "start_video_s": 0.1,
                "end_video_s": 0.2,
                "start_rec_ms": 100,
                "end_rec_ms": 200,
                "text": "test utterance",
            },
        ).status_code
        == 201
    )
    audio_resp = api_client.post(
        f"/api/sessions/{u_id}/audio",
        files={"file": ("accidental.webm", b"fake-audio", "audio/webm")},
    )
    assert audio_resp.status_code == 200
    audio_path = Path(audio_resp.json()["audio_path"])
    assert audio_path.exists()

    # Delete unlocked session -> 204 and audio removed
    assert api_client.delete(f"/api/sessions/{u_id}").status_code == 204
    assert not audio_path.exists()
    sessions = api_client.get(f"/api/sessions?video_id={video_id}").json()
    assert all(s["id"] != u_id for s in sessions)

    # Missing session -> 404
    assert api_client.delete("/api/sessions/99999").status_code == 404

    # Locked session -> 409 and remains intact
    locked = api_client.post(
        "/api/sessions",
        json={"video_id": video_id, "expert_name": "locked_expert"},
    ).json()
    l_id = locked["id"]
    assert api_client.post(f"/api/sessions/{l_id}/finalize").status_code == 200
    assert api_client.delete(f"/api/sessions/{l_id}").status_code == 409
    sessions_after = api_client.get(f"/api/sessions?video_id={video_id}").json()
    assert any(s["id"] == l_id for s in sessions_after)

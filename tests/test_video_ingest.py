from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from sqlmodel import Session

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.services.video_ingest import (
    compute_sha256,
    ingest_video,
    probe_video,
)


def test_probe_video_metadata(synthetic_mp4: Path) -> None:
    """PyAV probe extracts accurate dimensions, fps, frame count, and duration."""
    meta = probe_video(synthetic_mp4)
    assert meta.width == 320
    assert meta.height == 240
    assert 29.0 <= meta.fps <= 31.0
    assert meta.frame_count == 15
    assert meta.duration_s > 0.4
    assert meta.is_vfr is False


def test_ingest_video_deduplicates_and_normalizes_cfr(
    db_session: Session,
    tmp_settings: AppSettings,
    synthetic_mp4: Path,
) -> None:
    """Ingesting stores immutable raw file, deduplicates by SHA-256, and supports CFR."""
    expected_hash = compute_sha256(synthetic_mp4)
    video1, created1 = ingest_video(
        session=db_session,
        settings=tmp_settings,
        source_path=synthetic_mp4,
        original_filename="pool_test.mp4",
        normalize_cfr=True,
    )
    assert created1 is True
    assert video1.sha256 == expected_hash
    assert Path(video1.raw_path).exists()
    assert video1.is_cfr_normalized is True
    assert video1.processed_path is not None
    assert Path(video1.processed_path).exists()

    # Duplicate upload returns existing Video
    video2, created2 = ingest_video(
        session=db_session,
        settings=tmp_settings,
        source_path=synthetic_mp4,
        original_filename="pool_test_copy.mp4",
        normalize_cfr=False,
    )
    assert created2 is False
    assert video2.id == video1.id


def test_videos_api_upload_list_get_and_range_stream(
    api_client: TestClient,
    synthetic_mp4: Path,
) -> None:
    """Upload, list, detail, and HTTP Range streaming endpoints work end-to-end."""
    with synthetic_mp4.open("rb") as f:
        upload_resp = api_client.post(
            "/api/videos/upload",
            files={"file": ("clip.mp4", f, "video/mp4")},
            data={"normalize_cfr": "false"},
        )
    assert upload_resp.status_code == 201
    uploaded = upload_resp.json()
    video_id = uploaded["id"]
    assert uploaded["filename"] == "clip.mp4"
    assert uploaded["width"] == 320
    assert uploaded["height"] == 240

    list_resp = api_client.get("/api/videos")
    assert list_resp.status_code == 200
    items = list_resp.json()
    assert len(items) == 1
    assert items[0]["id"] == video_id

    get_resp = api_client.get(f"/api/videos/{video_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["sha256"] == uploaded["sha256"]

    missing_resp = api_client.get("/api/videos/99999")
    assert missing_resp.status_code == 404

    stream_resp = api_client.get(
        f"/api/videos/{video_id}/stream",
        headers={"Range": "bytes=0-99"},
    )
    assert stream_resp.status_code == 206
    assert stream_resp.headers["content-range"].startswith("bytes 0-99/")
    assert len(stream_resp.content) == 100


def test_upload_invalid_video_returns_400_without_orphan(
    api_client: TestClient,
    tmp_settings: AppSettings,
) -> None:
    """Uploading non-video bytes returns 400 Bad Request and leaves raw_dir clean."""
    resp = api_client.post(
        "/api/videos/upload",
        files={"file": ("not_a_video.mp4", b"not-valid-mp4-data", "video/mp4")},
        data={"normalize_cfr": "false"},
    )
    assert resp.status_code == 400
    assert list(tmp_settings.raw_dir.iterdir()) == []

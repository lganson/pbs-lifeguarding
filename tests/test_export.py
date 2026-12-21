from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
from sqlmodel import Session

from pbs_lifeguarding.config import AppSettings
from pbs_lifeguarding.models import (
    CanonicalEvent,
    ClickMarker,
    ExpertSession,
    Track,
    TrackKeyframe,
    TranscriptSegment,
)
from pbs_lifeguarding.services.export import (
    build_annotation_package,
    export_pbsv_bundle,
    export_sidecar_json,
)


def _seed_full_video_workflow(api_client: TestClient, synthetic_mp4: Path) -> int:
    with synthetic_mp4.open("rb") as f:
        vid_resp = api_client.post(
            "/api/videos/upload",
            files={"file": ("export_pool.mp4", f, "video/mp4")},
            data={"normalize_cfr": "false"},
        )
    assert vid_resp.status_code == 201
    video_id = int(vid_resp.json()["id"])

    engine = api_client.app.state.engine  # type: ignore[union-attr]
    with Session(engine) as db:
        s1 = ExpertSession(video_id=video_id, expert_name="exp_01")
        s2 = ExpertSession(video_id=video_id, expert_name="exp_02")
        db.add_all([s1, s2])
        db.commit()
        db.refresh(s1)
        db.refresh(s2)
        assert s1.id is not None and s2.id is not None

        db.add_all(
            [
                TranscriptSegment(
                    session_id=s1.id,
                    start_video_s=0.1,
                    end_video_s=0.4,
                    start_rec_ms=100,
                    end_rec_ms=400,
                    text="boy in blue shorts drowning",
                ),
                TranscriptSegment(
                    session_id=s2.id,
                    start_video_s=0.15,
                    end_video_s=0.4,
                    start_rec_ms=150,
                    end_rec_ms=400,
                    text="kid in blue shorts struggling",
                ),
                ClickMarker(
                    session_id=s1.id,
                    x_norm=0.45,
                    y_norm=0.52,
                    video_time_s=0.2,
                    recording_ms=200,
                    note="boy in blue shorts",
                ),
            ]
        )
        trk = Track(
            video_id=video_id,
            label="boy in blue shorts",
            seed_source="expert_clicks",
            tracker_model="sam2.1_hiera_small",
        )
        db.add(trk)
        db.commit()
        db.refresh(trk)
        assert trk.id is not None

        db.add_all(
            [
                TrackKeyframe(
                    track_id=trk.id,
                    frame_idx=0,
                    video_time_s=0.0,
                    x_norm=0.40,
                    y_norm=0.42,
                    w_norm=0.12,
                    h_norm=0.18,
                    visible=True,
                ),
                TrackKeyframe(
                    track_id=trk.id,
                    frame_idx=14,
                    video_time_s=0.4667,
                    x_norm=0.42,
                    y_norm=0.44,
                    w_norm=0.12,
                    h_norm=0.18,
                    visible=True,
                ),
            ]
        )
        ev = CanonicalEvent(
            video_id=video_id,
            track_id=trk.id,
            canonical_label="boy in blue shorts drowning",
            category="drowning",
            start_time_s=0.1,
            end_time_s=0.4,
            expert_count=2,
            total_experts=2,
            agreement_score=1.0,
            is_locked=True,
        )
        db.add(ev)
        db.commit()
    return video_id


def test_export_sidecar_json_and_pbsv_bundle(
    api_client: TestClient,
    tmp_settings: AppSettings,
    synthetic_mp4: Path,
) -> None:
    """Export produces valid .pbs.json v1.0.0 and .pbsv ZIP with verified checksums."""
    video_id = _seed_full_video_workflow(api_client, synthetic_mp4)
    engine = api_client.app.state.engine  # type: ignore[union-attr]

    with Session(engine) as db:
        pkg = build_annotation_package(db, video_id)
        assert pkg.schema_version == "1.0.0"
        assert pkg.video.coordinate_origin == "top_left"
        assert pkg.study_metrics.num_experts == 2
        assert len(pkg.tracks) == 1
        assert len(pkg.tracks[0].keyframes) == 2
        assert len(pkg.events) == 1
        assert pkg.events[0].agreement.expert_count == 2
        assert len(pkg.events[0].mentions) >= 1

        json_path = export_sidecar_json(db, tmp_settings, video_id)
        assert json_path.exists()
        assert json_path.name.endswith(".pbs.json")
        parsed = json.loads(json_path.read_text(encoding="utf-8"))
        assert parsed["schema_version"] == "1.0.0"

        bundle_path = export_pbsv_bundle(db, tmp_settings, video_id)
        assert bundle_path.exists()
        assert bundle_path.suffix == ".pbsv"

    with zipfile.ZipFile(bundle_path, "r") as zf:
        names = set(zf.namelist())
        assert {"video.mp4", "annotations.pbs.json", "manifest.json"}.issubset(names)
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["schema_version"] == "1.0.0"
        video_bytes = zf.read("video.mp4")
        json_bytes = zf.read("annotations.pbs.json")
        assert manifest["checksums"]["video.mp4"] == hashlib.sha256(video_bytes).hexdigest()
        assert (
            manifest["checksums"]["annotations.pbs.json"] == hashlib.sha256(json_bytes).hexdigest()
        )


def test_export_api_endpoints(
    api_client: TestClient,
    synthetic_mp4: Path,
) -> None:
    """GET /export/json and POST /export/bundle download valid artifacts; 404 on missing."""
    assert api_client.get("/api/videos/99999/export/json").status_code == 404
    assert api_client.post("/api/videos/99999/export/bundle").status_code == 404

    video_id = _seed_full_video_workflow(api_client, synthetic_mp4)

    json_resp = api_client.get(f"/api/videos/{video_id}/export/json")
    assert json_resp.status_code == 200
    assert json_resp.json()["schema_version"] == "1.0.0"

    bundle_resp = api_client.post(f"/api/videos/{video_id}/export/bundle")
    assert bundle_resp.status_code == 200
    assert bundle_resp.headers["content-type"] == "application/zip"
    assert len(bundle_resp.content) > 100

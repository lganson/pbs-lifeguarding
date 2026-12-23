from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from sqlmodel import Session

from pbs_lifeguarding.models import ExpertSession, TranscriptSegment, Video
from pbs_lifeguarding.providers.consensus import ExpertMention, HeuristicConsensusProvider
from pbs_lifeguarding.services.irr import compute_krippendorff_alpha


def test_krippendorff_alpha_nominal_cases() -> None:
    """Krippendorff's alpha handles perfect, partial-with-missing, and degenerate matrices."""
    # Perfect agreement across 3 raters and 4 units
    perfect = [
        [1, 0, 1, 0],
        [1, 0, 1, 0],
        [1, 0, 1, 0],
    ]
    assert compute_krippendorff_alpha(perfect) == 1.0

    # Partial agreement with missing values
    partial: list[list[int | None]] = [
        [1, 1, 0, None, 1],
        [1, 0, 0, 0, 1],
        [1, 1, None, 0, 0],
    ]
    alpha = compute_krippendorff_alpha(partial)
    assert alpha is not None
    assert 0.0 < alpha < 1.0

    # Degenerate: single rater or constant single category -> None (no ZeroDivisionError)
    assert compute_krippendorff_alpha([[1, 0, 1]]) is None
    assert compute_krippendorff_alpha([[1, 1, 1], [1, 1, 1]]) is None


def test_heuristic_consensus_provider_clusters_overlapping_mentions() -> None:
    """Overlapping mentions from multiple experts cluster into one canonical event."""
    mentions = [
        ExpertMention(
            session_id=1,
            expert_name="exp_01",
            start_time_s=10.0,
            end_time_s=14.0,
            text="boy in blue shorts struggling",
        ),
        ExpertMention(
            session_id=2,
            expert_name="exp_02",
            start_time_s=11.5,
            end_time_s=15.0,
            text="kid in blue shorts going under",
        ),
        ExpertMention(
            session_id=3,
            expert_name="exp_03",
            start_time_s=40.0,
            end_time_s=43.0,
            text="girl running on pool deck",
        ),
    ]
    provider = HeuristicConsensusProvider(time_gap_s=4.0)
    proposals = provider.cluster_mentions(mentions, total_experts=3)
    assert len(proposals) == 2

    first = proposals[0]
    assert first.expert_count == 2
    assert first.total_experts == 3
    assert round(first.agreement_score, 4) == round(2 / 3, 4)
    assert first.start_time_s == 10.0
    assert first.end_time_s == 15.0


def test_heuristic_consensus_clusters_stems_compounds_and_fuzzy_matches() -> None:
    """Overlapping mentions with stemmed/compound wording cluster together."""
    mentions = [
        ExpertMention(
            session_id=1,
            expert_name="exp_01",
            start_time_s=11.01,
            end_time_s=12.73,
            text="Now the tool head is homing.",
        ),
        ExpertMention(
            session_id=2,
            expert_name="exp_02",
            start_time_s=11.25,
            end_time_s=12.25,
            text="Toolhead homes",
        ),
        ExpertMention(
            session_id=1,
            expert_name="exp_01",
            start_time_s=17.0,
            end_time_s=18.0,
            text="Select file",
        ),
        ExpertMention(
            session_id=2,
            expert_name="exp_02",
            start_time_s=27.16,
            end_time_s=28.70,
            text="We are selecting a file.",
        ),
    ]
    provider = HeuristicConsensusProvider(time_gap_s=4.0)
    proposals = provider.cluster_mentions(mentions, total_experts=2)
    assert len(proposals) == 3

    homing = proposals[0]
    assert homing.expert_count == 2
    assert homing.total_experts == 2
    assert homing.agreement_score == 1.0
    assert homing.start_time_s == 11.01
    assert homing.end_time_s == 12.73


def test_consensus_api_run_review_merge_split_lock(
    api_client: TestClient,
    db_session: Session,
    synthetic_mp4: Path,
) -> None:
    """End-to-end consensus generation, review, merge, split, lock, and immutability."""
    with synthetic_mp4.open("rb") as f:
        vid_resp = api_client.post(
            "/api/videos/upload",
            files={"file": ("consensus_pool.mp4", f, "video/mp4")},
            data={"normalize_cfr": "false"},
        )
    assert vid_resp.status_code == 201
    video_id = vid_resp.json()["id"]

    # Create 2 expert sessions with aligned transcript segments
    engine = api_client.app.state.engine  # type: ignore[union-attr]
    with Session(engine) as db:
        v = db.get(Video, video_id)
        assert v is not None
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
                    end_video_s=0.3,
                    start_rec_ms=100,
                    end_rec_ms=300,
                    text="boy in blue shorts drowning",
                ),
                TranscriptSegment(
                    session_id=s2.id,
                    start_video_s=0.15,
                    end_video_s=0.35,
                    start_rec_ms=150,
                    end_rec_ms=350,
                    text="boy in blue shorts struggling",
                ),
            ]
        )
        db.commit()

    # Run consensus
    run_resp = api_client.post(f"/api/videos/{video_id}/consensus/run")
    assert run_resp.status_code == 200
    summary = run_resp.json()
    assert summary["study_metrics"]["num_experts"] == 2
    assert len(summary["events"]) == 1
    assert len(summary["expert_timelines"]) == 2
    event_id = summary["events"][0]["id"]

    # Patch event
    patch_resp = api_client.patch(
        f"/api/events/{event_id}",
        json={"canonical_label": "boy in blue shorts distress", "category": "drowning"},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["canonical_label"] == "boy in blue shorts distress"

    # Out-of-range split -> 400
    bad_split = api_client.post(f"/api/events/{event_id}/split", json={"split_time_s": 99.0})
    assert bad_split.status_code == 400

    # Valid split -> 2 events
    split_resp = api_client.post(f"/api/events/{event_id}/split", json={"split_time_s": 0.22})
    assert split_resp.status_code == 200
    split_events = split_resp.json()
    assert len(split_events) == 2

    # Merge them back
    merge_resp = api_client.post(
        "/api/events/merge",
        json={
            "event_ids": [split_events[0]["id"], split_events[1]["id"]],
            "canonical_label": "merged drowning event",
        },
    )
    assert merge_resp.status_code == 200
    merged_id = merge_resp.json()["id"]

    # Lock event -> subsequent mutations return 409
    lock_resp = api_client.post(f"/api/events/{merged_id}/lock")
    assert lock_resp.status_code == 200
    assert lock_resp.json()["is_locked"] is True

    assert (
        api_client.patch(f"/api/events/{merged_id}", json={"canonical_label": "nope"}).status_code
        == 409
    )
    assert (
        api_client.post(f"/api/events/{merged_id}/split", json={"split_time_s": 0.2}).status_code
        == 409
    )
    assert api_client.delete(f"/api/events/{merged_id}").status_code == 409

    # Re-running consensus preserves locked events
    rerun_resp = api_client.post(f"/api/videos/{video_id}/consensus/run")
    assert rerun_resp.status_code == 200
    locked_ids = [e["id"] for e in rerun_resp.json()["events"] if e["is_locked"]]
    assert merged_id in locked_ids

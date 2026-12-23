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


def test_heuristic_consensus_clusters_same_name_sessions_and_simultaneous_events() -> None:
    """Simultaneous cross-session mentions cluster even with same expert_name or different words."""
    mentions = [
        ExpertMention(
            session_id=1,
            expert_name="expert_01",
            start_time_s=48.89,
            end_time_s=50.11,
            text="The print is starting.",
        ),
        ExpertMention(
            session_id=2,
            expert_name="expert_01",
            start_time_s=49.10,
            end_time_s=49.98,
            text="The plotter is drawing.",
        ),
        # Same-session different wording within 1.5s should NOT falsely merge
        ExpertMention(
            session_id=1,
            expert_name="expert_01",
            start_time_s=70.0,
            end_time_s=71.0,
            text="Print canceled.",
        ),
        ExpertMention(
            session_id=1,
            expert_name="expert_01",
            start_time_s=71.2,
            end_time_s=72.0,
            text="Laser fan turns off.",
        ),
    ]
    provider = HeuristicConsensusProvider(time_gap_s=4.0, direct_overlap_s=1.5)
    proposals = provider.cluster_mentions(mentions, total_experts=2)
    assert len(proposals) == 3

    first = proposals[0]
    assert first.expert_count == 2
    assert first.total_experts == 2
    assert first.agreement_score == 1.0
    assert first.start_time_s == 48.89
    assert first.end_time_s == 50.11


def test_consensus_summary_includes_mentions_clicks_and_overlap_candidates(
    api_client: TestClient,
    synthetic_mp4: Path,
) -> None:
    """Consensus summary enriches events with mentions, clicks, mean pos, and overlap candidates."""
    with synthetic_mp4.open("rb") as f:
        vid_resp = api_client.post(
            "/api/videos/upload",
            files={"file": ("enriched_consensus.mp4", f, "video/mp4")},
            data={"normalize_cfr": "false"},
        )
    assert vid_resp.status_code == 201
    video_id = vid_resp.json()["id"]

    engine = api_client.app.state.engine  # type: ignore[union-attr]
    with Session(engine) as db:
        from pbs_lifeguarding.models import ClickMarker

        s1 = ExpertSession(video_id=video_id, expert_name="expert_01")
        s2 = ExpertSession(video_id=video_id, expert_name="expert_01")
        db.add_all([s1, s2])
        db.commit()
        db.refresh(s1)
        db.refresh(s2)
        assert s1.id is not None and s2.id is not None
        db.add_all(
            [
                TranscriptSegment(
                    session_id=s1.id,
                    start_video_s=17.0,
                    end_video_s=18.0,
                    start_rec_ms=17000,
                    end_rec_ms=18000,
                    text="Select file",
                ),
                TranscriptSegment(
                    session_id=s2.id,
                    start_video_s=26.0,
                    end_video_s=27.0,
                    start_rec_ms=26000,
                    end_rec_ms=27000,
                    text="Selecting a file.",
                ),
                ClickMarker(
                    session_id=s1.id,
                    x_norm=0.60,
                    y_norm=0.40,
                    video_time_s=17.5,
                    recording_ms=17500,
                    note="file button",
                ),
                ClickMarker(
                    session_id=s2.id,
                    x_norm=0.64,
                    y_norm=0.44,
                    video_time_s=26.5,
                    recording_ms=26500,
                    note="",
                ),
            ]
        )
        db.commit()

    # Default time_gap_s=4.0 -> 2 separate events, but overlap_candidate_ids links them
    run_resp = api_client.post(f"/api/videos/{video_id}/consensus/run")
    assert run_resp.status_code == 200
    summary = run_resp.json()
    assert summary["study_metrics"]["num_experts"] == 2
    events = summary["events"]
    assert len(events) == 2

    ev0, ev1 = events[0], events[1]
    assert ev0["total_experts"] == 2
    assert len(ev0["contributing_mentions"]) == 1
    assert ev0["contributing_mentions"][0]["text"] == "Select file"
    assert len(ev0["nearby_clicks"]) == 1
    assert ev0["mean_click_pos"] == {"x_norm": 0.6, "y_norm": 0.4, "count": 1}
    assert ev1["id"] in ev0["overlap_candidate_ids"]
    assert ev0["id"] in ev1["overlap_candidate_ids"]

    # Widened time_gap_s=12.0 -> merges both into 1 event with 2/2 agreement
    wide_resp = api_client.post(f"/api/videos/{video_id}/consensus/run?time_gap_s=12.0")
    assert wide_resp.status_code == 200
    wide_events = wide_resp.json()["events"]
    assert len(wide_events) == 1
    merged_ev = wide_events[0]
    assert merged_ev["expert_count"] == 2
    assert merged_ev["total_experts"] == 2
    assert merged_ev["agreement_score"] == 1.0
    assert len(merged_ev["contributing_mentions"]) == 2
    assert merged_ev["mean_click_pos"] == {"x_norm": 0.62, "y_norm": 0.42, "count": 2}

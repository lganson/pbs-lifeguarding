from __future__ import annotations

import difflib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from pbs_lifeguarding.config import AppSettings

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "at",
    "by",
    "for",
    "in",
    "is",
    "near",
    "now",
    "of",
    "on",
    "or",
    "the",
    "to",
    "we",
    "with",
}


@dataclass(frozen=True)
class ExpertMention:
    """Single expert's timestamped observation from transcript or click marker."""

    session_id: int
    expert_name: str
    start_time_s: float
    end_time_s: float
    text: str


@dataclass(frozen=True)
class ConsensusProposal:
    """Proposed canonical event clustered across one or more expert mentions."""

    canonical_label: str
    category: str
    start_time_s: float
    end_time_s: float
    expert_count: int
    total_experts: int
    agreement_score: float
    mention_texts: list[str] = field(default_factory=list)


class ConsensusProvider(Protocol):
    """Protocol for swappable local or cloud multi-expert consensus clustering."""

    def cluster_mentions(
        self,
        mentions: Sequence[ExpertMention],
        *,
        total_experts: int,
    ) -> list[ConsensusProposal]:
        """Cluster expert mentions into canonical event proposals."""
        ...


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


def _stem(token: str) -> str:
    for suffix in ("ing", "es", "ed", "s"):
        if len(token) >= len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def _texts_similar(text_a: str, text_b: str) -> bool:
    tokens_a = _tokenize(text_a)
    tokens_b = _tokenize(text_b)
    if not tokens_a or not tokens_b:
        return True

    stems_a = {_stem(t) for t in tokens_a}
    stems_b = {_stem(t) for t in tokens_b}
    if stems_a & stems_b:
        return True

    compact_a = "".join(tokens_a)
    compact_b = "".join(tokens_b)
    if any(len(s) >= 3 and s in compact_b for s in stems_a):
        return True
    if any(len(s) >= 3 and s in compact_a for s in stems_b):
        return True

    return difflib.SequenceMatcher(None, compact_a, compact_b).ratio() >= 0.48


def _infer_category(text: str) -> str:
    lower = text.lower()
    if any(k in lower for k in ("drown", "submerg", "under", "sink")):
        return "drowning"
    if any(k in lower for k in ("struggl", "distress", "panic", "climb")):
        return "distress"
    if any(k in lower for k in ("run", "push", "dive", "rule", "horseplay")):
        return "rule_violation"
    return "event"


class HeuristicConsensusProvider:
    """Deterministic local clustering using temporal proximity + token overlap."""

    def __init__(self, time_gap_s: float = 4.0, direct_overlap_s: float = 1.5) -> None:
        self.time_gap_s = time_gap_s
        self.direct_overlap_s = direct_overlap_s

    def cluster_mentions(
        self,
        mentions: Sequence[ExpertMention],
        *,
        total_experts: int,
    ) -> list[ConsensusProposal]:
        if not mentions:
            return []

        ordered = sorted(mentions, key=lambda m: (m.start_time_s, m.end_time_s))
        clusters: list[list[ExpertMention]] = []

        for mention in ordered:
            placed = False
            for cluster in clusters:
                c_start = min(c.start_time_s for c in cluster)
                c_end = max(c.end_time_s for c in cluster)
                overlaps_time = (
                    mention.start_time_s <= c_end + self.time_gap_s
                    and mention.end_time_s >= c_start - self.time_gap_s
                )
                if not overlaps_time:
                    continue
                cluster_sessions = {c.session_id for c in cluster}
                is_direct_cross_session_overlap = (
                    mention.session_id not in cluster_sessions
                    and mention.start_time_s <= c_end + self.direct_overlap_s
                    and mention.end_time_s >= c_start - self.direct_overlap_s
                )
                if is_direct_cross_session_overlap or any(
                    _texts_similar(mention.text, c.text) for c in cluster
                ):
                    cluster.append(mention)
                    placed = True
                    break
            if not placed:
                clusters.append([mention])

        denom = max(1, total_experts)
        proposals: list[ConsensusProposal] = []
        for cluster in clusters:
            unique_sessions = {c.session_id for c in cluster}
            expert_count = len(unique_sessions)
            representative = max(cluster, key=lambda c: len(c.text))
            combined_text = " ".join(c.text for c in cluster)
            proposals.append(
                ConsensusProposal(
                    canonical_label=representative.text.strip() or "Unnamed event",
                    category=_infer_category(combined_text),
                    start_time_s=round(min(c.start_time_s for c in cluster), 3),
                    end_time_s=round(max(c.end_time_s for c in cluster), 3),
                    expert_count=expert_count,
                    total_experts=denom,
                    agreement_score=round(min(1.0, expert_count / denom), 4),
                    mention_texts=[c.text for c in cluster],
                )
            )
        return proposals


_OLLAMA_PRESET_MODELS: dict[str, str] = {
    "light": "qwen2.5:7b",
    "balanced": "qwen2.5:14b",
    "high-accuracy": "qwen2.5:32b",
}


def _parse_llm_proposals(
    raw_json: str,
    *,
    total_experts: int,
) -> list[ConsensusProposal]:
    data: Any = json.loads(raw_json)
    items = data.get("events", data) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("LLM consensus response must be a JSON object with 'events' list")

    denom = max(1, total_experts)
    proposals: list[ConsensusProposal] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        expert_count = max(1, int(item.get("expert_count", 1)))
        start_s = max(0.0, float(item.get("start_time_s", 0.0)))
        end_s = max(start_s, float(item.get("end_time_s", start_s)))
        proposals.append(
            ConsensusProposal(
                canonical_label=str(item.get("canonical_label", "Unnamed event")).strip(),
                category=str(item.get("category", "event")).strip() or "event",
                start_time_s=round(start_s, 3),
                end_time_s=round(end_s, 3),
                expert_count=min(expert_count, denom),
                total_experts=denom,
                agreement_score=round(min(1.0, expert_count / denom), 4),
            )
        )
    return proposals


def _build_consensus_prompt(mentions: Sequence[ExpertMention], total_experts: int) -> str:
    payload = [
        {
            "expert": m.expert_name,
            "start_s": m.start_time_s,
            "end_s": m.end_time_s,
            "text": m.text,
        }
        for m in mentions
    ]
    return (
        f"You are analyzing {total_experts} lifeguard experts' timestamped observations.\n"
        "Cluster overlapping observations of the same incident into canonical events.\n"
        'Return strict JSON: {"events": [{"canonical_label": str, "category": '
        '"drowning|distress|rule_violation|event", "start_time_s": float, '
        '"end_time_s": float, "expert_count": int}]}.\n'
        f"Observations:\n{json.dumps(payload)}"
    )


class OllamaConsensusProvider:
    """Local Ollama LLM consensus clustering backend."""

    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def cluster_mentions(
        self,
        mentions: Sequence[ExpertMention],
        *,
        total_experts: int,
    ) -> list[ConsensusProposal]:
        if not mentions:
            return []
        prompt = _build_consensus_prompt(mentions, total_experts)
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "format": "json",
                "stream": False,
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
        return _parse_llm_proposals(content, total_experts=total_experts)


class OpenAICompatibleConsensusProvider:
    """Optional cloud/self-hosted OpenAI-compatible LLM consensus clustering."""

    def __init__(self, api_url: str, api_key: str, model: str) -> None:
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def cluster_mentions(
        self,
        mentions: Sequence[ExpertMention],
        *,
        total_experts: int,
    ) -> list[ConsensusProposal]:
        if not mentions:
            return []
        prompt = _build_consensus_prompt(mentions, total_experts)
        resp = httpx.post(
            f"{self.api_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"},
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return _parse_llm_proposals(content, total_experts=total_experts)


def get_consensus_provider(settings: AppSettings, *, time_gap_s: float = 4.0) -> ConsensusProvider:
    """Resolve configured ConsensusProvider."""
    if settings.consensus_provider == "ollama":
        model = settings.llm_model or _OLLAMA_PRESET_MODELS.get(
            settings.hardware_preset, "qwen2.5:14b"
        )
        return OllamaConsensusProvider(base_url=settings.ollama_base_url, model=model)
    if settings.consensus_provider == "openai-compatible":
        if not settings.llm_api_url or not settings.llm_api_key:
            raise ValueError(
                "PBS_LLM_API_URL and PBS_LLM_API_KEY must be set for openai-compatible consensus"
            )
        return OpenAICompatibleConsensusProvider(
            api_url=settings.llm_api_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model or "gpt-4o-mini",
        )
    return HeuristicConsensusProvider(time_gap_s=time_gap_s)

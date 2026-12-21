from __future__ import annotations

from collections import Counter
from collections.abc import Sequence


def compute_krippendorff_alpha(matrix: Sequence[Sequence[int | None]]) -> float | None:
    """Compute nominal Krippendorff's alpha for a raters x units matrix.

    Returns None when there are fewer than 2 raters, fewer than 2 pairable
    observations, or zero expected disagreement (constant matrix).
    """
    if len(matrix) < 2:
        return None
    num_units = len(matrix[0]) if matrix else 0
    if num_units == 0:
        return None

    total_n = 0
    value_counts: Counter[int] = Counter()
    do_num = 0.0

    for u in range(num_units):
        unit_vals = [row[u] for row in matrix if u < len(row) and row[u] is not None]
        m_u = len(unit_vals)
        if m_u < 2:
            continue
        total_n += m_u
        counts_u = Counter(v for v in unit_vals if v is not None)
        value_counts.update(counts_u)
        disagreement_pairs = sum(counts_u[c] * (m_u - counts_u[c]) for c in counts_u)
        do_num += disagreement_pairs / (m_u - 1)

    if total_n < 2:
        return None

    de_num = sum(n_c * (total_n - n_c) for n_c in value_counts.values())
    if de_num == 0:
        return None

    d_o = do_num / total_n
    d_e = de_num / (total_n * (total_n - 1))
    if d_e == 0.0:
        return None
    return round(1.0 - (d_o / d_e), 4)


def build_time_binned_matrix(
    expert_intervals: Sequence[Sequence[tuple[float, float]]],
    *,
    duration_s: float,
    bin_size_s: float = 2.0,
) -> list[list[int | None]]:
    """Build a binary presence/absence matrix across time bins for each expert."""
    if not expert_intervals or duration_s <= 0.0 or bin_size_s <= 0.0:
        return []
    num_bins = max(1, int(duration_s / bin_size_s) + (1 if duration_s % bin_size_s > 0 else 0))
    matrix: list[list[int | None]] = []
    for intervals in expert_intervals:
        row: list[int | None] = []
        for b in range(num_bins):
            b_start = b * bin_size_s
            b_end = (b + 1) * bin_size_s
            active = any(s <= b_end and e >= b_start for s, e in intervals)
            row.append(1 if active else 0)
        matrix.append(row)
    return matrix

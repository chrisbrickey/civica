"""Choice of which sections from which to draw.

This section choice functionality may only apply to quizzes.
Section choice for lessons is slightly different because
they must consider heavily the topic requested by the user's prompt."""


import random
from collections.abc import Mapping

from civica.domain.source_ref import SourceRef
from civica.reflection.displayed import DisplayReport


def pick_sections(
    report: DisplayReport, credit: Mapping[SourceRef, float], n: int, rng: random.Random
) -> list[SourceRef]:
    """Up to n distinct sections: gaps in random order, then displayed ones by lowest credit."""
    if n < 1:
        return []
    gaps = list(report.gaps)
    rng.shuffle(gaps)
    picked = gaps[:n]
    if len(picked) < n:
        # A random tiebreaker is drawn once per section, so equal credit is ordered by the random source.
        ranked = sorted((credit.get(s, 0.0), rng.random(), i) for i, s in enumerate(report.displayed))
        picked += [report.displayed[i] for _, _, i in ranked[: n - len(picked)]]
    return picked

"""Event-count windows and evaluation targets for an already aligned event stream."""

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence


def fixed_count_windows(event_count: int, width: int) -> Iterator[slice]:
    """Partition indices in chronological order, retaining the final partial window."""
    if type(event_count) is not int or event_count < 0:
        raise ValueError("event_count must be a non-negative integer")
    if type(width) is not int or width < 1:
        raise ValueError("width must be a positive integer")
    for start in range(0, event_count, width):
        yield slice(start, min(start + width, event_count))


def evaluation_target(
    native_labels: Sequence[str | None], mapping: Mapping[str, str]
) -> str | None:
    """Vote on annotated native labels first, then map the winner to a shared label.

    Ties go to the first observed label. None denotes a missing annotation.
    Callers must supply an explicit mapping for the winning label.
    """
    votes = Counter(label for label in native_labels if label is not None)
    if not votes:
        return None
    winner = max(votes, key=votes.__getitem__)
    if winner not in mapping:
        raise ValueError(f"Missing mapping for native label {winner!r}")
    return mapping[winner]

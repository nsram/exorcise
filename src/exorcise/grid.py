"""A reusable questionnaire definition with named reversals."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ._validation import bounds, item_names


@dataclass(frozen=True)
class Grid:
    """Ordered response columns, numeric bounds, reversed items and agreement end."""

    items: Sequence[str]
    scale: tuple[float, float]
    reverse: Sequence[str] = ()
    agree: str = "high"

    def __post_init__(self):
        object.__setattr__(self, "items", tuple(item_names(self.items)))
        object.__setattr__(self, "scale", bounds(self.scale))
        if (
            isinstance(self.reverse, str)
            or len(set(self.reverse)) != len(self.reverse)
            or set(self.reverse) - set(self.items)
        ):
            raise ValueError("reverse must list unique names from items")
        object.__setattr__(self, "reverse", tuple(self.reverse))
        if self.agree not in ("low", "high"):
            raise ValueError("agree must be low or high")

    @property
    def key(self) -> dict[str, int]:
        """Map original column names to keep (1) or reverse (0)."""
        reverse = set(self.reverse)
        return {name: int(name not in reverse) for name in self.items}

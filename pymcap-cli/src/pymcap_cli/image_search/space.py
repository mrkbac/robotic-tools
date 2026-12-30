"""Which vectors can be compared. Imports nothing, so that the catalog can name the space."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VectorSpace:
    """All vectors of one model that were made the same way.

    The storage and the search work with any space. Several can be in one database, but a search
    sees only one of them.
    """

    name: str
    """Stored with every vector. Change it with the weights, the crops, or the preprocessing."""
    dimensions: int
    """A multiple of 64."""
    crops: int
    """Vectors per picture: the whole one, and then its parts, if any, to find small objects."""

    @property
    def bit_words(self) -> int:
        """How many 64-bit words the vector takes with 1 bit per number."""
        return self.dimensions // 64


SIGLIP2_B32 = VectorSpace("siglip2-b32-256/quarters/1", dimensions=768, crops=5)

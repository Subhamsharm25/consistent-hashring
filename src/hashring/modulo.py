"""The naive baseline: ``hash(key) % N`` sharding.

Kept deliberately tiny. It exists so the benchmark can measure, on identical
keys, how much better consistent hashing behaves when the node set changes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Hashable, Sequence


def _stable_hash(key: Hashable) -> int:
    return int.from_bytes(hashlib.blake2b(repr(key).encode(), digest_size=8).digest(), "big")


class ModuloShard:
    """Assign keys to an ordered list of nodes with ``hash(key) % len(nodes)``."""

    def __init__(self, nodes: Sequence[Hashable]) -> None:
        self._nodes = list(nodes)
        if not self._nodes:
            raise ValueError("need at least one node")

    @property
    def nodes(self) -> list[Hashable]:
        return list(self._nodes)

    def get(self, key: Hashable) -> Hashable:
        return self._nodes[_stable_hash(key) % len(self._nodes)]

"""Consistent hashing ring.

Why this exists
---------------
When you spread keys (cache entries, shards, session owners) across a set of
servers with ``hash(key) % N``, changing ``N`` by one remaps almost every key:
roughly ``(N-1)/N`` of them move. For a cache that means a near-total miss
storm; for a shard map it means moving almost all the data. Consistent hashing
places both servers and keys on a fixed ring so that adding or removing one
server only disturbs its neighbours: about ``1/N`` of the keys move, and no
others. See ``bench.py`` for the measured difference.

Design
------
* Each node is hashed onto a 64-bit ring at ``vnodes * weight`` *virtual*
  points. Virtual nodes smooth out the otherwise lumpy distribution you get
  from hashing a handful of servers onto a circle.
* ``get(key)`` hashes the key and walks clockwise to the first virtual node
  (binary search over a sorted array of ring positions).
* The hash is BLAKE2b truncated to 64 bits - fast, well distributed and
  available in the standard library, so the ring has no third-party deps.

Complexity
----------
* build / add / remove node: ``O(V log V)`` where ``V`` is the total number of
  virtual points (sorting the ring).
* ``get``: ``O(log V)`` binary search.
* memory: one 64-bit int plus one node reference per virtual point, i.e.
  ``O(sum(vnodes * weight))``.
"""

from __future__ import annotations

import bisect
import hashlib
from collections.abc import Hashable, Iterable, Mapping

_RING_BITS = 64
_RING_MASK = (1 << _RING_BITS) - 1


def _hash(data: str) -> int:
    """Map a string onto the 64-bit ring with BLAKE2b."""
    digest = hashlib.blake2b(data.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") & _RING_MASK


class HashRing:
    """A consistent-hashing ring with weighted virtual nodes.

    Parameters
    ----------
    nodes:
        Optional initial nodes. Either an iterable of node names, or a mapping
        of ``node -> weight`` (an integer >= 1). Weight multiplies how many
        virtual points the node receives, so a weight-2 node attracts about
        twice the keys of a weight-1 node.
    vnodes:
        Base number of virtual points per unit of weight (default 150). More
        virtual points means a smoother key distribution at the cost of memory
        and a slower rebuild.
    """

    def __init__(
        self,
        nodes: Iterable[Hashable] | Mapping[Hashable, int] | None = None,
        *,
        vnodes: int = 150,
    ) -> None:
        if vnodes < 1:
            raise ValueError("vnodes must be >= 1")
        self.vnodes = vnodes
        self._weights: dict[Hashable, int] = {}
        # Parallel sorted arrays: _keys[i] is a ring position, _nodes[i] its owner.
        self._keys: list[int] = []
        self._nodes: list[Hashable] = []
        if nodes is not None:
            if isinstance(nodes, Mapping):
                for node, weight in nodes.items():
                    self.add(node, weight=weight)
            else:
                for node in nodes:
                    self.add(node)

    # ------------------------------------------------------------------ state
    @property
    def nodes(self) -> list[Hashable]:
        """The distinct nodes currently on the ring, in insertion-sorted order."""
        return sorted(self._weights, key=repr)

    def weight(self, node: Hashable) -> int:
        """Weight of ``node`` (raises ``KeyError`` if it is not on the ring)."""
        return self._weights[node]

    def __len__(self) -> int:
        return len(self._weights)

    def __contains__(self, node: object) -> bool:
        return node in self._weights

    def _points(self, node: Hashable, weight: int) -> list[int]:
        count = self.vnodes * weight
        return [_hash(f"{node!r}#{i}") for i in range(count)]

    # --------------------------------------------------------------- mutation
    def add(self, node: Hashable, *, weight: int = 1) -> None:
        """Add ``node`` (or change its weight) and rebuild the ring index."""
        if weight < 1:
            raise ValueError("weight must be >= 1")
        if node in self._weights:
            self.remove(node)
        self._weights[node] = weight
        for point in self._points(node, weight):
            # Collisions across the 64-bit space are astronomically unlikely;
            # if two points land on the same position, insertion order breaks
            # the tie deterministically and only one key range is affected.
            idx = bisect.bisect(self._keys, point)
            self._keys.insert(idx, point)
            self._nodes.insert(idx, node)

    def remove(self, node: Hashable) -> None:
        """Remove ``node`` from the ring (raises ``KeyError`` if absent)."""
        if node not in self._weights:
            raise KeyError(node)
        del self._weights[node]
        kept = [(k, n) for k, n in zip(self._keys, self._nodes, strict=True) if n != node]
        self._keys = [k for k, _ in kept]
        self._nodes = [n for _, n in kept]

    # ----------------------------------------------------------------- lookup
    def get(self, key: Hashable) -> Hashable:
        """Return the node that owns ``key`` (walking clockwise on the ring)."""
        if not self._keys:
            raise KeyError("ring is empty")
        h = _hash(repr(key))
        idx = bisect.bisect(self._keys, h)
        if idx == len(self._keys):  # wrapped past the last point
            idx = 0
        return self._nodes[idx]

    def get_replicas(self, key: Hashable, n: int) -> list[Hashable]:
        """Return up to ``n`` distinct nodes for ``key``, clockwise from its owner.

        Useful for replication: the first is the primary, the rest are the next
        distinct nodes around the ring.
        """
        if n < 1:
            raise ValueError("n must be >= 1")
        if not self._keys:
            raise KeyError("ring is empty")
        h = _hash(repr(key))
        start = bisect.bisect(self._keys, h)
        result: list[Hashable] = []
        size = len(self._keys)
        for step in range(size):
            node = self._nodes[(start + step) % size]
            if node not in result:
                result.append(node)
                if len(result) == n or len(result) == len(self._weights):
                    break
        return result

    def distribution(self, keys: Iterable[Hashable]) -> dict[Hashable, int]:
        """Count how many of ``keys`` land on each node."""
        counts: dict[Hashable, int] = {node: 0 for node in self._weights}
        for key in keys:
            counts[self.get(key)] += 1
        return counts


def movement(before: HashRing, after: HashRing, keys: Iterable[Hashable]) -> float:
    """Fraction of ``keys`` whose owning node differs between two rings.

    This is the headline metric for consistent hashing: after adding or removing
    a node it should be close to ``1/N``, far below the ``(N-1)/N`` you get from
    modulo hashing.
    """
    keys = list(keys)
    if not keys:
        return 0.0
    moved = sum(1 for k in keys if before.get(k) != after.get(k))
    return moved / len(keys)

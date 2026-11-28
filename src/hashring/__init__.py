"""A small, well-tested consistent-hashing ring with virtual nodes and weights.

Public API:
    HashRing  - the ring itself (add/remove/get, weighted virtual nodes)
    movement  - fraction of keys that change owner between two rings
"""

from __future__ import annotations

from .ring import HashRing, movement

__all__ = ["HashRing", "movement"]
__version__ = "0.1.0"

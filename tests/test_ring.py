"""Unit tests for the ring: API behaviour and the core guarantees."""

from __future__ import annotations

import pytest

from hashring import HashRing, movement
from hashring.modulo import ModuloShard


def test_empty_ring_raises():
    ring = HashRing(vnodes=10)
    with pytest.raises(KeyError):
        ring.get("anything")


def test_add_remove_contains_len():
    ring = HashRing(vnodes=10)
    assert len(ring) == 0
    ring.add("a")
    ring.add("b")
    assert len(ring) == 2
    assert "a" in ring and "b" in ring
    ring.remove("a")
    assert "a" not in ring
    assert len(ring) == 1


def test_remove_absent_raises():
    ring = HashRing(["a"], vnodes=10)
    with pytest.raises(KeyError):
        ring.remove("missing")


def test_invalid_params():
    with pytest.raises(ValueError):
        HashRing(vnodes=0)
    with pytest.raises(ValueError):
        HashRing(["a"]).add("b", weight=0)


def test_deterministic_mapping():
    r1 = HashRing(["a", "b", "c"], vnodes=50)
    r2 = HashRing(["c", "b", "a"], vnodes=50)  # insertion order must not matter
    for key in (f"key-{i}" for i in range(500)):
        assert r1.get(key) == r2.get(key)


def test_every_key_maps_to_a_live_node():
    nodes = ["n0", "n1", "n2", "n3"]
    ring = HashRing(nodes, vnodes=40)
    for i in range(1000):
        assert ring.get(i) in nodes


def test_init_from_weight_mapping():
    ring = HashRing({"big": 3, "small": 1}, vnodes=100)
    assert ring.weight("big") == 3
    assert ring.weight("small") == 1
    counts = ring.distribution(range(20000))
    # The weight-3 node should attract roughly 3x the keys (loose bounds).
    assert counts["big"] > counts["small"] * 2


def test_readd_changes_weight():
    ring = HashRing(["a", "b"], vnodes=100)
    before = ring.distribution(range(10000))
    ring.add("a", weight=4)
    after = ring.distribution(range(10000))
    assert ring.weight("a") == 4
    assert after["a"] > before["a"]


def test_replicas_are_distinct_and_ordered():
    ring = HashRing(["a", "b", "c", "d"], vnodes=50)
    for i in range(200):
        reps = ring.get_replicas(i, 3)
        assert len(reps) == 3
        assert len(set(reps)) == 3
        assert reps[0] == ring.get(i)  # primary is the owner


def test_replicas_capped_at_node_count():
    ring = HashRing(["a", "b"], vnodes=50)
    assert set(ring.get_replicas("x", 5)) == {"a", "b"}


def test_adding_a_node_only_moves_keys_to_it():
    """The core guarantee: a new node steals keys but never shuffles the rest."""
    keys = [f"k{i}" for i in range(5000)]
    before = HashRing(["a", "b", "c"], vnodes=100)
    after = HashRing(["a", "b", "c"], vnodes=100)
    after.add("d")
    for k in keys:
        if before.get(k) != after.get(k):
            assert after.get(k) == "d"  # only ever moves onto the newcomer


def test_removing_a_node_only_remaps_its_own_keys():
    keys = [f"k{i}" for i in range(5000)]
    before = HashRing(["a", "b", "c", "d"], vnodes=100)
    after = HashRing(["a", "b", "c", "d"], vnodes=100)
    after.remove("d")
    for k in keys:
        if before.get(k) == "d":
            assert after.get(k) in {"a", "b", "c"}
        else:
            assert before.get(k) == after.get(k)  # untouched nodes keep their keys


def test_movement_is_near_one_over_n_vs_modulo():
    """Consistent hashing moves ~1/N of keys; modulo moves ~(N-1)/N."""
    keys = [f"k{i}" for i in range(20000)]
    nodes = [f"n{i}" for i in range(10)]

    before = HashRing(nodes, vnodes=200)
    after = HashRing(nodes, vnodes=200)
    after.add("n10")
    ch_moved = movement(before, after, keys)

    mod_before = ModuloShard(nodes)
    mod_after = ModuloShard([*nodes, "n10"])
    mod_moved = sum(1 for k in keys if mod_before.get(k) != mod_after.get(k)) / len(keys)

    assert ch_moved < 0.15  # close to 1/11 ~ 0.091
    assert mod_moved > 0.80  # modulo reshuffles almost everything
    assert ch_moved < mod_moved / 4


def test_balance_improves_with_more_vnodes():
    keys = list(range(50000))
    nodes = [f"n{i}" for i in range(10)]

    def imbalance(vnodes: int) -> float:
        counts = HashRing(nodes, vnodes=vnodes).distribution(keys)
        mean = sum(counts.values()) / len(counts)
        return max(counts.values()) / mean

    assert imbalance(200) < imbalance(1) * 0.9  # more vnodes -> flatter load
    assert imbalance(200) < 1.3  # within 30% of perfectly even


def test_nodes_property_lists_distinct_sorted_nodes():
    ring = HashRing(["c", "a", "b"], vnodes=10)
    assert ring.nodes == ["a", "b", "c"]


def test_weight_of_absent_node_raises():
    ring = HashRing(["a"], vnodes=10)
    with pytest.raises(KeyError):
        ring.weight("missing")


def test_replicas_invalid_n_raises():
    ring = HashRing(["a", "b"], vnodes=10)
    with pytest.raises(ValueError):
        ring.get_replicas("x", 0)


def test_replicas_on_empty_ring_raises():
    ring = HashRing(vnodes=10)
    with pytest.raises(KeyError):
        ring.get_replicas("x", 2)


def test_movement_with_no_keys_is_zero():
    before = HashRing(["a"], vnodes=10)
    after = HashRing(["a", "b"], vnodes=10)
    assert movement(before, after, []) == 0.0


def test_modulo_empty_nodes_raises():
    with pytest.raises(ValueError):
        ModuloShard([])


def test_modulo_nodes_property():
    shard = ModuloShard(["a", "b"])
    assert shard.nodes == ["a", "b"]

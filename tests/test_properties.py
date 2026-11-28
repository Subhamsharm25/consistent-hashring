"""Property-based and fuzz tests with Hypothesis.

These assert the invariants that must hold for *any* node set and *any* keys,
not just the hand-picked ones in test_ring.py.
"""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from hashring import HashRing, movement

node_names = st.text(min_size=1, max_size=8)
node_sets = st.lists(node_names, min_size=1, max_size=8, unique=True)
keys = st.lists(st.integers(min_value=-(10**6), max_value=10**6), min_size=1, max_size=300, unique=True)


@given(nodes=node_sets, ks=keys)
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_every_key_owned_by_a_live_node(nodes, ks):
    ring = HashRing(nodes, vnodes=30)
    live = set(nodes)
    for k in ks:
        assert ring.get(k) in live


@given(nodes=node_sets, ks=keys)
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_lookup_is_deterministic(nodes, ks):
    ring = HashRing(nodes, vnodes=30)
    first = [ring.get(k) for k in ks]
    second = [ring.get(k) for k in ks]
    assert first == second


@given(nodes=node_sets, ks=keys)
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_insertion_order_does_not_matter(nodes, ks):
    forward = HashRing(nodes, vnodes=30)
    backward = HashRing(list(reversed(nodes)), vnodes=30)
    for k in ks:
        assert forward.get(k) == backward.get(k)


@given(nodes=node_sets, newcomer=node_names, ks=keys)
@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_adding_node_only_moves_keys_to_newcomer(nodes, newcomer, ks):
    if newcomer in nodes:
        return
    before = HashRing(nodes, vnodes=30)
    after = HashRing(nodes, vnodes=30)
    after.add(newcomer)
    for k in ks:
        if before.get(k) != after.get(k):
            assert after.get(k) == newcomer


@given(nodes=st.lists(node_names, min_size=2, max_size=8, unique=True), ks=keys)
@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_removing_node_leaves_others_untouched(nodes, ks):
    victim = nodes[0]
    before = HashRing(nodes, vnodes=30)
    after = HashRing(nodes, vnodes=30)
    after.remove(victim)
    for k in ks:
        if before.get(k) != victim:
            assert before.get(k) == after.get(k)


@given(nodes=node_sets, newcomer=node_names, ks=keys)
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_add_then_remove_restores_mapping(nodes, newcomer, ks):
    if newcomer in nodes:
        return
    ring = HashRing(nodes, vnodes=30)
    original = [ring.get(k) for k in ks]
    ring.add(newcomer)
    ring.remove(newcomer)
    assert [ring.get(k) for k in ks] == original


@given(nodes=st.lists(node_names, min_size=2, max_size=6, unique=True), ks=keys, n=st.integers(1, 6))
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_replicas_distinct_and_capped(nodes, ks, n):
    ring = HashRing(nodes, vnodes=30)
    cap = min(n, len(nodes))
    for k in ks:
        reps = ring.get_replicas(k, n)
        assert len(reps) == len(set(reps))
        assert len(reps) == cap
        assert reps[0] == ring.get(k)


@given(nodes=node_sets, ks=keys)
@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_movement_against_self_is_zero(nodes, ks):
    ring = HashRing(nodes, vnodes=30)
    assert movement(ring, ring, ks) == 0.0

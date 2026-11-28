#!/usr/bin/env python3
"""Benchmarks + the balance/movement study for the consistent-hashing ring.

Everything here is deterministic (fixed key sets, standard-library hashing), so
``python bench.py`` regenerates exactly the numbers and plots committed under
``results/``. ``python bench.py --check`` regenerates them and asserts the
headline claims still hold - that is what CI runs so no result in the README can
silently drift.

Studies
-------
1. movement   - add/remove one node in a 10-node cluster and measure the
                fraction of keys that change owner, consistent hashing vs the
                ``hash % N`` baseline.
2. balance    - key-distribution imbalance (max load / mean load) as the number
                of virtual nodes grows, with the memory cost of each setting.
3. throughput - raw lookup speed of ``get()``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from hashring import HashRing, movement  # noqa: E402
from hashring.modulo import ModuloShard  # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

N_KEYS = 100_000
KEYS = [f"key-{i}" for i in range(N_KEYS)]
CLUSTER = [f"node-{i}" for i in range(10)]
VNODE_SETTINGS = [1, 5, 20, 50, 100, 200, 500]


def study_movement() -> dict:
    """How many keys move when the cluster changes by one node."""
    before = HashRing(CLUSTER, vnodes=200)

    grow = HashRing(CLUSTER, vnodes=200)
    grow.add("node-10")
    ch_add = movement(before, grow, KEYS)

    shrink = HashRing(CLUSTER, vnodes=200)
    shrink.remove("node-9")
    ch_remove = movement(before, shrink, KEYS)

    mod_before = ModuloShard(CLUSTER)
    mod_after = ModuloShard([*CLUSTER, "node-10"])
    mod_add = sum(1 for k in KEYS if mod_before.get(k) != mod_after.get(k)) / N_KEYS

    return {
        "n_nodes": len(CLUSTER),
        "ideal_add": 1 / (len(CLUSTER) + 1),
        "consistent_add": ch_add,
        "consistent_remove": ch_remove,
        "modulo_add": mod_add,
    }


def study_balance() -> list[dict]:
    """Load imbalance and memory as virtual-node count grows."""
    rows = []
    for vnodes in VNODE_SETTINGS:
        ring = HashRing(CLUSTER, vnodes=vnodes)
        counts = list(ring.distribution(KEYS).values())
        mean = statistics.mean(counts)
        rows.append(
            {
                "vnodes": vnodes,
                "ring_points": vnodes * len(CLUSTER),
                "max_over_mean": max(counts) / mean,
                "min_over_mean": min(counts) / mean,
                "cv_pct": statistics.pstdev(counts) / mean * 100,
            }
        )
    return rows


def study_throughput() -> dict:
    ring = HashRing(CLUSTER, vnodes=200)
    probe = KEYS[:20_000]
    t0 = time.perf_counter()
    for k in probe:
        ring.get(k)
    elapsed = time.perf_counter() - t0
    return {"lookups": len(probe), "seconds": elapsed, "lookups_per_sec": len(probe) / elapsed}


def plot_movement(m: dict) -> None:
    labels = ["Consistent\n(add node)", "Consistent\n(remove node)", "Modulo\n(add node)"]
    values = [m["consistent_add"] * 100, m["consistent_remove"] * 100, m["modulo_add"] * 100]
    colors = ["#2a9d8f", "#2a9d8f", "#e76f51"]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, values, color=colors)
    ideal_pct = m["ideal_add"] * 100
    ax.axhline(ideal_pct, ls="--", color="#264653", lw=1, label=f"ideal 1/(N+1) = {ideal_pct:.1f}%")
    ax.set_ylabel("keys that change owner (%)")
    ax.set_title("Key movement when the cluster changes by one node (N=10)")
    ax.legend()
    for bar, v in zip(bars, values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "movement.png", dpi=110)
    plt.close(fig)


def plot_balance(rows: list[dict]) -> None:
    vnodes = [r["vnodes"] for r in rows]
    max_over = [r["max_over_mean"] for r in rows]
    cv = [r["cv_pct"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(vnodes, max_over, "o-", color="#2a9d8f", label="max load / mean")
    ax1.axhline(1.0, ls="--", color="#264653", lw=1)
    ax1.set_xscale("log")
    ax1.set_xlabel("virtual nodes per node (log scale)")
    ax1.set_ylabel("max load / mean", color="#2a9d8f")
    ax2 = ax1.twinx()
    ax2.plot(vnodes, cv, "s--", color="#e76f51", label="coeff. of variation (%)")
    ax2.set_ylabel("coeff. of variation (%)", color="#e76f51")
    ax1.set_title("More virtual nodes flatten the load (N=10, 100k keys)")
    fig.tight_layout()
    fig.savefig(RESULTS / "balance.png", dpi=110)
    plt.close(fig)


def run() -> dict:
    RESULTS.mkdir(exist_ok=True)
    report = {
        "config": {"n_keys": N_KEYS, "cluster": len(CLUSTER), "vnode_settings": VNODE_SETTINGS},
        "movement": study_movement(),
        "balance": study_balance(),
        "throughput": study_throughput(),
    }
    (RESULTS / "bench.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_movement(report["movement"])
    plot_balance(report["balance"])
    return report


def print_tables(report: dict) -> None:
    m = report["movement"]
    print("\n== Key movement when one node is added/removed (N=10, 100k keys) ==")
    print(f"  consistent hashing, add node    : {m['consistent_add'] * 100:5.2f}%  (ideal {m['ideal_add'] * 100:.2f}%)")
    print(f"  consistent hashing, remove node : {m['consistent_remove'] * 100:5.2f}%")
    print(f"  modulo baseline, add node       : {m['modulo_add'] * 100:5.2f}%")
    print(f"  -> consistent hashing moves {m['modulo_add'] / m['consistent_add']:.0f}x fewer keys\n")

    print("== Load balance vs virtual nodes ==")
    print("  vnodes  ring_points  max/mean  min/mean  cv%")
    for r in report["balance"]:
        print(
            f"  {r['vnodes']:>6}  {r['ring_points']:>11}  {r['max_over_mean']:>8.3f}  "
            f"{r['min_over_mean']:>8.3f}  {r['cv_pct']:>5.2f}"
        )
    t = report["throughput"]
    print(f"\n== Throughput ==\n  {t['lookups_per_sec'] / 1e6:.2f}M lookups/sec ({t['lookups']} probes)\n")


def check(report: dict) -> None:
    """Assert the README's claims. CI fails if any drifts."""
    m = report["movement"]
    assert m["consistent_add"] < 0.15, f"add moved too many keys: {m['consistent_add']:.3f}"
    assert m["consistent_remove"] < 0.15, f"remove moved too many keys: {m['consistent_remove']:.3f}"
    assert m["modulo_add"] > 0.80, f"modulo baseline too low: {m['modulo_add']:.3f}"
    assert m["modulo_add"] / m["consistent_add"] > 5, "consistent hashing should move >5x fewer keys"

    best = report["balance"][-1]
    worst = report["balance"][0]
    assert best["max_over_mean"] < 1.30, f"500 vnodes still imbalanced: {best['max_over_mean']:.3f}"
    assert best["max_over_mean"] < worst["max_over_mean"], "more vnodes must not worsen balance"
    assert report["throughput"]["lookups_per_sec"] > 50_000, "throughput implausibly low"
    print("check: all headline claims hold")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="regenerate and assert the README claims")
    args = parser.parse_args(argv)
    report = run()
    print_tables(report)
    if args.check:
        check(report)
    print(f"wrote {RESULTS / 'bench.json'}, movement.png, balance.png")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

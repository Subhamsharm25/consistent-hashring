# consistent-hashring

A small, dependency-free **consistent-hashing ring** in Python, with virtual
nodes, weighted members, replica lookup, and a reproducible study of the two
things that actually matter in production: **how few keys move when the cluster
changes**, and **how evenly load is spread**.

Standard library only for the ring itself (BLAKE2b from `hashlib`); `matplotlib`
and `hypothesis` are dev-only.

## The problem, and who has it

Anything that spreads keys across a set of servers has to answer "which server
owns this key?" — a distributed cache (which Redis/memcached node?), a sharded
database or object store (which shard?), a stateful service (which replica owns
this session?), a load balancer with sticky sessions.

The obvious answer, `hash(key) % N`, is a trap. The moment `N` changes — a node
is added, or one dies — **almost every key changes owner**. For a cache that is
a cold-start miss storm that can take the backing store down; for a shard map it
means moving nearly all of your data. Measured here on 10 nodes and 100k keys:

| Strategy | Keys that move when one node is added |
|---|---|
| `hash(key) % N` (baseline) | **90.86%** |
| Consistent hashing (this repo) | **8.75%** — close to the ideal `1/(N+1) = 9.09%` |

That is a **10× reduction** in churn, and consistent hashing only ever moves
keys *onto* the new node — every other key stays exactly where it was (an
invariant enforced by the property tests). Removing a node is symmetric: only
that node's keys get reassigned, about `1/N` of the total (measured 10.02%).

![Key movement: consistent hashing vs modulo](results/movement.png)

## How it works

Both servers and keys are hashed onto a fixed 64-bit ring. A key is owned by the
first server position found walking clockwise from the key. Because the ring
positions don't depend on `N`, adding or removing one server only disturbs the
arc next to it.

Each server is placed at many **virtual nodes** (default 150 × weight) so a
handful of servers still cover the circle evenly; weight multiplies a server's
share of the ring.

```mermaid
flowchart LR
    subgraph Ring["64-bit hash ring (clockwise)"]
      direction LR
      A["vnode A·3"] --> K(("key k")) --> B["vnode B·7"] --> C["vnode C·1"] --> A
    end
    K -.->|"owner = first vnode clockwise"| B
    style K fill:#e9c46a,stroke:#264653
    style B fill:#2a9d8f,color:#fff
```

`get(key)` is an `O(log V)` binary search over the sorted ring positions
(`V` = total virtual nodes). Build / add / remove is `O(V log V)`.

```python
from hashring import HashRing

ring = HashRing(["cache-a", "cache-b", "cache-c"], vnodes=150)
ring.get("user:42")                 # -> "cache-b"
ring.get_replicas("user:42", n=2)   # -> ["cache-b", "cache-c"]  (primary + backup)

ring.add("cache-d", weight=2)       # weighted: ~2x the share of a weight-1 node
ring.remove("cache-a")              # only cache-a's keys are reassigned
```

## Load balance vs virtual nodes

More virtual nodes flatten the distribution, at a small memory cost (one 64-bit
int + one reference per virtual node). Measured on 10 nodes / 100k keys:

| vnodes / node | ring points | max load / mean | min load / mean | coeff. of variation |
|---:|---:|---:|---:|---:|
| 1 | 10 | 2.090 | 0.217 | 51.6% |
| 20 | 200 | 1.236 | 0.717 | 18.2% |
| 100 | 1000 | 1.144 | 0.872 | 8.1% |
| 200 | 2000 | 1.100 | 0.944 | 4.1% |
| 500 | 5000 | 1.089 | 0.955 | 3.7% |

![Load balance vs virtual nodes](results/balance.png)

The default of 150 sits in the knee of that curve: good balance (CV ≈ 6%)
without a large ring. Lookup throughput on this machine is ≈ 0.29M `get()`/sec
(pure-Python, single thread).

## Pipeline

One script, `ci.py`, is the single source of truth. GitHub Actions and the
`Jenkinsfile` only call its stages, so CI and your laptop run identical steps.

| Stage | Command | What it checks |
|---|---|---|
| lint | `python ci.py lint` | `ruff` lint + format check |
| unit | `python ci.py unit` | unit + property/fuzz tests (Hypothesis), coverage ≥ 95% (currently 100%) |
| bench | `python ci.py bench` | regenerates `results/` and **asserts every claim in this README** (`bench.py --check`) |
| all | `python ci.py all` | the above, in order |

Because `bench` re-derives the movement and balance numbers and fails if they
drift from the committed thresholds, no table above can quietly go stale.

## Quick start

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"   # Linux/macOS: .venv/bin/python
python ci.py all                                   # lint + tests + benchmark study
python bench.py                                     # regenerate results/ and the plots
```

## Tests

- **Unit** (`tests/test_ring.py`): API behaviour, the add-only-moves-to-newcomer
  and remove-only-touches-victim guarantees, weighted distribution, replicas,
  and a direct consistent-vs-modulo movement comparison.
- **Property / fuzz** (`tests/test_properties.py`, Hypothesis): for *arbitrary*
  node sets and keys — every key maps to a live node, lookups are deterministic
  and insertion-order independent, adding a node only moves keys onto it,
  removing a node leaves other nodes' keys untouched, and add-then-remove
  restores the exact mapping.

## Scope and honest limits

- **In-memory and single-process.** This is the ownership-mapping building
  block, not a distributed system. There is no network, no membership/gossip, no
  failure detection, no data movement — just "who owns this key". Wire it into
  your own membership source.
- **Benchmarks are single-machine, single-thread** (Windows laptop, Python
  3.12). Absolute throughput will differ on your hardware; the *movement* and
  *balance* ratios are properties of the algorithm and are stable across runs
  (the study uses fixed key sets and standard-library hashing).
- **BLAKE2b, not a cryptographic commitment.** The hash is for distribution, not
  security; it is not resistant to an adversary deliberately crafting keys to
  overload one node.
- **Rebuild, not incremental.** `add`/`remove` re-sort the ring (`O(V log V)`).
  Fine for clusters that change occasionally; a treap/skip-list ring would be
  better for very frequent membership churn.

## Research directions / open questions

- **Bounded-load consistent hashing** (Mirrorball / Google 2017): cap any node
  at `(1+ε)·mean` and overflow to the next node — trade a little movement for a
  hard balance guarantee. How does measured movement grow with ε here?
- **Rendezvous (HRW) hashing** as an alternative with no ring and `O(N)` lookup
  but excellent balance — at what cluster size does the ring's `O(log V)` win?
- **Jump consistent hash** (Lamping & Veach): `O(1)` memory, but nodes must be
  numbered `0..N-1` and only the highest can leave. Quantify that trade-off.
- **Weight churn:** when a node's weight changes, how much movement is incurred
  vs. the ideal, and can partial-rebuild beat full re-sort?

## License

MIT — see [LICENSE](LICENSE). Author: Subham Sharma.

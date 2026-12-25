"""Local quantitative experiments for AI database selection.

Boundaries (read before citing):
- Vector part is numpy simulation: exact scan vs a hand-written IVF
  (k-means lists + probe subset). It measures algorithm scaling, NOT
  pgvector/Qdrant/Milvus product performance (no network, no WAL,
  no concurrency, BLAS-accelerated matmul).
- Graph part compares SQLite recursive CTE vs in-memory adjacency BFS
  on the same synthetic graph. It is NOT a Neo4j benchmark; it shows
  where relational traversal cost comes from.
- SQLite part is a real local SQLite benchmark (WAL mode).
All data synthetic, seed fixed.
"""
import json
import sqlite3
import time
from collections import defaultdict, deque

import numpy as np

rng = np.random.default_rng(42)


def bench(fn, repeats=20):
    fn()  # warmup
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return {"p50_ms": round(ts[len(ts) // 2], 3), "p95_ms": round(ts[int(len(ts) * 0.95) - 1], 3)}


# ---------- 1. Vector scale: exact scan vs IVF ----------
def kmeans(x, k, iters=12):
    cent = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        assign = np.argmax(x @ cent.T, axis=1)
        for j in range(k):
            if np.any(assign == j):
                c = x[assign == j].mean(axis=0)
                cent[j] = c / np.linalg.norm(c)
    return cent, np.argmax(x @ cent.T, axis=1)


def vector_experiment():
    dim = 384
    rows = []
    for n in [1_000, 10_000, 50_000, 100_000, 200_000]:
        # clustered data (like real embeddings), 64 clusters
        centers = rng.normal(size=(64, dim)).astype(np.float32)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        x = centers[rng.integers(0, 64, n)] + 0.12 * rng.normal(size=(n, dim)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        queries = centers[rng.integers(0, 64, 50)] + 0.12 * rng.normal(size=(50, dim)).astype(np.float32)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)

        def exact(q):
            return np.argpartition(-(x @ q), 10)[:10]
        exact_sets = [set(exact(q).tolist()) for q in queries]
        t_exact = bench(lambda: [exact(q) for q in queries[:10]], repeats=10)
        per_q_exact = round(t_exact["p50_ms"] / 10, 3)

        nlist = max(16, int(np.sqrt(n)))
        cent, assign = kmeans(x, nlist)
        lists = [np.where(assign == j)[0] for j in range(nlist)]
        ivf = {}
        for nprobe in [1, 4, 16]:
            def ivf_search(q, nprobe=nprobe):
                probe = np.argpartition(-(cent @ q), nprobe)[:nprobe]
                cand = np.concatenate([lists[j] for j in probe])
                return cand[np.argpartition(-(x[cand] @ q), 10)[:10]]
            rec = np.mean([len(set(ivf_search(q).tolist()) & s) / 10
                           for q, s in zip(queries, exact_sets)])
            t = bench(lambda: [ivf_search(q) for q in queries[:10]], repeats=10)
            ivf[f"nprobe{nprobe}"] = {"recall@10": round(float(rec), 3),
                                      "per_query_ms": round(t["p50_ms"] / 10, 3)}
        rows.append({"n": n, "dim": dim, "raw_mb": round(n * dim * 4 / 1e6, 1),
                     "exact_per_query_ms": per_q_exact, "nlist": nlist, "ivf": ivf})
        print(rows[-1])
    return rows


# ---------- 2. Filtered vector search starvation ----------
def filter_experiment():
    n, dim = 50_000, 384
    x = rng.normal(size=(n, dim)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    tenant = rng.integers(0, 100, n)  # query tenant = 1% of data
    rows = []
    for selectivity in [0.5, 0.1, 0.01, 0.001]:
        keep = rng.random(n) < selectivity
        got, scanned = [], []
        for _ in range(50):
            q = rng.normal(size=dim).astype(np.float32); q /= np.linalg.norm(q)
            order = np.argsort(-(x @ q))
            # post-filter: take top-40 candidates, then filter (ef_search=40 style)
            got.append(int(keep[order[:40]].sum()))
            # iterative scan: keep scanning until 10 pass
            pos = np.where(keep[order])[0]
            scanned.append(int(pos[9]) + 1 if len(pos) >= 10 else n)
        rows.append({"selectivity": selectivity,
                     "postfilter_top40_avg_kept": round(float(np.mean(got)), 2),
                     "iterative_scan_avg_candidates_to_get_10": round(float(np.mean(scanned)), 1)})
        print(rows[-1])
    return rows


# ---------- 3. SQLite: relational + recursive traversal vs adjacency ----------
def sqlite_experiment():
    n_nodes, n_edges = 20_000, 100_000
    edges = set()
    while len(edges) < n_edges:
        a, b = rng.integers(0, n_nodes, 2)
        if a != b:
            edges.add((int(a), int(b)))
    edges = list(edges)
    con = sqlite3.connect(":memory:")
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE nodes(id INTEGER PRIMARY KEY, grp INTEGER, val REAL)")
    con.execute("CREATE TABLE edges(src INTEGER, dst INTEGER)")
    t0 = time.perf_counter()
    con.executemany("INSERT INTO nodes VALUES (?,?,?)",
                    [(i, i % 50, float(i)) for i in range(n_nodes)])
    con.executemany("INSERT INTO edges VALUES (?,?)", edges)
    con.commit()
    insert_s = time.perf_counter() - t0
    con.execute("CREATE INDEX idx_edges_src ON edges(src)")
    con.execute("CREATE INDEX idx_nodes_grp ON nodes(grp)")
    con.commit()

    join_sql = """SELECT n.grp, COUNT(*), AVG(m.val) FROM edges e
                  JOIN nodes n ON n.id=e.src JOIN nodes m ON m.id=e.dst
                  WHERE n.grp=? GROUP BY n.grp"""
    t_join = bench(lambda: con.execute(join_sql, (7,)).fetchall())

    starts = [int(s) for s in rng.integers(0, n_nodes, 30)]
    def cte(start, depth):
        sql = """WITH RECURSIVE reach(id, d) AS (
                   SELECT ?, 0 UNION
                   SELECT e.dst, r.d+1 FROM edges e JOIN reach r ON e.src=r.id WHERE r.d<?)
                 SELECT COUNT(DISTINCT id) FROM reach"""
        return con.execute(sql, (start, depth)).fetchone()[0]
    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
    def bfs(start, depth):
        seen, dq = {start}, deque([(start, 0)])
        while dq:
            u, d = dq.popleft()
            if d == depth:
                continue
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); dq.append((v, d + 1))
        return len(seen)
    trav = {}
    for depth in [1, 2, 3, 4]:
        counts = [bfs(s, depth) for s in starts]
        t_cte = bench(lambda: [cte(s, depth) for s in starts], repeats=5)
        t_bfs = bench(lambda: [bfs(s, depth) for s in starts], repeats=5)
        trav[f"depth{depth}"] = {
            "avg_reached": round(float(np.mean(counts)), 1),
            "sqlite_cte_per_query_ms": round(t_cte["p50_ms"] / len(starts), 3),
            "adjacency_bfs_per_query_ms": round(t_bfs["p50_ms"] / len(starts), 3)}
        print(depth, trav[f"depth{depth}"])
    return {"nodes": n_nodes, "edges": n_edges, "insert_120k_rows_s": round(insert_s, 3),
            "join_aggregate": t_join, "traversal": trav}


# ---------- 4. Storage arithmetic ----------
def storage_table():
    rows = []
    for n in [10_000, 100_000, 1_000_000, 10_000_000]:
        for dim in [384, 768, 1536]:
            rows.append({"vectors": n, "dim": dim,
                         "float32_gb": round(n * dim * 4 / 1e9, 3),
                         "float16_gb": round(n * dim * 2 / 1e9, 3),
                         "int8_gb": round(n * dim / 1e9, 3)})
    return rows


if __name__ == "__main__":
    results = {"vector_scale": vector_experiment(),
               "filtered_search": filter_experiment(),
               "sqlite": sqlite_experiment(),
               "storage": storage_table()}
    json.dump(results, open("results.json", "w"), ensure_ascii=False, indent=2)
    print("written results.json")

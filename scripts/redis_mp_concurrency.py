import os
import time
import random
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import redis
import numpy as np
import pandas as pd

os.makedirs("results/raw", exist_ok=True)


def _thread_worker(port, wid, ops_per_user, init_items):
    r = redis.Redis(host="127.0.0.1", port=port, db=0, decode_responses=True)
    rng = random.Random(3000 + wid)
    lats = []
    for step in range(ops_per_user):
        is_write = (step % 5 == 0)  # 80% Read / 20% Write
        t0 = time.perf_counter()
        if is_write:
            uid = f"USR-MP-{wid}-{step}"
            r.hset(uid, mapping={"user_id": uid, "prodi": "Sistem Informasi", "skor": str(rng.randint(60, 100))})
        else:
            uid = f"USR-{rng.randint(0, init_items - 1):06d}"
            _ = r.hgetall(uid)
        lats.append(time.perf_counter() - t0)
    r.close()
    return lats


def _process_chunk(args):
    port, worker_ids, ops_per_user, init_items = args
    all_lats = []
    with ThreadPoolExecutor(max_workers=len(worker_ids)) as ex:
        futs = [ex.submit(_thread_worker, port, w, ops_per_user, init_items) for w in worker_ids]
        for f in as_completed(futs):
            all_lats.extend(f.result())
    return all_lats


def main():
    r = redis.Redis(host="127.0.0.1", port=6379, db=0, decode_responses=True)
    assert r.ping(), "Pastikan kontainer bench_redis aktif (docker compose up -d)."

    init_items = 500
    ops_per_user = 40
    pipe = r.pipeline(transaction=False)
    for i in range(init_items):
        uid = f"USR-{i:06d}"
        pipe.hset(uid, mapping={"user_id": uid, "prodi": "Sistem Informasi", "skor": str(i % 100)})
    pipe.execute()

    rows = []
    for users in [10, 25, 50]:
        n_procs = min(10, users)
        chunks = [[] for _ in range(n_procs)]
        for w in range(users):
            chunks[w % n_procs].append(w)
        tasks = [(6379, ch, ops_per_user, init_items) for ch in chunks if ch]

        all_lats = []
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=len(tasks)) as pex:
            for res in pex.map(_process_chunk, tasks):
                all_lats.extend(res)
        wall = time.perf_counter() - t0

        ms = np.array(all_lats) * 1000.0
        mean_ms = float(np.mean(ms))
        total_ops = len(all_lats)
        rows.append({
            "Mode": f"Multiprocessing ({len(tasks)} procs)",
            "Concurrent_Workers": users,
            "Total_Ops": total_ops,
            "Mean_Latency_ms": round(mean_ms, 4),
            "P95_ms": round(float(np.percentile(ms, 95)), 4),
            "P99_ms": round(float(np.percentile(ms, 99)), 4),
            "Aggregate_Throughput_ops": round(total_ops / wall, 2),
            "Littles_Law_Expected_ops": round(users / (mean_ms / 1000.0), 2),
        })

    df = pd.DataFrame(rows)
    df.to_csv("results/raw/hasil_kontrol_redis_mp_concurrency.csv", index=False)
    print("\n--- HASIL KONKURENSI REDIS MULTIPROCESSING (BEBAS GIL) ---")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

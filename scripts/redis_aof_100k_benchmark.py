import os
import json
import time
import random
import subprocess
import redis
import numpy as np
import pandas as pd

N_RECORDS = 100_000
N_READ_SAMPLES = 2_000
N_QUERY_SAMPLES = 100
N_UPDATE_SAMPLES = 1_000
NUM_RUNS = 3

os.makedirs("results/raw", exist_ok=True)


def run_cmd(cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True).strip()
    except Exception:
        return ""


def generate_ai_dataset(n=N_RECORDS):
    rng = random.Random(2026)
    domains = ["akademik", "kemahasiswaan", "kurikulum", "keuangan", "infrastruktur"]
    sources = [
        "pedoman_akademik_itdel.pdf",
        "panduan_tugas_akhir.pdf",
        "peraturan_asrama.pdf",
        "katalog_mata_kuliah.pdf",
        "sop_layanan_ti.pdf",
    ]
    emb_pool = [
        json.dumps([round(rng.uniform(-1.0, 1.0), 4) for _ in range(16)])
        for _ in range(50)
    ]
    return [
        {
            "doc_id": f"CHUNK-{i:06d}",
            "domain": domains[i % 5],
            "source_doc": sources[i % 5],
            "token_count": rng.randint(128, 512),
            "relevance_score": rng.randint(50, 99),
            "text_chunk": (
                f"Potongan dokumen pengetahuan {domains[i % 5]} indeks ke-{i} "
                f"dari sumber {sources[i % 5]} untuk konteks retrieval sistem RAG."
            ),
            "embedding": emb_pool[i % 50],
        }
        for i in range(n)
    ]


def calc_stats(latencies_sec):
    ms = np.array(latencies_sec) * 1000.0
    return {
        "Mean_ms": round(float(np.mean(ms)), 4),
        "P95_ms": round(float(np.percentile(ms, 95)), 4),
        "P99_ms": round(float(np.percentile(ms, 99)), 4),
        "Throughput_ops": round(len(latencies_sec) / sum(latencies_sec), 2),
        "Total_Sec": round(sum(latencies_sec), 4),
    }


def main():
    print("Menyalakan kontainer sementara bench_redis_aof (appendfsync=everysec)...")
    subprocess.run(["docker", "rm", "-f", "bench_redis_aof"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.check_call(
        [
            "docker", "run", "-d", "--name", "bench_redis_aof", "-p", "6380:6379",
            "redis:7-alpine", "redis-server", "--appendonly", "yes", "--appendfsync", "everysec",
        ],
        stdout=subprocess.DEVNULL,
    )

    dataset = generate_ai_dataset(N_RECORDS)
    all_runs = []

    try:
        r_aof = redis.Redis(host="127.0.0.1", port=6380, db=0, decode_responses=True)
        for _ in range(30):
            try:
                if r_aof.ping():
                    break
            except Exception:
                time.sleep(0.5)

        for run_idx in range(1, NUM_RUNS + 1):
            print(f"\n=== Redis AOF (everysec) — Pengulangan {run_idx}/{NUM_RUNS} ===")
            r_aof.flushall()
            time.sleep(1.2)
            ram_before = r_aof.info("memory")["used_memory"]

            t0 = time.perf_counter()
            for start in range(0, N_RECORDS, 2000):
                pipe = r_aof.pipeline(transaction=False)
                for row in dataset[start:start + 2000]:
                    key = f"rag:{row['doc_id']}"
                    pipe.hset(
                        key,
                        mapping={
                            "doc_id": row["doc_id"],
                            "domain": row["domain"],
                            "source_doc": row["source_doc"],
                            "token_count": str(row["token_count"]),
                            "relevance_score": str(row["relevance_score"]),
                            "text_chunk": row["text_chunk"],
                            "embedding": row["embedding"],
                        },
                    )
                    pipe.zadd(f"idx:domain:{row['domain']}", {key: row["relevance_score"]})
                pipe.execute()
            bulk_sec = time.perf_counter() - t0
            time.sleep(1.2)

            mem = r_aof.info("memory")
            used_mb = round(max(mem["used_memory"] - ram_before, 0) / (1024 * 1024), 2)
            rss_mb = round(mem["used_memory_rss"] / (1024 * 1024), 2)
            aof_raw = run_cmd(
                ["docker", "exec", "bench_redis_aof", "sh", "-c", "stat -c%s /data/appendonlydir/* 2>/dev/null || echo 0"]
            )
            aof_mb = round(sum(int(x) for x in aof_raw.split() if x.isdigit()) / (1024 * 1024), 2)

            rng = random.Random(500 + run_idx)
            read_ids = [f"CHUNK-{rng.randint(0, N_RECORDS - 1):06d}" for _ in range(N_READ_SAMPLES)]
            upd_ids = [f"CHUNK-{rng.randint(0, N_RECORDS - 1):06d}" for _ in range(N_UPDATE_SAMPLES)]

            lat_r = []
            for cid in read_ids:
                t0 = time.perf_counter()
                _ = r_aof.hgetall(f"rag:{cid}")
                lat_r.append(time.perf_counter() - t0)

            lat_q = []
            for _ in range(N_QUERY_SAMPLES):
                t0 = time.perf_counter()
                keys = r_aof.zrangebyscore("idx:domain:akademik", 90, "+inf")
                pipe = r_aof.pipeline(transaction=False)
                for k in keys:
                    pipe.hget(k, "token_count")
                toks = [int(t) for t in pipe.execute() if t is not None]
                _ = sum(toks) / len(toks) if toks else 0
                lat_q.append(time.perf_counter() - t0)

            lat_u = []
            for cid in upd_ids:
                t0 = time.perf_counter()
                pipe = r_aof.pipeline(transaction=False)
                pipe.hset(f"rag:{cid}", "relevance_score", "98")
                pipe.zadd("idx:domain:akademik", {f"rag:{cid}": 98}, xx=True)
                pipe.execute()
                lat_u.append(time.perf_counter() - t0)

            all_runs.append({
                "Run": run_idx, "Operasi": "Bulk Load (100K)",
                "Mean_ms": round((bulk_sec * 1000) / N_RECORDS, 4),
                "P95_ms": np.nan, "P99_ms": np.nan,
                "Throughput_ops": round(N_RECORDS / bulk_sec, 2),
                "Total_Sec": round(bulk_sec, 4),
                "Used_RAM_MB": used_mb, "RSS_MB": rss_mb, "AOF_Disk_MB": aof_mb,
            })
            for op_name, arr in [
                ("Read by Key (2K)", lat_r),
                ("Query Filter & Agg (100)", lat_q),
                ("Update (1K)", lat_u),
            ]:
                all_runs.append({
                    "Run": run_idx, "Operasi": op_name, **calc_stats(arr),
                    "Used_RAM_MB": used_mb, "RSS_MB": rss_mb, "AOF_Disk_MB": aof_mb,
                })
            print(f"  Selesai -> Bulk: {bulk_sec:.2f} dtk | Used RAM: {used_mb} MB | RSS: {rss_mb} MB | AOF Disk: {aof_mb} MB")
    finally:
        subprocess.run(["docker", "rm", "-f", "bench_redis_aof"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    df_raw = pd.DataFrame(all_runs)
    df_raw.to_csv("results/raw/hasil_kontrol_redis_aof_100k_per_run.csv", index=False)

    summary = []
    for op, g in df_raw.groupby("Operasi", sort=False):
        summary.append({
            "Operasi": op,
            "Mean ± SD (ms)": f"{g['Mean_ms'].mean():.4f} ± {g['Mean_ms'].std(ddof=1):.4f}",
            "P95 ± SD (ms)": "-" if g["P95_ms"].isna().all() else f"{g['P95_ms'].mean():.4f} ± {g['P95_ms'].std(ddof=1):.4f}",
            "P99 ± SD (ms)": "-" if g["P99_ms"].isna().all() else f"{g['P99_ms'].mean():.4f} ± {g['P99_ms'].std(ddof=1):.4f}",
            "Throughput ± SD (ops/s)": f"{g['Throughput_ops'].mean():.2f} ± {g['Throughput_ops'].std(ddof=1):.2f}",
            "Used RAM (MB)": f"{g['Used_RAM_MB'].mean():.2f}",
            "RSS (MB)": f"{g['RSS_MB'].mean():.2f}",
            "AOF Disk (MB)": f"{g['AOF_Disk_MB'].mean():.2f}",
        })
    df_sum = pd.DataFrame(summary)
    df_sum.to_csv("results/raw/hasil_kontrol_redis_aof_100k_summary.csv", index=False)
    print("\n--- RINGKASAN REDIS 7 AOF (everysec) 100K ---")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()

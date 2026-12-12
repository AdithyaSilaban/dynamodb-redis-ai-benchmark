import os
import json
import time
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
import redis
import boto3
import numpy as np
import pandas as pd
from botocore.config import Config

N_RECORDS = 100_000
N_READ_SAMPLES = 2_000
N_QUERY_SAMPLES = 30
N_UPDATE_SAMPLES = 1_000
NUM_RUNS = 3

TABLE_NAME = "AIKnowledgeChunks100K"
GSI_NAME = "DomainRelevanceIndex"

os.makedirs("results/raw", exist_ok=True)
os.makedirs("results/charts", exist_ok=True)

r_client = redis.Redis(host="127.0.0.1", port=6379, db=0, decode_responses=True)

ddb_config = Config(
    connect_timeout=5,
    read_timeout=30,
    max_pool_connections=32,
    retries={"max_attempts": 10, "mode": "standard"}
)
ddb_client = boto3.client(
    "dynamodb",
    endpoint_url="http://127.0.0.1:8000",
    region_name="ap-southeast-1",
    aws_access_key_id="dummy",
    aws_secret_access_key="dummy",
    config=ddb_config
)

def wait_services():
    assert r_client.ping(), "Redis container belum aktif! Jalankan: docker compose up -d"
    for _ in range(30):
        try:
            ddb_client.list_tables()
            return
        except Exception:
            time.sleep(1)
    raise RuntimeError("DynamoDB Local belum merespons di port 8000.")

def get_ddb_disk_mb():
    try:
        out = subprocess.check_output(
            ["docker", "exec", "bench_dynamodb", "stat", "-c%s", "/home/dynamodblocal/data/shared-local-instance.db"],
            stderr=subprocess.DEVNULL
        )
        return round(int(out.decode().strip()) / (1024 * 1024), 2)
    except Exception:
        return 0.0

def generate_ai_dataset(n):
    print(f"Membangkitkan {n:,} record dataset sintetis AI (RAG chunks + embeddings)...")
    rng = random.Random(2026)
    domains = ["akademik", "kemahasiswaan", "kurikulum", "keuangan", "infrastruktur"]
    sources = [
        "pedoman_akademik_itdel.pdf",
        "panduan_tugas_akhir.pdf",
        "peraturan_asrama.pdf",
        "katalog_mata_kuliah.pdf",
        "sop_layanan_ti.pdf"
    ]
    embedding_pool = [
        json.dumps([round(rng.uniform(-1.0, 1.0), 4) for _ in range(16)])
        for _ in range(50)
    ]

    dataset = []
    for i in range(n):
        dom = domains[i % len(domains)]
        src = sources[i % len(sources)]
        tok = rng.randint(128, 512)
        score = rng.randint(50, 99)
        dataset.append({
            "doc_id": f"CHUNK-{i:06d}",
            "domain": dom,
            "source_doc": src,
            "token_count": tok,
            "relevance_score": score,
            "text_chunk": f"Potongan dokumen pengetahuan {dom} indeks ke-{i} dari sumber {src} untuk konteks retrieval sistem RAG.",
            "embedding": embedding_pool[i % 50]
        })
    return dataset

def recreate_ddb_table():
    existing = ddb_client.list_tables().get("TableNames", [])
    if TABLE_NAME in existing:
        ddb_client.delete_table(TableName=TABLE_NAME)
        ddb_client.get_waiter("table_not_exists").wait(TableName=TABLE_NAME)

    ddb_client.create_table(
        TableName=TABLE_NAME,
        KeySchema=[{"AttributeName": "doc_id", "KeyType": "HASH"}],
        AttributeDefinitions=[
            {"AttributeName": "doc_id", "AttributeType": "S"},
            {"AttributeName": "domain", "AttributeType": "S"},
            {"AttributeName": "relevance_score", "AttributeType": "N"}
        ],
        GlobalSecondaryIndexes=[
            {
                "IndexName": GSI_NAME,
                "KeySchema": [
                    {"AttributeName": "domain", "KeyType": "HASH"},
                    {"AttributeName": "relevance_score", "KeyType": "RANGE"}
                ],
                "Projection": {"ProjectionType": "ALL"},
                "ProvisionedThroughput": {"ReadCapacityUnits": 5000, "WriteCapacityUnits": 5000}
            }
        ],
        ProvisionedThroughput={"ReadCapacityUnits": 5000, "WriteCapacityUnits": 5000}
    )
    ddb_client.get_waiter("table_exists").wait(TableName=TABLE_NAME)

def bulk_load_redis(dataset):
    r_client.flushall()
    ram_before = r_client.info("memory")["used_memory"]
    t0 = time.perf_counter()

    batch_size = 2000
    for start in range(0, len(dataset), batch_size):
        pipe = r_client.pipeline(transaction=False)
        for row in dataset[start:start + batch_size]:
            key = f"rag:{row['doc_id']}"
            pipe.hset(key, mapping={
                "doc_id": row["doc_id"],
                "domain": row["domain"],
                "source_doc": row["source_doc"],
                "token_count": str(row["token_count"]),
                "relevance_score": str(row["relevance_score"]),
                "text_chunk": row["text_chunk"],
                "embedding": row["embedding"]
            })
            pipe.zadd(f"idx:domain:{row['domain']}", {key: row["relevance_score"]})
        pipe.execute()

    elapsed = time.perf_counter() - t0
    ram_after = r_client.info("memory")["used_memory"]
    ram_used_mb = round(max(ram_after - ram_before, 0) / (1024 * 1024), 2)
    return elapsed, round(len(dataset) / elapsed, 2), ram_used_mb

def _ddb_write_batch(batch_requests):
    unprocessed = {TABLE_NAME: batch_requests}
    while unprocessed:
        resp = ddb_client.batch_write_item(RequestItems=unprocessed)
        unprocessed = resp.get("UnprocessedItems", {})

def bulk_load_dynamodb(dataset):
    recreate_ddb_table()
    batches = []
    for start in range(0, len(dataset), 25):
        req_list = []
        for row in dataset[start:start + 25]:
            req_list.append({
                "PutRequest": {
                    "Item": {
                        "doc_id": {"S": row["doc_id"]},
                        "domain": {"S": row["domain"]},
                        "source_doc": {"S": row["source_doc"]},
                        "token_count": {"N": str(row["token_count"])},
                        "relevance_score": {"N": str(row["relevance_score"])},
                        "text_chunk": {"S": row["text_chunk"]},
                        "embedding": {"S": row["embedding"]}
                    }
                }
            })
        batches.append(req_list)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=10) as executor:
        list(executor.map(_ddb_write_batch, batches))
    elapsed = time.perf_counter() - t0
    disk_mb = get_ddb_disk_mb()
    return elapsed, round(len(dataset) / elapsed, 2), disk_mb

def calc_op_stats(latencies_sec):
    ms = np.array(latencies_sec) * 1000.0
    total_time = np.sum(latencies_sec)
    return {
        "Mean_ms": round(float(np.mean(ms)), 4),
        "P95_ms": round(float(np.percentile(ms, 95)), 4),
        "P99_ms": round(float(np.percentile(ms, 99)), 4),
        "Throughput_ops": round(len(latencies_sec) / total_time, 2)
    }

def run_single_iteration(run_idx, dataset):
    print(f"\n==================== PENGULANGAN KE-{run_idx} / {NUM_RUNS} ====================")
    rng = random.Random(500 + run_idx)
    read_ids = [f"CHUNK-{rng.randint(0, N_RECORDS - 1):06d}" for _ in range(N_READ_SAMPLES)]
    update_ids = [f"CHUNK-{rng.randint(0, N_RECORDS - 1):06d}" for _ in range(N_UPDATE_SAMPLES)]
    records = []

    print(f"  [1/4] Bulk Load 100.000 record ke Redis...")
    r_bulk_sec, r_bulk_tp, r_ram_mb = bulk_load_redis(dataset)
    print(f"        -> Selesai dalam {r_bulk_sec:.2f} dtk ({r_bulk_tp:,.2f} rec/s, RAM: {r_ram_mb} MB)")

    print(f"  [1/4] Bulk Load 100.000 record ke DynamoDB Local (BatchWriteItem)...")
    d_bulk_sec, d_bulk_tp, d_disk_mb = bulk_load_dynamodb(dataset)
    print(f"        -> Selesai dalam {d_bulk_sec:.2f} dtk ({d_bulk_tp:,.2f} rec/s, Disk: {d_disk_mb} MB)")

    records.append({
        "Run": run_idx, "Database": "Redis", "Operasi": "Bulk Load (100K)",
        "Total_Sec": round(r_bulk_sec, 4), "Mean_ms": round((r_bulk_sec * 1000) / N_RECORDS, 4),
        "P95_ms": np.nan, "P99_ms": np.nan, "Throughput_ops": r_bulk_tp,
        "Storage_MB": r_ram_mb
    })
    records.append({
        "Run": run_idx, "Database": "DynamoDB Local", "Operasi": "Bulk Load (100K)",
        "Total_Sec": round(d_bulk_sec, 4), "Mean_ms": round((d_bulk_sec * 1000) / N_RECORDS, 4),
        "P95_ms": np.nan, "P99_ms": np.nan, "Throughput_ops": d_bulk_tp,
        "Storage_MB": d_disk_mb
    })

    print(f"  [2/4] Read by Key ({N_READ_SAMPLES:,} sampel acak)...")
    lat_r = []
    for cid in read_ids:
        t0 = time.perf_counter()
        _ = r_client.hgetall(f"rag:{cid}")
        lat_r.append(time.perf_counter() - t0)
    records.append({"Run": run_idx, "Database": "Redis", "Operasi": "Read by Key", "Total_Sec": round(sum(lat_r), 4), **calc_op_stats(lat_r), "Storage_MB": r_ram_mb})

    lat_d = []
    for cid in read_ids:
        t0 = time.perf_counter()
        _ = ddb_client.get_item(TableName=TABLE_NAME, Key={"doc_id": {"S": cid}})
        lat_d.append(time.perf_counter() - t0)
    records.append({"Run": run_idx, "Database": "DynamoDB Local", "Operasi": "Read by Key", "Total_Sec": round(sum(lat_d), 4), **calc_op_stats(lat_d), "Storage_MB": d_disk_mb})

    print(f"  [3/4] Query Filter & Agregasi ({N_QUERY_SAMPLES} kueri)...")
    lat_qr = []
    for _ in range(N_QUERY_SAMPLES):
        t0 = time.perf_counter()
        keys = r_client.zrangebyscore("idx:domain:akademik", 90, "+inf")
        pipe = r_client.pipeline(transaction=False)
        for k in keys:
            pipe.hget(k, "token_count")
        tokens = [int(t) for t in pipe.execute() if t is not None]
        _avg_tok = sum(tokens) / len(tokens) if tokens else 0
        lat_qr.append(time.perf_counter() - t0)
    records.append({"Run": run_idx, "Database": "Redis", "Operasi": "Query Filter & Agg", "Total_Sec": round(sum(lat_qr), 4), **calc_op_stats(lat_qr), "Storage_MB": r_ram_mb})

    lat_qd = []
    for _ in range(N_QUERY_SAMPLES):
        t0 = time.perf_counter()
        tokens = []
        q_kwargs = {
            "TableName": TABLE_NAME,
            "IndexName": GSI_NAME,
            "KeyConditionExpression": "#dom = :d AND relevance_score >= :s",
            "ExpressionAttributeNames": {"#dom": "domain"},
            "ExpressionAttributeValues": {":d": {"S": "akademik"}, ":s": {"N": "90"}},
            "ProjectionExpression": "token_count"
        }
        while True:
            resp = ddb_client.query(**q_kwargs)
            tokens.extend(int(it["token_count"]["N"]) for it in resp.get("Items", []))
            if "LastEvaluatedKey" not in resp:
                break
            q_kwargs["ExclusiveStartKey"] = resp["LastEvaluatedKey"]
        _avg_tok = sum(tokens) / len(tokens) if tokens else 0
        lat_qd.append(time.perf_counter() - t0)
    records.append({"Run": run_idx, "Database": "DynamoDB Local", "Operasi": "Query Filter & Agg", "Total_Sec": round(sum(lat_qd), 4), **calc_op_stats(lat_qd), "Storage_MB": d_disk_mb})

    print(f"  [4/4] Update Skor Relevansi ({N_UPDATE_SAMPLES:,} item acak)...")
    lat_ur = []
    for cid in update_ids:
        t0 = time.perf_counter()
        pipe = r_client.pipeline(transaction=False)
        pipe.hset(f"rag:{cid}", "relevance_score", "98")
        pipe.zadd("idx:domain:akademik", {f"rag:{cid}": 98}, xx=True)
        pipe.execute()
        lat_ur.append(time.perf_counter() - t0)
    records.append({"Run": run_idx, "Database": "Redis", "Operasi": "Update", "Total_Sec": round(sum(lat_ur), 4), **calc_op_stats(lat_ur), "Storage_MB": r_ram_mb})

    lat_ud = []
    for cid in update_ids:
        t0 = time.perf_counter()
        ddb_client.update_item(
            TableName=TABLE_NAME,
            Key={"doc_id": {"S": cid}},
            UpdateExpression="SET relevance_score = :val",
            ExpressionAttributeValues={":val": {"N": "98"}}
        )
        lat_ud.append(time.perf_counter() - t0)
    records.append({"Run": run_idx, "Database": "DynamoDB Local", "Operasi": "Update", "Total_Sec": round(sum(lat_ud), 4), **calc_op_stats(lat_ud), "Storage_MB": d_disk_mb})

    return records

if __name__ == "__main__":
    wait_services()
    dataset = generate_ai_dataset(N_RECORDS)
    all_runs = []

    for r_idx in range(1, NUM_RUNS + 1):
        all_runs.extend(run_single_iteration(r_idx, dataset))

    df_raw = pd.DataFrame(all_runs)
    df_raw.to_csv("results/raw/benchmark_100k_per_run.csv", index=False)

    summary_rows = []
    for (db, op), grp in df_raw.groupby(["Database", "Operasi"], sort=False):
        summary_rows.append({
            "Database": db,
            "Operasi": op,
            "Mean Latency (ms)": f"{grp['Mean_ms'].mean():.4f} ± {grp['Mean_ms'].std(ddof=1):.4f}",
            "P95 (ms)": "-" if grp["P95_ms"].isna().all() else f"{grp['P95_ms'].mean():.4f} ± {grp['P95_ms'].std(ddof=1):.4f}",
            "P99 (ms)": "-" if grp["P99_ms"].isna().all() else f"{grp['P99_ms'].mean():.4f} ± {grp['P99_ms'].std(ddof=1):.4f}",
            "Throughput (ops/s)": f"{grp['Throughput_ops'].mean():.2f} ± {grp['Throughput_ops'].std(ddof=1):.2f}",
            "Total Waktu (detik)": f"{grp['Total_Sec'].mean():.2f} ± {grp['Total_Sec'].std(ddof=1):.2f}",
            "Ukuran Storage (MB)": f"{grp['Storage_MB'].mean():.2f}"
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv("results/raw/benchmark_100k_summary_mean_std.csv", index=False)

    print("\n================ RINGKASAN HASIL 100.000 RECORD (MEAN ± STD DEV, 3x RUN) ================")
    print(df_summary.to_string(index=False))

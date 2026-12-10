import time
import uuid
import redis
import boto3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from botocore.config import Config
from botocore.exceptions import ClientError

# Koneksi ke Redis Lokal (IPv4)
r_client = redis.Redis(host="127.0.0.1", port=6379, db=0, decode_responses=True)

# Koneksi ke Amazon DynamoDB Local
ddb_config = Config(
    connect_timeout=5,
    read_timeout=15,
    retries={"max_attempts": 5, "mode": "standard"}
)
ddb = boto3.resource(
    "dynamodb",
    endpoint_url="http://127.0.0.1:8000",
    region_name="ap-southeast-1",
    aws_access_key_id="dummy",
    aws_secret_access_key="dummy",
    config=ddb_config
)

TABLE_NAME = "BenchmarkBasdatlan"

def wait_for_dynamodb(max_wait=30):
    print("Menunggu server DynamoDB Local siap...")
    for _ in range(max_wait):
        try:
            ddb.meta.client.list_tables()
            print("DynamoDB Local siap!\n")
            return
        except Exception:
            time.sleep(1)
    raise RuntimeError("DynamoDB Local gagal merespons. Cek log via: docker logs bench_dynamodb")

def setup_dynamodb():
    existing = ddb.meta.client.list_tables().get("TableNames", [])
    if TABLE_NAME in existing:
        old_table = ddb.Table(TABLE_NAME)
        old_table.delete()
        old_table.wait_until_not_exists()

    table = ddb.create_table(
        TableName=TABLE_NAME,
        KeySchema=[{"AttributeName": "user_id", "KeyType": "HASH"}],
        AttributeDefinitions=[{"AttributeName": "user_id", "AttributeType": "S"}],
        ProvisionedThroughput={"ReadCapacityUnits": 1000, "WriteCapacityUnits": 1000}
    )
    table.wait_until_exists()
    return table

def generate_dataset(n):
    return [
        {
            "user_id": f"USR-{i:06d}",
            "nama": f"Mahasiswa Uji {i}",
            "prodi": "Sistem Informasi",
            "skor": str(i % 100),
            "token": str(uuid.uuid4())
        }
        for i in range(n)
    ]

def calc_metrics(latencies_sec):
    ms = np.array(latencies_sec) * 1000.0
    total_time = np.sum(latencies_sec)
    return {
        "Mean (ms)": round(float(np.mean(ms)), 4),
        "Median/P50 (ms)": round(float(np.percentile(ms, 50)), 4),
        "P95 (ms)": round(float(np.percentile(ms, 95)), 4),
        "P99 (ms)": round(float(np.percentile(ms, 99)), 4),
        "Throughput (ops/s)": round(len(latencies_sec) / total_time, 2)
    }

def run_benchmark(n_records):
    data = generate_dataset(n_records)
    results = []

    # ==================== REDIS (IN-MEMORY) ====================
    r_client.flushdb()

    lat = []
    for row in data:
        t0 = time.perf_counter()
        r_client.hset(row["user_id"], mapping=row)
        lat.append(time.perf_counter() - t0)
    results.append({"Database": "Redis", "N": n_records, "Operasi": "Write", **calc_metrics(lat)})

    lat = []
    for row in data:
        t0 = time.perf_counter()
        _ = r_client.hgetall(row["user_id"])
        lat.append(time.perf_counter() - t0)
    results.append({"Database": "Redis", "N": n_records, "Operasi": "Read", **calc_metrics(lat)})

    lat = []
    for row in data:
        t0 = time.perf_counter()
        r_client.hset(row["user_id"], "skor", "999")
        lat.append(time.perf_counter() - t0)
    results.append({"Database": "Redis", "N": n_records, "Operasi": "Update", **calc_metrics(lat)})

    lat = []
    for row in data:
        t0 = time.perf_counter()
        r_client.delete(row["user_id"])
        lat.append(time.perf_counter() - t0)
    results.append({"Database": "Redis", "N": n_records, "Operasi": "Delete", **calc_metrics(lat)})
    print(f"  [OK] Redis selesai untuk N = {n_records}")

    # ============== DYNAMODB LOCAL (DISK-BACKED) ==============
    table = setup_dynamodb()

    lat = []
    for row in data:
        t0 = time.perf_counter()
        table.put_item(Item=row)
        lat.append(time.perf_counter() - t0)
    results.append({"Database": "DynamoDB Local", "N": n_records, "Operasi": "Write", **calc_metrics(lat)})

    lat = []
    for row in data:
        t0 = time.perf_counter()
        _ = table.get_item(Key={"user_id": row["user_id"]})
        lat.append(time.perf_counter() - t0)
    results.append({"Database": "DynamoDB Local", "N": n_records, "Operasi": "Read", **calc_metrics(lat)})

    lat = []
    for row in data:
        t0 = time.perf_counter()
        table.update_item(
            Key={"user_id": row["user_id"]},
            UpdateExpression="SET skor = :val",
            ExpressionAttributeValues={":val": "999"}
        )
        lat.append(time.perf_counter() - t0)
    results.append({"Database": "DynamoDB Local", "N": n_records, "Operasi": "Update", **calc_metrics(lat)})

    lat = []
    for row in data:
        t0 = time.perf_counter()
        table.delete_item(Key={"user_id": row["user_id"]})
        lat.append(time.perf_counter() - t0)
    results.append({"Database": "DynamoDB Local", "N": n_records, "Operasi": "Delete", **calc_metrics(lat)})
    print(f"  [OK] DynamoDB Local selesai untuk N = {n_records}")

    return results

if __name__ == "__main__":
    assert r_client.ping(), "Redis lokal belum berjalan!"
    wait_for_dynamodb()
    all_results = []

    for n in [500, 1500, 3000]:
        print(f"Menjalankan simulasi lokal untuk N = {n} data...")
        all_results.extend(run_benchmark(n))

    df = pd.DataFrame(all_results)
    print("\n=== HASIL BENCHMARK LOKAL: REDIS VS DYNAMODB LOCAL ===")
    print(df.to_string(index=False))
    df.to_csv("hasil_benchmark_lokal.csv", index=False)

    df_max = df[df["N"] == df["N"].max()]

    # Grafik 1: Mean Latency
    pivot_lat = df_max.pivot(index="Operasi", columns="Database", values="Mean (ms)")
    pivot_lat.plot(kind="bar", figsize=(8, 4.5), color=["#D9534F", "#2E86AB"])
    plt.title(f"Perbandingan Mean Latency CRUD (N={df['N'].max()} Operasi)")
    plt.ylabel("Latensi Rata-rata (ms) - Lebih Rendah Lebih Baik")
    plt.xticks(rotation=0)
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("grafik_latensi_lokal.png", dpi=300)

    # Grafik 2: Throughput
    pivot_tp = df_max.pivot(index="Operasi", columns="Database", values="Throughput (ops/s)")
    pivot_tp.plot(kind="bar", figsize=(8, 4.5), color=["#D9534F", "#2E86AB"])
    plt.title(f"Perbandingan Throughput CRUD (N={df['N'].max()} Operasi)")
    plt.ylabel("Throughput (operasi/detik) - Lebih Tinggi Lebih Baik")
    plt.xticks(rotation=0)
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("grafik_throughput_lokal.png", dpi=300)

    print("\nSelesai! File hasil_benchmark_lokal.csv, grafik_latensi_lokal.png, dan grafik_throughput_lokal.png telah dibuat.")
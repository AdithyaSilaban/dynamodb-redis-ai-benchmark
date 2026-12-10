import subprocess
import time
import uuid
import redis
import boto3
import numpy as np
import pandas as pd
from botocore.config import Config

N_RECORDS = 1000
TABLE_NAME = "UjiDurabilitasDDB"

def run_cmd(cmd):
    subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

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

def calc_stats(latencies_sec):
    ms = np.array(latencies_sec) * 1000.0
    total_time = np.sum(latencies_sec)
    return {
        "Mean Write (ms)": round(float(np.mean(ms)), 4),
        "P95 Write (ms)": round(float(np.percentile(ms, 95)), 4),
        "Throughput (ops/s)": round(len(latencies_sec) / total_time, 2)
    }

def wait_redis(port, timeout=20):
    client = redis.Redis(host="127.0.0.1", port=port, db=0, decode_responses=True)
    for _ in range(timeout * 5):
        try:
            if client.ping():
                return client
        except Exception:
            time.sleep(0.2)
    raise RuntimeError(f"Redis di port {port} gagal merespons setelah restart.")

def wait_dynamodb(ddb_resource, timeout=30):
    for _ in range(timeout * 2):
        try:
            ddb_resource.meta.client.list_tables()
            return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("DynamoDB Local gagal merespons setelah restart.")

def test_redis_default(data):
    print("[1/3] Menguji Redis Mode Bawaan (In-Memory tanpa AOF)...")
    r = wait_redis(6379)
    r.flushall()

    lat = []
    for row in data:
        t0 = time.perf_counter()
        r.hset(row["user_id"], mapping=row)
        lat.append(time.perf_counter() - t0)

    # Simulasi mati listrik mendadak (SIGKILL) tanpa graceful shutdown
    run_cmd("docker kill bench_redis")
    run_cmd("docker start bench_redis")
    r_after = wait_redis(6379)
    survived = r_after.dbsize()

    return {
        "Konfigurasi Database": "Redis Default (RAM / No-AOF)",
        **calc_stats(lat),
        "Data Ditulis": len(data),
        "Data Selamat": survived,
        "Durabilitas (%)": round((survived / len(data)) * 100, 1)
    }

def test_redis_aof_always(data):
    print("[2/3] Menguji Redis Mode Ketat (AOF + appendfsync always)...")
    run_cmd("docker rm -f bench_redis_aof")
    run_cmd("docker run -d --name bench_redis_aof -p 6380:6379 redis:7-alpine redis-server --appendonly yes --appendfsync always")
    r = wait_redis(6380)

    lat = []
    for row in data:
        t0 = time.perf_counter()
        r.hset(row["user_id"], mapping=row)
        lat.append(time.perf_counter() - t0)

    # Simulasi mati listrik mendadak (SIGKILL)
    run_cmd("docker kill bench_redis_aof")
    run_cmd("docker start bench_redis_aof")
    r_after = wait_redis(6380)
    survived = r_after.dbsize()

    run_cmd("docker rm -f bench_redis_aof")
    return {
        "Konfigurasi Database": "Redis Durable (AOF fsync=always)",
        **calc_stats(lat),
        "Data Ditulis": len(data),
        "Data Selamat": survived,
        "Durabilitas (%)": round((survived / len(data)) * 100, 1)
    }

def test_dynamodb_durable(data):
    print("[3/3] Menguji Amazon DynamoDB Local (Disk-Backed + Journal)...")
    ddb = boto3.resource(
        "dynamodb",
        endpoint_url="http://127.0.0.1:8000",
        region_name="ap-southeast-1",
        aws_access_key_id="dummy",
        aws_secret_access_key="dummy",
        config=Config(connect_timeout=5, read_timeout=15, retries={"max_attempts": 5})
    )
    wait_dynamodb(ddb)

    existing = ddb.meta.client.list_tables().get("TableNames", [])
    if TABLE_NAME in existing:
        old = ddb.Table(TABLE_NAME)
        old.delete()
        old.wait_until_not_exists()

    table = ddb.create_table(
        TableName=TABLE_NAME,
        KeySchema=[{"AttributeName": "user_id", "KeyType": "HASH"}],
        AttributeDefinitions=[{"AttributeName": "user_id", "AttributeType": "S"}],
        ProvisionedThroughput={"ReadCapacityUnits": 1000, "WriteCapacityUnits": 1000}
    )
    table.wait_until_exists()

    lat = []
    for row in data:
        t0 = time.perf_counter()
        table.put_item(Item=row)
        lat.append(time.perf_counter() - t0)

    # Simulasi mati listrik mendadak (SIGKILL)
    run_cmd("docker kill bench_dynamodb")
    run_cmd("docker start bench_dynamodb")
    wait_dynamodb(ddb)

    table_after = ddb.Table(TABLE_NAME)
    survived = 0
    scan_kwargs = {"Select": "COUNT"}
    while True:
        resp = table_after.scan(**scan_kwargs)
        survived += resp.get("Count", 0)
        if "LastEvaluatedKey" not in resp:
            break
        scan_kwargs["ExclusiveStartKey"] = resp["LastEvaluatedKey"]

    return {
        "Konfigurasi Database": "Amazon DynamoDB Local (Disk)",
        **calc_stats(lat),
        "Data Ditulis": len(data),
        "Data Selamat": survived,
        "Durabilitas (%)": round((survived / len(data)) * 100, 1)
    }

if __name__ == "__main__":
    dataset = generate_dataset(N_RECORDS)
    hasil = [
        test_redis_default(dataset),
        test_redis_aof_always(dataset),
        test_dynamodb_durable(dataset)
    ]
    df = pd.DataFrame(hasil)
    print("\n=== HASIL UJI 1: DURABILITAS CRASH TEST & PENALTI PERSISTENSI ===")
    print(df.to_string(index=False))
    df.to_csv("hasil_uji_1_durabilitas.csv", index=False)
    
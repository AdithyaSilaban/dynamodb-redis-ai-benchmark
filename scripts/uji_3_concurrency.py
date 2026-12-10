import time
import uuid
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
import redis
import boto3
import numpy as np
import pandas as pd
from botocore.config import Config

CONCURRENCY_LEVELS = [10, 25, 50]
OPS_PER_USER = 20  # 80% Read (16 ops) + 20% Write (4 ops) per user
INITIAL_ITEMS = 500
TABLE_NAME = "UjiKonkurensiDDB"

redis_pool = redis.ConnectionPool(
    host="127.0.0.1", port=6379, db=0, max_connections=80, decode_responses=True
)
r_client = redis.Redis(connection_pool=redis_pool)

ddb_config = Config(
    connect_timeout=5,
    read_timeout=20,
    max_pool_connections=80,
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

def prepare_environment():
    # 1. Isi data awal di Redis
    r_client.flushdb()
    pipe = r_client.pipeline()
    for i in range(INITIAL_ITEMS):
        uid = f"USR-{i:06d}"
        pipe.hset(uid, mapping={
            "user_id": uid,
            "nama": f"Mahasiswa {i}",
            "prodi": "Sistem Informasi",
            "skor": str(i % 100)
        })
    pipe.execute()

    # 2. Buat ulang tabel & isi data awal di DynamoDB Local
    existing = ddb_client.list_tables().get("TableNames", [])
    if TABLE_NAME in existing:
        ddb_client.delete_table(TableName=TABLE_NAME)
        waiter = ddb_client.get_waiter("table_not_exists")
        waiter.wait(TableName=TABLE_NAME)

    ddb_client.create_table(
        TableName=TABLE_NAME,
        KeySchema=[{"AttributeName": "user_id", "KeyType": "HASH"}],
        AttributeDefinitions=[{"AttributeName": "user_id", "AttributeType": "S"}],
        ProvisionedThroughput={"ReadCapacityUnits": 1000, "WriteCapacityUnits": 1000}
    )
    waiter = ddb_client.get_waiter("table_exists")
    waiter.wait(TableName=TABLE_NAME)

    # Batch write 25 item per request untuk setup cepat
    for start in range(0, INITIAL_ITEMS, 25):
        batch_items = []
        for i in range(start, min(start + 25, INITIAL_ITEMS)):
            uid = f"USR-{i:06d}"
            batch_items.append({
                "PutRequest": {
                    "Item": {
                        "user_id": {"S": uid},
                        "nama": {"S": f"Mahasiswa {i}"},
                        "prodi": {"S": "Sistem Informasi"},
                        "skor": {"N": str(i % 100)}
                    }
                }
            })
        ddb_client.batch_write_item(RequestItems={TABLE_NAME: batch_items})

def redis_worker(worker_id):
    rng = random.Random(1000 + worker_id)
    latencies = []
    for step in range(OPS_PER_USER):
        is_write = (step % 5 == 0)  # 20% Write, 80% Read
        t0 = time.perf_counter()
        if is_write:
            uid = f"USR-W-{worker_id}-{step}"
            r_client.hset(uid, mapping={
                "user_id": uid,
                "nama": f"User Baru {worker_id}",
                "prodi": "Sistem Informasi",
                "skor": str(rng.randint(60, 100))
            })
        else:
            uid = f"USR-{rng.randint(0, INITIAL_ITEMS - 1):06d}"
            _ = r_client.hgetall(uid)
        latencies.append(time.perf_counter() - t0)
    return latencies

def ddb_worker(worker_id):
    rng = random.Random(2000 + worker_id)
    latencies = []
    for step in range(OPS_PER_USER):
        is_write = (step % 5 == 0)  # 20% Write, 80% Read
        t0 = time.perf_counter()
        if is_write:
            uid = f"USR-W-{worker_id}-{step}"
            ddb_client.put_item(
                TableName=TABLE_NAME,
                Item={
                    "user_id": {"S": uid},
                    "nama": {"S": f"User Baru {worker_id}"},
                    "prodi": {"S": "Sistem Informasi"},
                    "skor": {"N": str(rng.randint(60, 100))}
                }
            )
        else:
            uid = f"USR-{rng.randint(0, INITIAL_ITEMS - 1):06d}"
            _ = ddb_client.get_item(
                TableName=TABLE_NAME,
                Key={"user_id": {"S": uid}}
            )
        latencies.append(time.perf_counter() - t0)
    return latencies

def run_concurrent_test(db_name, worker_fn, num_users):
    all_latencies = []
    t_wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=num_users) as executor:
        futures = [executor.submit(worker_fn, w) for w in range(num_users)]
        for f in as_completed(futures):
            all_latencies.extend(f.result())
    wall_duration = time.perf_counter() - t_wall_start

    ms = np.array(all_latencies) * 1000.0
    total_ops = len(all_latencies)
    return {
        "Database": db_name,
        "Concurrent Users": num_users,
        "Total Ops": total_ops,
        "Mean Latency (ms)": round(float(np.mean(ms)), 4),
        "P50 (ms)": round(float(np.percentile(ms, 50)), 4),
        "P95 (ms)": round(float(np.percentile(ms, 95)), 4),
        "P99 (ms)": round(float(np.percentile(ms, 99)), 4),
        "Aggregate Throughput (ops/s)": round(total_ops / wall_duration, 2)
    }

if __name__ == "__main__":
    assert r_client.ping(), "Redis lokal belum berjalan!"
    results = []

    for users in CONCURRENCY_LEVELS:
        print(f"Menyiapkan lingkungan & menguji {users} pengguna serentak ({users * OPS_PER_USER} operasi)...")
        prepare_environment()
        results.append(run_concurrent_test("Redis", redis_worker, users))
        results.append(run_concurrent_test("DynamoDB Local", ddb_worker, users))

    df = pd.DataFrame(results)
    print("\n=== HASIL UJI 3: KONKURENSI MULTI-USER (80% READ / 20% WRITE) ===")
    print(df.to_string(index=False))
    df.to_csv("hasil_uji_3_concurrency.csv", index=False)
    
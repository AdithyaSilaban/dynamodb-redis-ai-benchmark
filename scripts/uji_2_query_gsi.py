import time
import uuid
import random
import redis
import boto3
import numpy as np
import pandas as pd
from boto3.dynamodb.conditions import Key, Attr
from botocore.config import Config

N_RECORDS = 3000
N_QUERIES = 30
TABLE_NAME = "UjiQueryGSI"
GSI_NAME = "ProdiSkorIndex"

r_client = redis.Redis(host="127.0.0.1", port=6379, db=0, decode_responses=True)
ddb = boto3.resource(
    "dynamodb",
    endpoint_url="http://127.0.0.1:8000",
    region_name="ap-southeast-1",
    aws_access_key_id="dummy",
    aws_secret_access_key="dummy",
    config=Config(connect_timeout=5, read_timeout=20, retries={"max_attempts": 5})
)

def generate_dataset(n):
    random.seed(42)
    prodi_list = ["Sistem Informasi", "Informatika", "Teknik Elektro", "Manajemen Rekayasa"]
    return [
        {
            "user_id": f"USR-{i:06d}",
            "nama": f"Mahasiswa Uji {i}",
            "prodi": prodi_list[i % len(prodi_list)],
            "skor": random.randint(50, 99),
            "token": str(uuid.uuid4())
        }
        for i in range(n)
    ]

def calc_query_metrics(latencies_sec):
    ms = np.array(latencies_sec) * 1000.0
    total_time = np.sum(latencies_sec)
    return {
        "Mean Query (ms)": round(float(np.mean(ms)), 4),
        "P95 Query (ms)": round(float(np.percentile(ms, 95)), 4),
        "Throughput (qps)": round(len(latencies_sec) / total_time, 2)
    }

def setup_data(dataset):
    print("Menyiapkan 3.000 data di Redis (Hash + Manual ZSET Index)...")
    r_client.flushdb()
    pipe = r_client.pipeline()
    for row in dataset:
        key = f"usr:{row['user_id']}"
        pipe.hset(key, mapping={k: str(v) for k, v in row.items()})
        # Indeks sekunder manual berbasis Sorted Set per Program Studi
        pipe.zadd(f"idx:prodi:{row['prodi']}", {key: row["skor"]})
    pipe.execute()

    print("Menyiapkan tabel DynamoDB Local dengan Global Secondary Index (GSI)...")
    existing = ddb.meta.client.list_tables().get("TableNames", [])
    if TABLE_NAME in existing:
        old = ddb.Table(TABLE_NAME)
        old.delete()
        old.wait_until_not_exists()

    table = ddb.create_table(
        TableName=TABLE_NAME,
        KeySchema=[{"AttributeName": "user_id", "KeyType": "HASH"}],
        AttributeDefinitions=[
            {"AttributeName": "user_id", "AttributeType": "S"},
            {"AttributeName": "prodi", "AttributeType": "S"},
            {"AttributeName": "skor", "AttributeType": "N"}
        ],
        GlobalSecondaryIndexes=[
            {
                "IndexName": GSI_NAME,
                "KeySchema": [
                    {"AttributeName": "prodi", "KeyType": "HASH"},
                    {"AttributeName": "skor", "KeyType": "RANGE"}
                ],
                "Projection": {"ProjectionType": "ALL"},
                "ProvisionedThroughput": {"ReadCapacityUnits": 1000, "WriteCapacityUnits": 1000}
            }
        ],
        ProvisionedThroughput={"ReadCapacityUnits": 1000, "WriteCapacityUnits": 1000}
    )
    table.wait_until_exists()

    with table.batch_writer() as batch:
        for row in dataset:
            batch.put_item(Item=row)

    print("Setup dataset selesai.\n")
    return table

def run_query_benchmarks(table):
    results = []

    # 1. DynamoDB Scan + FilterExpression (Full Table Scan)
    print("[1/4] Menguji DynamoDB Scan (Tanpa Indeks Sekunder)...")
    lat, matched_count, scanned_count = [], 0, 0
    for _ in range(N_QUERIES):
        t0 = time.perf_counter()
        items = []
        scanned = 0
        scan_kwargs = {
            "FilterExpression": Attr("prodi").eq("Sistem Informasi") & Attr("skor").gte(85)
        }
        while True:
            resp = table.scan(**scan_kwargs)
            items.extend(resp.get("Items", []))
            scanned += resp.get("ScannedCount", 0)
            if "LastEvaluatedKey" not in resp:
                break
            scan_kwargs["ExclusiveStartKey"] = resp["LastEvaluatedKey"]
        lat.append(time.perf_counter() - t0)
        matched_count, scanned_count = len(items), scanned

    results.append({
        "Metode Pencarian": "DynamoDB Scan (Full Table)",
        **calc_query_metrics(lat),
        "Item Dipindai": scanned_count,
        "Hasil Cocok": matched_count
    })

    # 2. DynamoDB Query dengan GSI (Partition Key: prodi, Sort Key: skor)
    print("[2/4] Menguji DynamoDB Query (Dengan Global Secondary Index)...")
    lat, matched_count, scanned_count = [], 0, 0
    for _ in range(N_QUERIES):
        t0 = time.perf_counter()
        items = []
        scanned = 0
        query_kwargs = {
            "IndexName": GSI_NAME,
            "KeyConditionExpression": Key("prodi").eq("Sistem Informasi") & Key("skor").gte(85)
        }
        while True:
            resp = table.query(**query_kwargs)
            items.extend(resp.get("Items", []))
            scanned += resp.get("ScannedCount", 0)
            if "LastEvaluatedKey" not in resp:
                break
            query_kwargs["ExclusiveStartKey"] = resp["LastEvaluatedKey"]
        lat.append(time.perf_counter() - t0)
        matched_count, scanned_count = len(items), scanned

    results.append({
        "Metode Pencarian": "DynamoDB Query (GSI)",
        **calc_query_metrics(lat),
        "Item Dipindai": scanned_count,
        "Hasil Cocok": matched_count
    })

    # 3. Redis SCAN + HGETALL (Tanpa Indeks Sekunder)
    print("[3/4] Menguji Redis SCAN + HGETALL (Tanpa Indeks)...")
    lat, matched_count, scanned_count = [], 0, 0
    for _ in range(N_QUERIES):
        t0 = time.perf_counter()
        items = []
        scanned = 0
        for key in r_client.scan_iter(match="usr:*", count=500):
            scanned += 1
            row = r_client.hgetall(key)
            if row.get("prodi") == "Sistem Informasi" and int(row.get("skor", 0)) >= 85:
                items.append(row)
        lat.append(time.perf_counter() - t0)
        matched_count, scanned_count = len(items), scanned

    results.append({
        "Metode Pencarian": "Redis SCAN + HGETALL (No Index)",
        **calc_query_metrics(lat),
        "Item Dipindai": scanned_count,
        "Hasil Cocok": matched_count
    })

    # 4. Redis Manual Index (Sorted Set ZRANGEBYSCORE + Pipeline)
    print("[4/4] Menguji Redis Manual Index (ZSET + Pipeline)...")
    lat, matched_count, scanned_count = [], 0, 0
    for _ in range(N_QUERIES):
        t0 = time.perf_counter()
        matched_keys = r_client.zrangebyscore("idx:prodi:Sistem Informasi", 85, "+inf")
        pipe = r_client.pipeline()
        for k in matched_keys:
            pipe.hgetall(k)
        items = pipe.execute()
        lat.append(time.perf_counter() - t0)
        matched_count, scanned_count = len(items), len(matched_keys)

    results.append({
        "Metode Pencarian": "Redis Manual ZSET Index",
        **calc_query_metrics(lat),
        "Item Dipindai": scanned_count,
        "Hasil Cocok": matched_count
    })

    return results

if __name__ == "__main__":
    assert r_client.ping(), "Redis lokal belum berjalan!"
    dataset = generate_dataset(N_RECORDS)
    table = setup_data(dataset)
    hasil = run_query_benchmarks(table)

    df = pd.DataFrame(hasil)
    print("\n=== HASIL UJI 2: KUERI ATRIBUT NON-KUNCI (PRODI = 'Sistem Informasi' & SKOR >= 85) ===")
    print(df.to_string(index=False))
    df.to_csv("hasil_uji_2_query_gsi.csv", index=False)
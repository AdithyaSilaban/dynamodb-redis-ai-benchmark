# Amazon DynamoDB vs. Redis Benchmark for AI Workloads

Repositori reproduksibilitas eksperimen mata kuliah **12S3102 Basis Data Lanjut** — Program Studi Sarjana Sistem Informasi, Institut Teknologi Del (Kelompok 10).

## Anggota Kelompok 10 & Pembagian Peran
| Nama | NIM | Peran Utama |
|---|---|---|
| Adithya Philip Jona Putra Silaban | 12S24029 | Penanggung jawab utama Amazon DynamoDB (Docker Compose, skema GSI, uji durabilitas, diagnostik DynamoDB Local, benchmark 100K) |
| Arion Manurung | 12S24014 | Penanggung jawab utama Redis (pemodelan Hash + indeks ZSET, benchmark Redis AOF 100K, uji konkurensi bebas GIL, skrip visualisasi & dokumentasi) |

## Struktur Repositori
- `docker-compose.yml` — Konfigurasi kontainer `redis:7-alpine` (port `6379`) dan `amazon/dynamodb-local:latest` (port `8000`, Docker named volume `dynamodb_vol`).
- `scripts/benchmark_100k_ai.py` — Benchmark utama 100.000 rekaman dataset sintetis AI (RAG chunks + embeddings) selama 3× pengulangan (`Mean ± SD`).
- `scripts/redis_aof_100k_benchmark.py` — Benchmark kontrol 100.000 rekaman khusus Redis 7 dengan persistensi AOF (`fsync=everysec`), mencatat `used_memory`, `used_memory_rss`, dan ukuran berkas AOF.
- `scripts/redis_mp_concurrency.py` — Uji konkurensi multi-pengguna Redis (10, 25, 50 pekerja) memakai `ProcessPoolExecutor` untuk menghindari bottleneck GIL Python.
- `scripts/generate_charts.py` — Generator grafik performa 300 DPI dari berkas CSV mentah.
- `results/raw/` — Hasil pengukuran mentah dan ringkasan statistik dalam format CSV.
- `results/charts/` — Grafik keluaran resolusi 300 DPI untuk laporan dan artikel JICSA.

## Cara Menjalankan Ulang Eksperimen
```bash
# 1. Instal dependensi Python
pip install -r requirements.txt

# 2. Nyalakan kontainer Redis 7 dan Amazon DynamoDB Local
docker compose up -d
docker ps

# 3. Jalankan benchmark utama 100.000 rekaman (3x pengulangan)
python scripts/benchmark_100k_ai.py

# 4. Jalankan eksperimen kontrol Redis (AOF everysec & konkurensi multiprocessing)
python scripts/redis_aof_100k_benchmark.py
python scripts/redis_mp_concurrency.py

# 5. Bangkitkan grafik performa 300 DPI
python scripts/generate_charts.py

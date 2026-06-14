"""
Nama File: etl_transjakarta.py
Deskripsi: Script ETL (Extract, Transform, Load) untuk memproses data transaksi Transjakarta
            dari CSV, melakukan pembersihan data, penambahan kolom turunan, dan memuatnya
            ke dalam skema data warehouse PostgreSQL (transjakarta_dw).
Cara Menjalankan:
  python ETL/etl_transjakarta.py
"""

import os
import psycopg2
import pandas as pd
import numpy as np
from datetime import datetime

# =========================================================================
# KONFIGURASI DATABASE POSTGRESQL
# =========================================================================
DB_HOST = os.environ.get("PGHOST", "localhost")
DB_PORT = int(os.environ.get("PGPORT", 5432))
DB_NAME = os.environ.get("PGDATABASE", "transjakarta_dw")
DB_USER = os.environ.get("PGUSER", "postgres")
DB_PASSWORD = os.environ.get("PGPASSWORD", "postgres")  # Sesuaikan password Anda di sini

# =========================================================================
# KONFIGURASI PATH
# =========================================================================
CSV_PATH = 'Transjakarta_data.csv'
SCHEMA_PATH = 'schema_dw.sql'
DATAMART_PATH = 'data mart.sql'

# Jika dijalankan dari subfolder ETL/, cari file di folder induk (root)
if not os.path.exists(CSV_PATH):
    parent_csv = os.path.join('..', 'Transjakarta_data.csv')
    if os.path.exists(parent_csv):
        CSV_PATH = parent_csv

if not os.path.exists(SCHEMA_PATH):
    parent_schema = os.path.join('..', 'schema_dw.sql')
    if os.path.exists(parent_schema):
        SCHEMA_PATH = parent_schema

if not os.path.exists(DATAMART_PATH):
    parent_datamart = os.path.join('..', 'data mart.sql')
    if os.path.exists(parent_datamart):
        DATAMART_PATH = parent_datamart

# Pemetaan nama hari ke bahasa Indonesia
DAY_MAP = {
    'Monday': 'Senin',
    'Tuesday': 'Selasa',
    'Wednesday': 'Rabu',
    'Thursday': 'Kamis',
    'Friday': 'Jumat',
    'Saturday': 'Sabtu',
    'Sunday': 'Minggu'
}

def load_schema(conn, schema_path):
    """Membaca dan menjalankan script DDL SQL untuk inisialisasi database."""
    if not os.path.exists(schema_path):
        raise FileNotFoundError(f"File skema SQL tidak ditemukan di: {schema_path}")
        
    print(f"[INIT] Menjalankan script skema database dari: {schema_path}")
    with open(schema_path, 'r', encoding='utf-8') as f:
        schema_sql = f.read()
    
    cursor = conn.cursor()
    cursor.execute(schema_sql)
    conn.commit()
    print("[INIT] Skema database berhasil dibuat.")

def get_age_category(birth_year):
    """Menentukan kategori usia berdasarkan tahun referensi 2023."""
    if pd.isna(birth_year):
        return "Dewasa" # Default jika kosong
    
    age = 2023 - int(birth_year)
    if age <= 12:
        return "Anak-anak"
    elif age <= 17:
        return "Remaja"
    elif age <= 59:
        return "Dewasa"
    else:
        return "Lansia"

def get_rush_hour_category(hour):
    """Menentukan kategori jam sibuk (rush hour)."""
    if 5 <= hour <= 9:
        return "Morning Rush Hour"
    elif 16 <= hour <= 20:
        return "Evening Rush Hour"
    else:
        return "Non Rush Hour"

def get_row_count(conn, table_name):
    """Mengambil jumlah baris di suatu tabel."""
    cursor = conn.cursor()
    cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
    return cursor.fetchone()[0]

def insert_dataframe_to_db(conn, df, table_name):
    """Memasukkan Pandas DataFrame ke tabel database."""
    cursor = conn.cursor()
    
    # Hitung jumlah baris sebelum insert
    count_before = get_row_count(conn, table_name)
    
    # Konversi tipe data NaN/NaT menjadi None agar compatible dengan NULL di database
    df_clean = df.astype(object).where(pd.notnull(df), None)
    
    # Susun query SQL insert (PostgreSQL menggunakan %s sebagai parameter placeholder)
    columns = list(df.columns)
    placeholders = ", ".join(["%s"] * len(columns))
    col_str = ", ".join(columns)
    query = f"INSERT INTO {table_name} ({col_str}) VALUES ({placeholders})"
    
    # Eksekusi insert secara batch
    records = [tuple(x) for x in df_clean.values]
    cursor.executemany(query, records)
    conn.commit()
    
    # Hitung jumlah baris setelah insert
    count_after = get_row_count(conn, table_name)
    rows_inserted = count_after - count_before
    
    print(f"  [LOAD] Tabel '{table_name}': berhasil memuat {rows_inserted} baris baru (Total data saat ini: {count_after})")
    return rows_inserted

def main():
    start_time = datetime.now()
    print("=== MEMULAI PROSES ETL TRANSJAKARTA (POSTGRESQL) ===")
    
    # -------------------------------------------------------------------------
    # 1. EXTRACT
    # -------------------------------------------------------------------------
    print("\n[EXTRACT] Membaca data dari CSV...")
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"File dataset CSV tidak ditemukan di: {CSV_PATH}")
        
    df = pd.read_csv(CSV_PATH)
    print(f"[EXTRACT] Berhasil memuat {len(df)} baris dan {len(df.columns)} kolom.")
    
    # -------------------------------------------------------------------------
    # 2. STAGING / CLEANING
    # -------------------------------------------------------------------------
    print("\n[STAGE] Melakukan pembersihan data (Staging & Cleaning)...")
    
    # Hapus baris yang corridorID kosong
    initial_rows = len(df)
    df = df.dropna(subset=['corridorID'])
    deleted_corridors = initial_rows - len(df)
    print(f"  - Menghapus {deleted_corridors} baris dengan corridorID kosong.")
    
    # Imputasi tapInStops dan tapInStopsName dengan "UNKNOWN" (untuk data quality dan referensi join)
    df['tapInStops'] = df['tapInStops'].fillna('UNKNOWN')
    df['tapInStopsName'] = df['tapInStopsName'].fillna('UNKNOWN')
    df['tapInStopsLat'] = df['tapInStopsLat'].fillna(0.0)
    df['tapInStopsLon'] = df['tapInStopsLon'].fillna(0.0)
    print("  - Mengisi tapInStops/Name kosong dengan 'UNKNOWN'.")
    
    # Imputasi tapOutStops dan tapOutStopsName dengan "UNKNOWN"
    df['tapOutStops'] = df['tapOutStops'].fillna('UNKNOWN')
    df['tapOutStopsName'] = df['tapOutStopsName'].fillna('UNKNOWN')
    df['tapOutStopsLat'] = df['tapOutStopsLat'].fillna(0.0)
    df['tapOutStopsLon'] = df['tapOutStopsLon'].fillna(0.0)
    print("  - Mengisi tapOutStops/Name kosong dengan 'UNKNOWN'.")
    
    # Konversi tapInTime dan tapOutTime ke datetime
    df['tapInTime'] = pd.to_datetime(df['tapInTime'], errors='coerce')
    df['tapOutTime'] = pd.to_datetime(df['tapOutTime'], errors='coerce')
    
    # Imputasi tapOutTime kosong dengan tapInTime + 30 menit
    missing_out_time = df['tapOutTime'].isna()
    df.loc[missing_out_time, 'tapOutTime'] = df.loc[missing_out_time, 'tapInTime'] + pd.Timedelta(minutes=30)
    print(f"  - Mengimputasi {missing_out_time.sum()} tapOutTime kosong dengan tapInTime + 30 menit.")
    
    # Imputasi payAmount kosong dengan nilai flat tariff 3500
    missing_pay = df['payAmount'].isna()
    df['payAmount'] = df['payAmount'].fillna(3500.0)
    print(f"  - Mengimputasi {missing_pay.sum()} payAmount kosong dengan nilai flat 3500.")
    
    # Hapus duplikat berdasarkan transID
    before_dedup = len(df)
    df = df.drop_duplicates(subset=['transID'])
    deduplicated = before_dedup - len(df)
    print(f"  - Menghapus {deduplicated} baris transaksi duplikat berdasarkan transID.")
    print(f"  - Selesai Staging: Tersisa {len(df)} baris data bersih.")
 
    # -------------------------------------------------------------------------
    # 3. TRANSFORM (Kolom Turunan)
    # -------------------------------------------------------------------------
    print("\n[TRANSFORM] Membuat kolom-kolom turunan...")
    
    # a. tapInHour & tapOutHour
    df['tapInHour'] = df['tapInTime'].dt.hour
    df['tapOutHour'] = df['tapOutTime'].dt.hour
    
    # b. tapInDay (Hari dalam bahasa Indonesia)
    df['tapInDay'] = df['tapInTime'].dt.day_name().map(DAY_MAP)
    
    # c. tapInWeek (Nomor minggu ISO)
    df['tapInWeek'] = df['tapInTime'].dt.isocalendar().week.astype(int)
    
    # d. ageCategory
    df['ageCategory'] = df['payCardBirthDate'].apply(get_age_category)
    
    # e. rush_hour
    df['rush_hour'] = df['tapInHour'].apply(get_rush_hour_category)
    
    # f. is_complete_trip
    df['is_complete_trip'] = (df['tapOutStops'] != 'UNKNOWN').astype(int)
    
    # g. durasi_perjalanan_menit
    df['durasi_perjalanan_menit'] = (df['tapOutTime'] - df['tapInTime']).dt.total_seconds() / 60.0
    # Memastikan tidak ada durasi negatif
    df['durasi_perjalanan_menit'] = df['durasi_perjalanan_menit'].clip(lower=0)
    
    print("  - Kolom turunan berhasil dibuat (tapInHour, tapOutHour, tapInDay, tapInWeek, ageCategory, rush_hour, is_complete_trip, durasi_perjalanan_menit).")
 
    # -------------------------------------------------------------------------
    # 4. MEMPERSIAPKAN DATA UNTUK TABEL DIMENSI & FAKTA
    # -------------------------------------------------------------------------
    print("\n[TRANSFORM] Membagi data menjadi skema bintang (Star Schema)...")
    
    # 4.1. dim_waktu
    waktu_df = pd.DataFrame()
    waktu_df['datetime'] = df['tapInTime'].dt.floor('h')
    waktu_df = waktu_df.drop_duplicates().sort_values('datetime')
    
    waktu_df['date_id'] = waktu_df['datetime'].dt.strftime('%Y%m%d%H').astype(int)
    waktu_df['tanggal'] = waktu_df['datetime'].dt.strftime('%Y-%m-%d')
    waktu_df['jam'] = waktu_df['datetime'].dt.hour
    waktu_df['hari_minggu'] = waktu_df['datetime'].dt.day_name().map(DAY_MAP)
    waktu_df['nomor_minggu'] = waktu_df['datetime'].dt.isocalendar().week.astype(int)
    waktu_df['bulan'] = waktu_df['datetime'].dt.month
    waktu_df['kuartal'] = waktu_df['datetime'].dt.quarter
    waktu_df['tahun'] = waktu_df['datetime'].dt.year
    waktu_df['rush_hour_category'] = waktu_df['jam'].apply(get_rush_hour_category)
    waktu_df['is_weekend'] = waktu_df['datetime'].dt.dayofweek.isin([5, 6]).astype(int)
    
    dim_waktu_data = waktu_df.drop(columns=['datetime'])
    
    # 4.2. dim_koridor
    dim_koridor_data = df.groupby('corridorID')['corridorName'].first().fillna('UNKNOWN').reset_index()
    dim_koridor_data = dim_koridor_data.rename(columns={'corridorID': 'corridor_id'})
    
    # 4.3. dim_halte
    stops_in = df[['tapInStops', 'tapInStopsName', 'tapInStopsLat', 'tapInStopsLon']].rename(columns={
        'tapInStops': 'stop_id',
        'tapInStopsName': 'nama_halte',
        'tapInStopsLat': 'latitude',
        'tapInStopsLon': 'longitude'
    })
    stops_out = df[['tapOutStops', 'tapOutStopsName', 'tapOutStopsLat', 'tapOutStopsLon']].rename(columns={
        'tapOutStops': 'stop_id',
        'tapOutStopsName': 'nama_halte',
        'tapOutStopsLat': 'latitude',
        'tapOutStopsLon': 'longitude'
    })
    dim_halte_data = pd.concat([stops_in, stops_out], ignore_index=True)
    dim_halte_data = dim_halte_data.drop_duplicates(subset=['stop_id']).dropna(subset=['stop_id'])
    dim_halte_data['latitude'] = pd.to_numeric(dim_halte_data['latitude'], errors='coerce').fillna(0.0)
    dim_halte_data['longitude'] = pd.to_numeric(dim_halte_data['longitude'], errors='coerce').fillna(0.0)
    
    # 4.4. dim_penumpang
    dim_penumpang_data = df[['payCardID', 'payCardSex', 'payCardBirthDate', 'payCardBank', 'ageCategory']].drop_duplicates(subset=['payCardID']).copy()
    dim_penumpang_data = dim_penumpang_data.rename(columns={
        'payCardSex': 'jenis_kelamin',
        'payCardBirthDate': 'tahun_lahir',
        'payCardBank': 'jenis_kartu'
    })
    dim_penumpang_data['payCardID'] = dim_penumpang_data['payCardID'].astype(str)
    dim_penumpang_data['usia'] = 2023 - dim_penumpang_data['tahun_lahir']
    # Di PostgreSQL serial id dihandle otomatis oleh sequence, tapi karena kita load batch manual
    # kita bisa berikan id eksplisit untuk keselarasan
    dim_penumpang_data['penumpang_id'] = range(1, len(dim_penumpang_data) + 1)
    dim_penumpang_data = dim_penumpang_data[['penumpang_id', 'payCardID', 'jenis_kelamin', 'tahun_lahir', 'usia', 'ageCategory', 'jenis_kartu']]
    
    # 4.5. fakta_tapinout
    fact_df = df.copy()
    fact_df['payCardID'] = fact_df['payCardID'].astype(str)
    fact_df = fact_df.merge(dim_penumpang_data[['payCardID', 'penumpang_id']], on='payCardID', how='left')
    fact_df['date_id'] = fact_df['tapInTime'].dt.strftime('%Y%m%d%H').astype(int)
    
    # Format waktu ke string ISO untuk PostgreSQL timestamp
    fact_df['tap_in_time_str'] = fact_df['tapInTime'].dt.strftime('%Y-%m-%d %H:%M:%S')
    fact_df['tap_out_time_str'] = fact_df['tapOutTime'].dt.strftime('%Y-%m-%d %H:%M:%S')
    
    fakta_data = fact_df[[
        'transID', 'date_id', 'corridorID', 'tapInStops', 'tapOutStops', 'penumpang_id',
        'tap_in_time_str', 'tap_out_time_str', 'tapInHour', 'tapOutHour', 'tapInDay',
        'rush_hour', 'payAmount', 'durasi_perjalanan_menit', 'is_complete_trip'
    ]].copy()
    
    fakta_data.columns = [
        'transaksi_id', 'date_id', 'corridor_id', 'stop_in_id', 'stop_out_id', 'penumpang_id',
        'tap_in_time', 'tap_out_time', 'tap_in_hour', 'tap_out_hour', 'tap_in_day',
        'rush_hour_flag', 'tarif', 'durasi_perjalanan_menit', 'is_complete_trip'
    ]

    print(f"  - Data dimensi & fakta siap dimuat.")
 
    # -------------------------------------------------------------------------
    # 5. LOAD (Memasukkan ke PostgreSQL)
    # -------------------------------------------------------------------------
    print(f"\n[LOAD] Membuka koneksi database PostgreSQL ({DB_NAME})...")
    try:
        conn = psycopg2.connect(
            host=DB_HOST,
            port=DB_PORT,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD
        )
    except Exception as e:
        print(f"\n[ERROR] Gagal terhubung ke PostgreSQL: {e}")
        print("Silakan pastikan server PostgreSQL Anda aktif dan database 'transjakarta_dw' sudah dibuat.")
        return
        
    try:
        # Inisialisasi skema database
        load_schema(conn, SCHEMA_PATH)
        
        # Load tabel dimensi
        print("\n[LOAD] Memasukkan data ke dalam tabel dimensi...")
        insert_dataframe_to_db(conn, dim_waktu_data, 'dim_waktu')
        insert_dataframe_to_db(conn, dim_koridor_data, 'dim_koridor')
        insert_dataframe_to_db(conn, dim_halte_data, 'dim_halte')
        insert_dataframe_to_db(conn, dim_penumpang_data, 'dim_penumpang')
        
        # Load tabel fakta
        print("\n[LOAD] Memasukkan data ke dalam tabel fakta...")
        insert_dataframe_to_db(conn, fakta_data, 'fakta_tapinout')
        
        # Load data mart jika file exists
        if os.path.exists(DATAMART_PATH):
            print(f"\n[LOAD] Menjalankan script data mart dari: {DATAMART_PATH}")
            with open(DATAMART_PATH, 'r', encoding='utf-8') as f:
                datamart_sql = f.read()
            cursor = conn.cursor()
            cursor.execute(datamart_sql)
            conn.commit()
            print("[LOAD] Data mart berhasil dibuat.")
            
        print("\n[LOAD] Proses ETL selesai dengan sukses!")
        
    except Exception as e:
        print(f"\n[ERROR] Terjadi kesalahan dalam proses LOAD: {e}")
        conn.rollback()
        raise e
    finally:
        conn.close()
        
    end_time = datetime.now()
    duration = end_time - start_time
    print(f"\n=== TOTAL WAKTU EKSEKUSI ETL: {duration.total_seconds():.2f} detik ===")

if __name__ == '__main__':
    main()

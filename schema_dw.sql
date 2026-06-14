/**
 * Nama File: schema_dw.sql
 * Deskripsi: Script DDL untuk mendefinisikan skema Data Warehouse (DW) Transjakarta di PostgreSQL.
 *            Berisi tabel dimensi (dim_waktu, dim_koridor, dim_halte, dim_penumpang)
 *            dan tabel fakta (fakta_tapinout) beserta View analisis.
 */

-- Hapus tabel dan view lama jika ada (CASCADE akan otomatis menghapus view yang bergantung)
DROP TABLE IF EXISTS fakta_tapinout CASCADE;
DROP TABLE IF EXISTS dim_waktu CASCADE;
DROP TABLE IF EXISTS dim_koridor CASCADE;
DROP TABLE IF EXISTS dim_halte CASCADE;
DROP TABLE IF EXISTS dim_penumpang CASCADE;

-- 1. TABEL DIMENSI: dim_waktu
CREATE TABLE dim_waktu (
    date_id INT PRIMARY KEY,
    tanggal DATE NOT NULL,
    jam INT NOT NULL,
    hari_minggu VARCHAR(15) NOT NULL,
    nomor_minggu INT NOT NULL,
    bulan INT NOT NULL,
    kuartal INT NOT NULL,
    tahun INT NOT NULL,
    rush_hour_category VARCHAR(30) NOT NULL,
    is_weekend INT NOT NULL
);

-- 2. TABEL DIMENSI: dim_koridor
CREATE TABLE dim_koridor (
    corridor_id VARCHAR(20) PRIMARY KEY,
    corridorName VARCHAR(255) NOT NULL
);

-- 3. TABEL DIMENSI: dim_halte
CREATE TABLE dim_halte (
    stop_id VARCHAR(50) PRIMARY KEY,
    nama_halte VARCHAR(255) NOT NULL,
    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION
);

-- 4. TABEL DIMENSI: dim_penumpang
CREATE TABLE dim_penumpang (
    penumpang_id SERIAL PRIMARY KEY,
    payCardID VARCHAR(50) UNIQUE NOT NULL,
    jenis_kelamin VARCHAR(5),
    tahun_lahir INT,
    usia INT,
    ageCategory VARCHAR(30),
    jenis_kartu VARCHAR(100)
);

-- 5. TABEL FAKTA: fakta_tapinout
CREATE TABLE fakta_tapinout (
    transaksi_id VARCHAR(50) PRIMARY KEY,
    date_id INT,
    corridor_id VARCHAR(20),
    stop_in_id VARCHAR(50),
    stop_out_id VARCHAR(50),
    penumpang_id INT,
    tap_in_time TIMESTAMP NOT NULL,
    tap_out_time TIMESTAMP NOT NULL,
    tap_in_hour INT NOT NULL,
    tap_out_hour INT NOT NULL,
    tap_in_day VARCHAR(15) NOT NULL,
    rush_hour_flag VARCHAR(30) NOT NULL,
    tarif DOUBLE PRECISION NOT NULL,
    durasi_perjalanan_menit DOUBLE PRECISION NOT NULL,
    is_complete_trip INT NOT NULL,
    FOREIGN KEY (date_id) REFERENCES dim_waktu(date_id),
    FOREIGN KEY (corridor_id) REFERENCES dim_koridor(corridor_id),
    FOREIGN KEY (stop_in_id) REFERENCES dim_halte(stop_id),
    FOREIGN KEY (stop_out_id) REFERENCES dim_halte(stop_id),
    FOREIGN KEY (penumpang_id) REFERENCES dim_penumpang(penumpang_id)
);

-- =========================================================================
-- VIEW ANALISIS
-- =========================================================================

-- View 1: v_occupancy_per_corridor_hour
CREATE VIEW v_occupancy_per_corridor_hour AS
SELECT 
    corridor_id,
    tap_in_hour,
    COUNT(*) AS total_transaksi,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY corridor_id), 2) AS pct_rush_hour
FROM fakta_tapinout
GROUP BY corridor_id, tap_in_hour;

-- View 2: v_passenger_segment
CREATE VIEW v_passenger_segment AS
SELECT 
    f.corridor_id,
    p.ageCategory,
    p.jenis_kelamin,
    COUNT(DISTINCT f.penumpang_id) AS jumlah_penumpang
FROM fakta_tapinout f
JOIN dim_penumpang p ON f.penumpang_id = p.penumpang_id
GROUP BY f.corridor_id, p.ageCategory, p.jenis_kelamin;

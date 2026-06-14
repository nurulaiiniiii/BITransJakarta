-- =========================================================================
-- Nama File: data mart.sql
-- Deskripsi: Script query SQL untuk membuat Data Mart / View Analisis tambahan
--            berdasarkan data warehouse BI Transjakarta di PostgreSQL.
-- =========================================================================

-- 1. DATA MART: Ringkasan Kinerja Koridor Bulanan
CREATE OR REPLACE VIEW dm_koridor_summary AS
SELECT 
    k.corridor_id,
    k.corridorName AS nama_koridor,
    COUNT(f.transaksi_id) AS total_penumpang,
    SUM(f.tarif) AS total_pendapatan,
    AVG(f.durasi_perjalanan_menit) AS rata_rata_durasi_menit,
    SUM(f.is_complete_trip) AS total_perjalanan_lengkap,
    ROUND(100.0 * SUM(f.is_complete_trip) / COUNT(f.transaksi_id), 2) AS persentase_perjalanan_lengkap
FROM fakta_tapinout f
JOIN dim_koridor k ON f.corridor_id = k.corridor_id
GROUP BY k.corridor_id, k.corridorName;

-- 2. DATA MART: Analisis Loyalitas & Frekuensi Rider
CREATE OR REPLACE VIEW dm_passenger_loyalty AS
SELECT 
    p.penumpang_id,
    p.payCardID,
    p.jenis_kelamin,
    p.ageCategory AS kategori_usia,
    p.jenis_kartu,
    COUNT(f.transaksi_id) AS total_trip,
    CASE 
        WHEN COUNT(f.transaksi_id) <= 4 THEN 'Casual Rider'
        WHEN COUNT(f.transaksi_id) <= 20 THEN 'Regular Rider'
        ELSE 'Loyal Commuter'
    END AS kategori_loyalitas
FROM fakta_tapinout f
JOIN dim_penumpang p ON f.penumpang_id = p.penumpang_id
GROUP BY p.penumpang_id, p.payCardID, p.jenis_kelamin, p.ageCategory, p.jenis_kartu;

-- 3. DATA MART: Analisis Kepadatan Jam Sibuk (Rush Hour)
CREATE OR REPLACE VIEW dm_rush_hour_analysis AS
SELECT 
    w.rush_hour_category,
    w.is_weekend,
    COUNT(f.transaksi_id) AS jumlah_perjalanan,
    SUM(f.tarif) AS total_tarif,
    ROUND(AVG(f.durasi_perjalanan_menit)::numeric, 2) AS rata_rata_durasi_perjalanan
FROM fakta_tapinout f
JOIN dim_waktu w ON f.date_id = w.date_id
GROUP BY w.rush_hour_category, w.is_weekend;

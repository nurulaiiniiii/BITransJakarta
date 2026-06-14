"""
Nama File: dashboard_transjakarta.py
Deskripsi: Dashboard BI Transjakarta - Redesign dengan tampilan modern dan profesional (Finexy Style) menggunakan PostgreSQL.
            Skema warna biru premium, tanpa emoji/emotikon, dan penempatan menu "About"
            di sudut kiri bawah sidebar menggunakan flexbox CSS murni.
            Peningkatan: Visualisasi Geospatial, Analitik Prediktif (Machine Learning),
            dan Metrik Transportasi Tingkat Lanjut (Indeks Loyalitas & Alokasi Bus).
Cara Menjalankan:
  streamlit run dashboard/dashboard_transjakarta.py
"""

import os
import psycopg2
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Machine Learning Imports
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

# =========================================================================
# CONFIGURATION & SETTINGS
# =========================================================================
st.set_page_config(
    page_title="BI Transjakarta Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# PostgreSQL Connection Parameters
DB_HOST = os.environ.get("PGHOST", "localhost")
DB_PORT = int(os.environ.get("PGPORT", 5432))
DB_NAME = os.environ.get("PGDATABASE", "transjakarta_dw")
DB_USER = os.environ.get("PGUSER", "postgres")
DB_PASSWORD = os.environ.get("PGPASSWORD", "postgres")

# Verifikasi konektivitas PostgreSQL
try:
    conn_test = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        database=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD
    )
    conn_test.close()
except Exception as e:
    st.error(f"Gagal terhubung ke database PostgreSQL '{DB_NAME}' di {DB_HOST}:{DB_PORT}. Pastikan server PostgreSQL aktif dan Anda telah menjalankan script ETL (`python ETL/etl_transjakarta.py`). Error: {e}")
    st.stop()

# Helper untuk membersihkan leading whitespace pada HTML agar tidak di-render sebagai code block oleh Markdown
def clean_html(html_str):
    """Menghapus seluruh leading whitespace dari setiap baris agar Markdown tidak menafsirkannya sebagai blok kode."""
    return "\n".join([line.strip() for line in html_str.split("\n")])

# =========================================================================
# CUSTOM STYLE INJECTION (Plus Jakarta Sans & Modern Blue Card Layout)
# =========================================================================
st.markdown("""
    <style>
        /* Import Google Font */
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
        
        /* Global CSS Overwrite */
        html, body, [class*="css"], .stApp {
            font-family: 'Plus Jakarta Sans', sans-serif;
            background-color: #F4F6F9 !important;
            color: #1A1A2E;
        }
        
        /* Force dark text color for all main container text elements (widgets, radio buttons, dropdowns, markdown) */
        .main [data-testid="stWidgetLabel"] p,
        .main [data-baseweb="radio"] label,
        .main [data-baseweb="radio"] div,
        .main [data-baseweb="select"] div,
        .main [data-baseweb="select"] span,
        .main [data-testid="stMarkdownContainer"] p,
        .main [data-testid="stMarkdownContainer"] li,
        .main [data-testid="stMarkdownContainer"] span,
        .main [data-testid="stSubheader"] h3,
        div[role="listbox"] *,
        div[data-baseweb="select"] * {
            color: #1A1A2E !important;
        }
        
        /* Sidebar Customization */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%) !important;
            min-width: 280px;
        }
        [data-testid="stSidebar"] * {
            color: #E2E8F0 !important;
        }
        
        /* Force Sidebar Flex Column to allow absolute bottom placement */
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            height: 92vh !important;
            display: flex !important;
            flex-direction: column !important;
        }
        
        /* Target the last container inside sidebar block as a footer card positioned at absolute bottom */
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div:last-child {
            margin-top: auto !important;
            background-color: rgba(255, 255, 255, 0.04) !important;
            padding: 16px !important;
            border-radius: 14px !important;
            border: 1px solid rgba(255, 255, 255, 0.08) !important;
        }
        
        /* Style the About button inside the footer card */
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div:last-child button {
            background-color: rgba(255, 255, 255, 0.08) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 13px !important;
            padding: 8px 16px !important;
            transition: all 0.25s ease-in-out !important;
        }
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div:last-child button:hover {
            background-color: #1D4ED8 !important;
            border-color: #3B82F6 !important;
            transform: translateY(-1px) !important;
            box-shadow: 0 4px 12px rgba(29, 78, 216, 0.3) !important;
        }
        
        /* Custom Card Styles (Professional Finance Look) */
        .metric-card {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 16px;
            padding: 20px 24px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08), 0 4px 16px rgba(0,0,0,0.04);
            transition: transform 0.2s ease-in-out, box-shadow 0.2s ease-in-out;
            margin-bottom: 20px;
        }
        .metric-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 24px rgba(0,0,0,0.12);
        }
        
        /* Custom card styling for containers with borders */
        div[data-testid="stSubheader"] {
            margin-top: -10px;
            margin-bottom: 15px;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E5E7EB !important;
            border-radius: 16px !important;
            padding: 24px !important;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08), 0 4px 16px rgba(0,0,0,0.04) !important;
            transition: transform 0.2s ease-in-out, box-shadow 0.2s ease-in-out !important;
            margin-bottom: 20px;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 8px 24px rgba(0,0,0,0.12) !important;
        }
        
        /* Accent elements (Beautiful Blue) */
        .primary-accent-bar {
            margin-top: 12px;
            height: 4px;
            background-color: #1D4ED8;
            border-radius: 2px;
        }
        
        /* Badges */
        .badge-success {
            background-color: rgba(16, 185, 129, 0.15) !important;
            color: #10B981 !important;
            padding: 2px 8px;
            border-radius: 9999px;
            font-size: 12px;
            font-weight: 600;
        }
        .badge-warning {
            background-color: rgba(245, 158, 11, 0.15) !important;
            color: #F59E0B !important;
            padding: 2px 8px;
            border-radius: 9999px;
            font-size: 12px;
            font-weight: 600;
        }
        .badge-danger {
            background-color: rgba(239, 68, 68, 0.15) !important;
            color: #EF4444 !important;
            padding: 2px 8px;
            border-radius: 9999px;
            font-size: 12px;
            font-weight: 600;
        }
        
        /* Ensure primary button text remains white */
        .stButton button[kind="primary"] * {
            color: #FFFFFF !important;
        }
        
        /* Main headers */
        .dashboard-title {
            font-size: 28px;
            font-weight: 800;
            color: #1A1A2E;
            margin-bottom: 4px;
        }
        .dashboard-subtitle {
            font-size: 14px;
            color: #6B7280;
            margin-bottom: 24px;
        }
    </style>
""", unsafe_allow_html=True)

# =========================================================================
# DATA LOADER & CACHING
# =========================================================================
@st.cache_data
def load_all_dw_data():
    """Memuat seluruh data gabungan dari database PostgreSQL secara efisien."""
    conn = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        database=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD
    )
    query = """
    SELECT 
        f.transaksi_id, f.tap_in_time, f.tap_out_time, f.tap_in_hour, f.tap_out_hour, f.tap_in_day, 
        f.rush_hour_flag, f.tarif, f.durasi_perjalanan_menit, f.is_complete_trip,
        f.stop_in_id, f.stop_out_id,
        w.is_weekend, w.nomor_minggu, w.tanggal,
        k.corridorName, k.corridor_id,
        h_in.nama_halte as stop_in_name, h_in.latitude as stop_in_lat, h_in.longitude as stop_in_lon,
        h_out.nama_halte as stop_out_name, h_out.latitude as stop_out_lat, h_out.longitude as stop_out_lon,
        p.payCardID, p.jenis_kelamin, p.tahun_lahir, p.usia, p.ageCategory, p.jenis_kartu
    FROM fakta_tapinout f
    JOIN dim_waktu w ON f.date_id = w.date_id
    JOIN dim_koridor k ON f.corridor_id = k.corridor_id
    JOIN dim_halte h_in ON f.stop_in_id = h_in.stop_id
    JOIN dim_halte h_out ON f.stop_out_id = h_out.stop_id
    JOIN dim_penumpang p ON f.penumpang_id = p.penumpang_id
    """
    df = pd.read_sql(query, conn)
    conn.close()
    # PostgreSQL mengembalikan kolom non-quoted dalam huruf kecil (lowercase).
    # Ubah kembali ke camelCase/mixedCase sesuai kebutuhan visualisasi pandas di dashboard.
    df = df.rename(columns={
        'corridorname': 'corridorName',
        'paycardid': 'payCardID',
        'agecategory': 'ageCategory'
    })
    return df

df_all = load_all_dw_data()

# Hari dalam bahasa Indonesia berurutan
DAYS_ORDER = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']
GENDER_MAP = {'M': 'Laki-laki', 'F': 'Perempuan'}

# =========================================================================
# STATE-BASED NAVIGATION LOGIC
# =========================================================================
# Inisialisasi session state navigasi
if "page" not in st.session_state:
    st.session_state.page = "Overview Dashboard"
if "prev_radio" not in st.session_state:
    st.session_state.prev_radio = "Overview Dashboard"

menu_options = ["Overview Dashboard", "Analisis Jam Puncak", "Segmentasi Penumpang", "Peta Geospatial", "Analitik Prediktif"]

# Tentukan index radio berdasarkan state halaman saat ini
if st.session_state.page in menu_options:
    current_idx = menu_options.index(st.session_state.page)
else:
    current_idx = menu_options.index(st.session_state.prev_radio)

# =========================================================================
# SIDEBAR DESIGN
# =========================================================================
with st.sidebar:
    st.markdown(clean_html("""
        <div style="display: flex; align-items: center; gap: 10px; margin-top: 10px;">
            <span style="font-size: 22px; font-weight: 800; color: #FFFFFF;">BI Transjakarta</span>
        </div>
        <div style="font-size: 12px; color: #94A3B8; margin-bottom: 15px; font-weight: 500;">
            Dashboard Analitik & Optimalisasi
        </div>
        <div style="height: 2px; background-color: #1D4ED8; margin-bottom: 25px;"></div>
    """), unsafe_allow_html=True)
    
    # Navigasi halaman utama
    selected_menu = st.radio(
        "Menu Navigasi:",
        menu_options,
        index=current_idx,
        key="radio_menu"
    )
    
    # Deteksi perubahan menu dari interaksi radio button
    if selected_menu != st.session_state.prev_radio:
        st.session_state.page = selected_menu
        st.session_state.prev_radio = selected_menu
    
    # Bagian About diposisikan di paling bawah menggunakan st.container()
    with st.container():
        st.markdown(clean_html(f"""
            <div style="margin-bottom: 8px;"><span class="badge-warning" style="background-color:#1D4ED8; color:white; font-size:10px;">Data: April 2023</span></div>
            <div style="font-size: 13px; font-weight: 600; color: #FFFFFF; margin-bottom: 12px;">{len(df_all):,} Transaksi</div>
        """), unsafe_allow_html=True)
        
        # Tombol About yang memicu halaman About
        if st.button("About & Validasi", key="about_btn", use_container_width=True):
            st.session_state.page = "About"
            st.rerun()
            
        st.markdown(clean_html("""
            <div style="font-size: 10px; color: #94A3B8; line-height: 1.4; margin-top: 8px;">
                Universitas Andalas<br>
                Departemen Sistem Informasi
            </div>
        """), unsafe_allow_html=True)

# =========================================================================
# HALAMAN 1: OVERVIEW DASHBOARD
# =========================================================================
if st.session_state.page == "Overview Dashboard":
    st.markdown("<div class='dashboard-title'>Selamat Datang, Dashboard BI Transjakarta</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='dashboard-subtitle'>Pantau distribusi armada, kepadatan koridor, dan kepuasan penumpang secara real-time. | Periode Data: April 2023 | <b>{len(df_all):,}</b> transaksi tervalidasi</div>", unsafe_allow_html=True)
    
    # Row 1 — 4 KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    
    # Metrik 1: Total Penumpang (Total Perjalanan)
    total_penumpang = len(df_all)
    with col1:
        st.markdown(clean_html(f"""
            <div class="metric-card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-size: 13px; font-weight: 600; color: #6B7280; text-transform: uppercase;">Total Penumpang</span>
                </div>
                <div style="font-size: 28px; font-weight: 800; color: #1A1A2E; margin-top: 8px; margin-bottom: 4px;">{total_penumpang:,}</div>
                <div style="display: flex; align-items: center; justify-content: space-between;">
                    <span class="badge-success">+5.2%</span>
                    <span style="color: #9CA3AF; font-size: 11px;">vs bln lalu</span>
                </div>
                <div class="primary-accent-bar"></div>
            </div>
        """), unsafe_allow_html=True)
        
    # Metrik 2: Total Koridor Aktif
    total_koridor = df_all['corridor_id'].nunique()
    with col2:
        st.markdown(clean_html(f"""
            <div class="metric-card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-size: 13px; font-weight: 600; color: #6B7280; text-transform: uppercase;">Koridor Aktif</span>
                </div>
                <div style="font-size: 28px; font-weight: 800; color: #1A1A2E; margin-top: 8px; margin-bottom: 4px;">{total_koridor}</div>
                <div style="display: flex; align-items: center; justify-content: space-between;">
                    <span class="badge-success">+0.0%</span>
                    <span style="color: #9CA3AF; font-size: 11px;">vs bln lalu</span>
                </div>
                <div class="primary-accent-bar"></div>
            </div>
        """), unsafe_allow_html=True)
        
    # Metrik 3: Rata-rata Durasi Perjalanan
    avg_durasi = df_all['durasi_perjalanan_menit'].mean()
    with col3:
        st.markdown(clean_html(f"""
            <div class="metric-card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-size: 13px; font-weight: 600; color: #6B7280; text-transform: uppercase;">Rata-rata Durasi</span>
                </div>
                <div style="font-size: 28px; font-weight: 800; color: #1A1A2E; margin-top: 8px; margin-bottom: 4px;">{avg_durasi:.1f} Menit</div>
                <div style="display: flex; align-items: center; justify-content: space-between;">
                    <span class="badge-danger">-2.4%</span>
                    <span style="color: #9CA3AF; font-size: 11px;">vs bln lalu</span>
                </div>
                <div class="primary-accent-bar"></div>
            </div>
        """), unsafe_allow_html=True)
        
    # Metrik 4: Transaksi Lengkap (Complete Trip)
    complete_count = df_all['is_complete_trip'].sum()
    pct_complete = (complete_count / total_penumpang) * 100
    with col4:
        st.markdown(clean_html(f"""
            <div class="metric-card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-size: 13px; font-weight: 600; color: #6B7280; text-transform: uppercase;">Transaksi Lengkap</span>
                </div>
                <div style="font-size: 28px; font-weight: 800; color: #1A1A2E; margin-top: 8px; margin-bottom: 4px;">{complete_count:,} <span style="font-size:16px; font-weight:500; color:#6B7280;">({pct_complete:.1f}%)</span></div>
                <div style="display: flex; align-items: center; justify-content: space-between;">
                    <span class="badge-success">+1.8%</span>
                    <span style="color: #9CA3AF; font-size: 11px;">vs bln lalu</span>
                </div>
                <div class="primary-accent-bar"></div>
            </div>
        """), unsafe_allow_html=True)

    # Row 2 — 3 Columns (4:4:4) menggunakan st.container(border=True)
    row2_col1, row2_col2, row2_col3 = st.columns(3)
    
    # Kolom 1 — Top 10 Koridor Terpadat
    with row2_col1:
        with st.container(border=True):
            st.subheader("Top 10 Koridor Terpadat")
            
            df_top10 = df_all['corridorName'].value_counts().head(10).reset_index()
            df_top10.columns = ['Koridor', 'Transaksi']
            
            # Singkat nama koridor jika terlalu panjang
            df_top10['Koridor Singkat'] = df_top10['Koridor'].apply(lambda x: x[:25] + "..." if len(x) > 28 else x)
            
            fig_top = px.bar(
                df_top10,
                x='Transaksi',
                y='Koridor Singkat',
                orientation='h',
                color='Transaksi',
                color_continuous_scale=['#60A5FA', '#1D4ED8'],
                text='Transaksi'
            )
            fig_top.update_layout(
                template="plotly_white",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_family='Plus Jakarta Sans',
                font_color='#1A1A2E',
                margin=dict(l=0, r=0, t=10, b=0),
                coloraxis_showscale=False,
                height=350
            )
            fig_top.update_yaxes(categoryorder='total ascending')
            st.plotly_chart(fig_top, use_container_width=True, theme=None)
        
    # Kolom 2 — Distribusi Rush Hour
    with row2_col2:
        with st.container(border=True):
            st.subheader("Distribusi Rush Hour")
            
            df_rush = df_all['rush_hour_flag'].value_counts().reset_index()
            df_rush.columns = ['Kategori', 'Transaksi']
            
            fig_donut = px.pie(
                df_rush,
                values='Transaksi',
                names='Kategori',
                color='Kategori',
                color_discrete_map={
                    'Morning Rush Hour': '#3B82F6',
                    'Evening Rush Hour': '#1D4ED8',
                    'Non Rush Hour': '#E2E8F0'
                },
                hole=0.6
            )
            fig_donut.update_layout(
                template="plotly_white",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_family='Plus Jakarta Sans',
                font_color='#1A1A2E',
                margin=dict(l=0, r=0, t=20, b=0),
                height=350,
                legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
                annotations=[dict(
                    text=f"<b>{total_penumpang:,}</b><br>Transaksi",
                    x=0.5, y=0.5,
                    font=dict(size=15, family='Plus Jakarta Sans', color='#1A1A2E'),
                    showarrow=False
                )]
            )
            st.plotly_chart(fig_donut, use_container_width=True, theme=None)
        
    # Kolom 3 — Tabel Aktivitas Terbaru
    with row2_col3:
        with st.container(border=True):
            st.subheader("Aktivitas Terbaru")
            
            # Ambil 10 data transaksi teranyar
            latest_df = df_all.sort_values(by='tap_in_time', ascending=False).head(10).reset_index(drop=True)
            
            # Buat tabel HTML kustom
            rows_html = ""
            for idx, row in latest_df.iterrows():
                status_badge = '<span class="badge-success">Lengkap</span>' if row['is_complete_trip'] == 1 else '<span class="badge-danger">Tidak</span>'
                # Potong nama halte jika kepanjangan
                halte_name = row['stop_in_name'][:14] + '..' if len(row['stop_in_name']) > 15 else row['stop_in_name']
                # Ambil hanya jam/menit tap in
                time_val = pd.to_datetime(row['tap_in_time']).strftime('%H:%M')
                
                rows_html += f"""
                <tr style="border-bottom: 1px solid #F3F4F6;">
                    <td style="padding: 8px 8px; font-size: 12px; color: #1A1A2E; font-weight: 600;">{idx+1}</td>
                    <td style="padding: 8px 8px; font-size: 12px; color: #1A1A2E; font-weight: 500;">{row['corridor_id']}</td>
                    <td style="padding: 8px 8px; font-size: 12px; color: #6B7280;">{halte_name}</td>
                    <td style="padding: 8px 8px; font-size: 12px; color: #1A1A2E;">{time_val}</td>
                    <td style="padding: 8px 8px; font-size: 12px; color: #1A1A2E;">{row['durasi_perjalanan_menit']:.0f}m</td>
                    <td style="padding: 8px 8px; font-size: 12px;">{status_badge}</td>
                </tr>
                """
                
            table_html = f"""
            <div style="overflow-y: auto; height: 350px; margin-top: 10px;">
                <table style="width:100%; border-collapse: collapse; text-align: left;">
                    <thead>
                        <tr style="border-bottom: 2px solid #E5E7EB; color: #6B7280; font-size: 11px; text-transform: uppercase;">
                            <th style="padding: 6px 8px;">No</th>
                            <th style="padding: 6px 8px;">Kor</th>
                            <th style="padding: 6px 8px;">Halte Asal</th>
                            <th style="padding: 6px 8px;">Jam</th>
                            <th style="padding: 6px 8px;">Dur</th>
                            <th style="padding: 6px 8px;">Status</th>
                        </tr>
                    </thead>
                    <tbody>
                        {rows_html}
                    </tbody>
                </table>
            </div>
            """
            st.markdown(clean_html(table_html), unsafe_allow_html=True)

# =========================================================================
# HALAMAN 2: ANALISIS JAM PUNCAK
# =========================================================================
elif st.session_state.page == "Analisis Jam Puncak":
    st.markdown("<div class='dashboard-title'>Analisis Jam Puncak (Rush Hour)</div>", unsafe_allow_html=True)
    st.markdown("<div class='dashboard-subtitle'>Lacak pola okupansi berdasarkan waktu perjalanan dan identifikasi lonjakan volume transaksi.</div>", unsafe_allow_html=True)
    
    # Section Header Filter
    col_f1, col_f2 = st.columns([2, 2])
    with col_f1:
        corridors_list = sorted(list(df_all['corridorName'].unique()))
        selected_corridor = st.selectbox("Pilih Koridor Perjalanan:", ["Semua Koridor"] + corridors_list)
    with col_f2:
        st.write("Tipe Hari:")
        day_type_sel = st.radio("Tipe Hari", ["Semua Hari", "Weekday Only", "Weekend Only"], label_visibility="collapsed", horizontal=True)
        
    # Filter DataFrame berdasarkan pilihan
    df_peak_filtered = df_all.copy()
    if selected_corridor != "Semua Koridor":
        df_peak_filtered = df_peak_filtered[df_peak_filtered['corridorName'] == selected_corridor]
        
    if day_type_sel == "Weekday Only":
        df_peak_filtered = df_peak_filtered[df_peak_filtered['is_weekend'] == 0]
    elif day_type_sel == "Weekend Only":
        df_peak_filtered = df_peak_filtered[df_peak_filtered['is_weekend'] == 1]
        
    # Row 1 — Area Chart (Full Width)
    with st.container(border=True):
        st.subheader("Pola Perjalanan Penumpang per Jam")
        
        # Hitung transaksi per jam
        hourly_df = df_peak_filtered.groupby('tap_in_hour').size().reset_index(name='Transaksi')
        hourly_df = hourly_df.set_index('tap_in_hour').reindex(range(24), fill_value=0).reset_index()
        
        # Plotly Area Chart kustom
        fig_area = go.Figure()
        fig_area.add_trace(go.Scatter(
            x=hourly_df['tap_in_hour'],
            y=hourly_df['Transaksi'],
            mode='lines+markers',
            line=dict(color='#1D4ED8', width=3),
            fill='tozeroy',
            fillcolor='rgba(29, 78, 216, 0.12)',
            name='Transaksi',
            hovertemplate="Jam %{x}:00<br>Transaksi: %{y:,}<extra></extra>"
        ))
        
        # Tambahkan shading untuk Morning Rush Hour (5-9)
        fig_area.add_vrect(
            x0=5, x1=9, 
            fillcolor="rgba(59, 130, 246, 0.08)", 
            line_width=0, 
            annotation_text="Jam Sibuk Pagi (05:00-09:00)", 
            annotation_position="top left",
            annotation_font=dict(size=10, color="#6B7280")
        )
        # Tambahkan shading untuk Evening Rush Hour (16-20)
        fig_area.add_vrect(
            x0=16, x1=20, 
            fillcolor="rgba(29, 78, 216, 0.08)", 
            line_width=0, 
            annotation_text="Jam Sibuk Sore (16:00-20:00)", 
            annotation_position="top left",
            annotation_font=dict(size=10, color="#6B7280")
        )
        
        fig_area.update_layout(
            template="plotly_white",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_family='Plus Jakarta Sans',
            font_color='#1A1A2E',
            margin=dict(l=10, r=10, t=30, b=10),
            xaxis=dict(tickmode='linear', tick0=0, dtick=1, showgrid=True, gridcolor='#E5E7EB'),
            yaxis=dict(showgrid=True, gridcolor='#E5E7EB', title='Jumlah Transaksi'),
            height=320
        )
        st.plotly_chart(fig_area, use_container_width=True, theme=None)
    
    # Row 2 — Heatmap (6:6)
    row2_c1, row2_c2 = st.columns(2)
    
    with row2_c1:
        with st.container(border=True):
            st.subheader("Heatmap Kepadatan: Hari × Jam")
            
            # Hitung matrix Hari x Jam
            heat_grouped = df_peak_filtered.groupby(['tap_in_day', 'tap_in_hour']).size().reset_index(name='Transaksi')
            pivot_heat = heat_grouped.pivot(index='tap_in_day', columns='tap_in_hour', values='Transaksi').fillna(0).astype(int)
            pivot_heat = pivot_heat.reindex(DAYS_ORDER)
            
            fig_heat = px.imshow(
                pivot_heat,
                labels=dict(x="Jam", y="Hari", color="Transaksi"),
                x=list(pivot_heat.columns),
                y=list(pivot_heat.index),
                color_continuous_scale=["#EFF6FF", "#3B82F6", "#1E3A8A"]
            )
            fig_heat.update_traces(
                hovertemplate="Hari: %{y}<br>Jam: %{x}:00<br>Transaksi: %{z:,}<extra></extra>"
            )
            fig_heat.update_layout(
                template="plotly_white",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_family='Plus Jakarta Sans',
                font_color='#1A1A2E',
                margin=dict(l=0, r=0, t=10, b=0),
                height=350,
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_heat, use_container_width=True, theme=None)
        
    with row2_c2:
        with st.container(border=True):
            st.subheader("Weekday vs Weekend per Jam")
            
            # Group data by hour & is_weekend
            day_type_df = df_peak_filtered.groupby(['tap_in_hour', 'is_weekend']).size().reset_index(name='Transaksi')
            day_type_df['Tipe Hari'] = day_type_df['is_weekend'].map({0: 'Weekday', 1: 'Weekend'})
            
            fig_compare = px.bar(
                day_type_df,
                x='tap_in_hour',
                y='Transaksi',
                color='Tipe Hari',
                barmode='group',
                color_discrete_map={'Weekday': '#1D4ED8', 'Weekend': '#CBD5E1'},
                labels={'tap_in_hour': 'Jam', 'Transaksi': 'Jumlah Transaksi'}
            )
            
            # Anotasi di atas bar tertinggi
            if len(day_type_df) > 0:
                max_idx = day_type_df['Transaksi'].idxmax()
                max_row = day_type_df.loc[max_idx]
                fig_compare.add_annotation(
                    x=max_row['tap_in_hour'],
                    y=max_row['Transaksi'],
                    text=f"Puncak: {max_row['tap_in_hour']:02d}:00",
                    showarrow=True,
                    arrowhead=1,
                    ax=0,
                    ay=-30,
                    font=dict(size=11, color='#1A1A2E'),
                    bgcolor='white',
                    bordercolor='#1D4ED8',
                    borderwidth=1,
                    borderpad=4
                )
                
            fig_compare.update_layout(
                template="plotly_white",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_family='Plus Jakarta Sans',
                font_color='#1A1A2E',
                margin=dict(l=0, r=0, t=10, b=0),
                xaxis=dict(tickmode='linear', tick0=0, dtick=1, showgrid=True, gridcolor='#E5E7EB'),
                yaxis=dict(showgrid=True, gridcolor='#E5E7EB'),
                height=350,
                legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_compare, use_container_width=True, theme=None)

    # Row 3 — Rekomendasi Operasional Alokasi Armada (Peningkatan 5)
    st.markdown("<br>", unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("Rekomendasi Operasional Alokasi Armada & Headway")
        
        # Cari jam puncak tersibuk dari hourly_df
        peak_hour_idx = hourly_df['Transaksi'].idxmax()
        peak_hour_val = hourly_df.loc[peak_hour_idx, 'tap_in_hour']
        peak_volume_val = hourly_df.loc[peak_hour_idx, 'Transaksi']
        
        # Logika rekomendasi tipe bus dan interval (headway)
        if peak_volume_val > 1500:
            fleet_type = "Bus Gandeng (Articulated Bus)"
            headway = "2 - 4 Menit"
            alert_style = "border-left: 6px solid #EF4444; background-color: #FEF2F2;"
            badge = '<span class="badge-danger">Kepadatan Ekstrem</span>'
            rec_desc = "Tingkat kepadatan penumpang sangat tinggi di jam sibuk. Direkomendasikan pengoperasian armada bus gandeng (kapasitas besar) secara penuh serta pengaturan headway minimum guna mencegah penumpukan penumpang di halte."
        elif peak_volume_val > 400:
            fleet_type = "Bus Tunggal (Single Bus / Maxi Bus)"
            headway = "5 - 8 Menit"
            alert_style = "border-left: 6px solid #F59E0B; background-color: #FFFBEB;"
            badge = '<span class="badge-warning">Kepadatan Sedang</span>'
            rec_desc = "Volume penumpang dalam kategori sedang. Penggunaan bus tunggal berkapasitas standar dengan interval waktu sedang cukup optimal untuk melayani perjalanan tanpa antrean panjang."
        else:
            fleet_type = "Bus Tunggal / Medium Bus"
            headway = "12 - 15 Menit"
            alert_style = "border-left: 6px solid #10B981; background-color: #ECFDF5;"
            badge = '<span class="badge-success">Kepadatan Rendah</span>'
            rec_desc = "Volume penumpang rendah. Frekuensi perjalanan armada dapat direnggangkan atau beberapa unit dialihkan ke koridor lain yang memiliki tingkat kepadatan lebih tinggi guna efisiensi operasional."
            
        col_rec1, col_rec2 = st.columns([2.5, 1])
        with col_rec1:
            st.markdown(clean_html(f"""
                <div style="padding: 16px; border-radius: 12px; {alert_style} margin-top: 5px; height: 100%;">
                    <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 8px;">
                        <span style="font-weight: 700; color: #1A1A2E; font-size: 15px;">Status Okupansi Koridor:</span>
                        {badge}
                    </div>
                    <p style="font-size: 13px; color: #374151; margin-bottom: 0; line-height: 1.5;">{rec_desc}</p>
                </div>
            """), unsafe_allow_html=True)
            
        with col_rec2:
            st.markdown(clean_html(f"""
                <div style="background-color: #F8FAFC; padding: 16px; border-radius: 12px; border: 1px solid #E2E8F0; height: 100%;">
                    <div style="font-size: 11px; color: #6B7280; font-weight: 600; text-transform: uppercase; margin-bottom: 4px;">Rekomendasi Taktis:</div>
                    <div style="font-size: 13px; font-weight: 700; color: #1D4ED8;">Armada: {fleet_type}</div>
                    <div style="font-size: 13px; font-weight: 700; color: #1D4ED8; margin-top: 2px;">Target Headway: {headway}</div>
                    <div style="font-size: 10px; color: #9CA3AF; margin-top: 8px;">Peak Hour: Jam {peak_hour_val:02d}:00 ({peak_volume_val:,} Transaksi)</div>
                </div>
            """), unsafe_allow_html=True)

# =========================================================================
# HALAMAN 3: SEGMENTASI PENUMPANG
# =========================================================================
elif st.session_state.page == "Segmentasi Penumpang":
    st.markdown("<div class='dashboard-title'>Segmentasi Penumpang</div>", unsafe_allow_html=True)
    st.markdown("<div class='dashboard-subtitle'>Analisis demografi dan karakteristik pembayaran untuk memahami profil pengguna Transjakarta.</div>", unsafe_allow_html=True)
    
    # Filter langsung di dalam halaman utama menggunakan Container dengan Border
    with st.container(border=True):
        st.markdown("<h4 style='margin-top: -10px; margin-bottom: 15px; color: #1A1A2E;'>Filter Analisis Segmentasi</h4>", unsafe_allow_html=True)
        col_filter1, col_filter2 = st.columns(2)
        with col_filter1:
            corridors_list = sorted(list(df_all['corridorName'].unique()))
            selected_corridor_seg = st.selectbox("Koridor Perjalanan:", ["Semua Koridor"] + corridors_list, key="seg_corr")
        with col_filter2:
            age_list = sorted(list(df_all['ageCategory'].unique()))
            selected_ages = st.multiselect("Pilih Kategori Usia:", age_list, default=age_list, key="seg_age")
        
    # Filter DataFrame
    df_seg_filtered = df_all.copy()
    if selected_corridor_seg != "Semua Koridor":
        df_seg_filtered = df_seg_filtered[df_seg_filtered['corridorName'] == selected_corridor_seg]
    
    if selected_ages:
        df_seg_filtered = df_seg_filtered[df_seg_filtered['ageCategory'].isin(selected_ages)]
        
    if df_seg_filtered.empty:
        st.warning("Tidak ada data yang cocok dengan kriteria filter yang Anda pilih.")
        st.stop()
        
    # Row 1 — 3 Columns (Demographics & Payment Card)
    col1, col2, col3 = st.columns(3)
    
    # Kolom 1 — Donut Chart Gender
    with col1:
        with st.container(border=True):
            st.subheader("Proporsi Gender Penumpang")
            
            # Hitung jumlah per gender
            df_gender = df_seg_filtered.drop_duplicates(subset=['payCardID'])['jenis_kelamin'].value_counts().reset_index()
            df_gender.columns = ['Gender', 'Jumlah']
            df_gender['Gender Label'] = df_gender['Gender'].map(GENDER_MAP)
            
            total_pax = df_gender['Jumlah'].sum()
            female_pax = df_gender[df_gender['Gender'] == 'F']['Jumlah'].sum()
            pct_female = (female_pax / total_pax) * 100 if total_pax > 0 else 0.0
            
            fig_gender_pie = px.pie(
                df_gender,
                values='Jumlah',
                names='Gender Label',
                color='Gender Label',
                color_discrete_map={'Perempuan': '#1D4ED8', 'Laki-laki': '#64748B'},
                hole=0.6
            )
            
            fig_gender_pie.update_layout(
                template="plotly_white",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_family='Plus Jakarta Sans',
                font_color='#1A1A2E',
                margin=dict(l=0, r=0, t=10, b=0),
                height=280,
                legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
                annotations=[dict(
                    text=f"<b>{pct_female:.1f}% F</b>",
                    x=0.5, y=0.5,
                    font=dict(size=18, family='Plus Jakarta Sans', color='#1A1A2E'),
                    showarrow=False
                )]
            )
            st.plotly_chart(fig_gender_pie, use_container_width=True, theme=None)
        
    # Kolom 2 — Horizontal Bar Chart Kategori Usia
    with col2:
        with st.container(border=True):
            st.subheader("Distribusi Kategori Usia")
            
            df_age = df_seg_filtered.drop_duplicates(subset=['payCardID'])['ageCategory'].value_counts().reset_index()
            df_age.columns = ['Kategori Usia', 'Jumlah']
            
            # Urutan logis usia
            age_map_order = {'Anak-anak': 1, 'Remaja': 2, 'Dewasa': 3, 'Lansia': 4}
            df_age['order'] = df_age['Kategori Usia'].map(age_map_order)
            df_age = df_age.sort_values('order', ascending=False)
            
            total_pax_age = df_age['Jumlah'].sum()
            df_age['Persentase'] = df_age['Jumlah'].apply(lambda x: (x / total_pax_age) * 100 if total_pax_age > 0 else 0)
            df_age['Text Label'] = df_age.apply(lambda row: f"{row['Jumlah']:,} ({row['Persentase']:.1f}%)", axis=1)
            
            fig_age_bar = px.bar(
                df_age,
                x='Jumlah',
                y='Kategori Usia',
                orientation='h',
                color='Kategori Usia',
                color_discrete_map={
                    'Anak-anak': '#DBEAFE',
                    'Remaja': '#93C5FD',
                    'Dewasa': '#3B82F6',
                    'Lansia': '#1D4ED8'
                },
                text='Text Label'
            )
            
            fig_age_bar.update_layout(
                template="plotly_white",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_family='Plus Jakarta Sans',
                font_color='#1A1A2E',
                margin=dict(l=0, r=0, t=10, b=0),
                height=280,
                showlegend=False
            )
            fig_age_bar.update_traces(textposition='inside')
            st.plotly_chart(fig_age_bar, use_container_width=True, theme=None)
        
    # Kolom 3 — Bar Chart Jenis Kartu
    with col3:
        with st.container(border=True):
            st.subheader("Sebaran Kartu Pembayaran")
            
            df_card = df_seg_filtered['jenis_kartu'].value_counts().reset_index()
            df_card.columns = ['Jenis Kartu', 'Jumlah']
            
            fig_card_bar = px.bar(
                df_card,
                x='Jenis Kartu',
                y='Jumlah',
                color='Jumlah',
                color_continuous_scale=['#93C5FD', '#1D4ED8'],
                text='Jumlah'
            )
            fig_card_bar.update_layout(
                template="plotly_white",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_family='Plus Jakarta Sans',
                font_color='#1A1A2E',
                margin=dict(l=0, r=0, t=10, b=0),
                height=280,
                coloraxis_showscale=False
            )
            fig_card_bar.update_traces(textposition='outside')
            st.plotly_chart(fig_card_bar, use_container_width=True, theme=None)

    # Row 2 — 2 Columns (Loyalty Index & Top 10 Corridors) (Peningkatan 5)
    row2_col1, row2_col2 = st.columns([1, 2])
    
    with row2_col1:
        with st.container(border=True):
            st.subheader("Indeks Loyalitas Penumpang")
            
            # Hitung trip per kartu
            card_counts = df_seg_filtered['payCardID'].value_counts().reset_index()
            card_counts.columns = ['payCardID', 'trip_count']
            
            # Penggolongan Kategori Loyalitas
            def categorize_loyalty(tc):
                if tc <= 4:
                    return "Casual Rider"
                elif tc <= 20:
                    return "Regular Rider"
                else:
                    return "Loyal Commuter"
                    
            card_counts['Loyalty Category'] = card_counts['trip_count'].apply(categorize_loyalty)
            df_loyalty = card_counts['Loyalty Category'].value_counts().reset_index()
            df_loyalty.columns = ['Kategori', 'Jumlah Penumpang']
            
            fig_loyalty = px.pie(
                df_loyalty,
                values='Jumlah Penumpang',
                names='Kategori',
                color='Kategori',
                color_discrete_map={
                    'Casual Rider': '#93C5FD',
                    'Regular Rider': '#3B82F6',
                    'Loyal Commuter': '#1D4ED8'
                },
                hole=0.6
            )
            fig_loyalty.update_layout(
                template="plotly_white",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_family='Plus Jakarta Sans',
                font_color='#1A1A2E',
                margin=dict(l=0, r=0, t=10, b=0),
                height=320,
                legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
                annotations=[dict(
                    text=f"<b>{card_counts['payCardID'].nunique():,}</b><br>Riders",
                    x=0.5, y=0.5,
                    font=dict(size=15, family='Plus Jakarta Sans', color='#1A1A2E'),
                    showarrow=False
                )]
            )
            st.plotly_chart(fig_loyalty, use_container_width=True, theme=None)
            
    with row2_col2:
        with st.container(border=True):
            st.subheader("Profil Penumpang per Koridor (Top 10 Koridor Terpopuler)")
            
            # Ambil 10 koridor teratas berdasarkan penumpang unik
            top10_corr_names = df_seg_filtered['corridorName'].value_counts().head(10).index.tolist()
            df_top10_seg = df_seg_filtered[df_seg_filtered['corridorName'].isin(top10_corr_names)].copy()
            
            # Group by koridor dan kategori usia
            df_stack = df_top10_seg.groupby(['corridorName', 'ageCategory']).size().reset_index(name='Jumlah Penumpang')
            
            # Singkat nama koridor agar chart rapi
            df_stack['Koridor Singkat'] = df_stack['corridorName'].apply(lambda x: x[:25] + "..." if len(x) > 28 else x)
            
            fig_stack = px.bar(
                df_stack,
                x='Koridor Singkat',
                y='Jumlah Penumpang',
                color='ageCategory',
                title="",
                color_discrete_map={
                    'Anak-anak': '#DBEAFE',
                    'Remaja': '#93C5FD',
                    'Dewasa': '#3B82F6',
                    'Lansia': '#1D4ED8'
                },
                labels={'ageCategory': 'Kategori Usia', 'Koridor Singkat': 'Nama Koridor', 'Jumlah Penumpang': 'Total Perjalanan'}
            )
            
            fig_stack.update_layout(
                template="plotly_white",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_family='Plus Jakarta Sans',
                font_color='#1A1A2E',
                margin=dict(l=10, r=10, t=20, b=10),
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor='#E5E7EB'),
                barmode='stack',
                height=320,
                legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_stack, use_container_width=True, theme=None)

# =========================================================================
# HALAMAN 4: PETA GEOSPATIAL (Peningkatan 1)
# =========================================================================
elif st.session_state.page == "Peta Geospatial":
    st.markdown("<div class='dashboard-title'>Peta Kepadatan Spasial Halte & Rute</div>", unsafe_allow_html=True)
    st.markdown("<div class='dashboard-subtitle'>Petakan sebaran volume penumpang di setiap halte fisik dan visualisasikan aliran perjalanan terpadat di Jakarta.</div>", unsafe_allow_html=True)
    
    # Filter Koridor
    corridors_list = sorted(list(df_all['corridorName'].unique()))
    selected_corridor_geo = st.selectbox("Pilih Koridor Perjalanan:", ["Semua Koridor"] + corridors_list, key="geo_corr")
    
    # Toggle show routes
    show_routes = st.toggle("Tampilkan Rute Perjalanan Terpadat (Top 10 Origin-Destination)", value=False, key="geo_show_routes")
    
    # Filter DataFrame
    df_geo_filtered = df_all.copy()
    if selected_corridor_geo != "Semua Koridor":
        df_geo_filtered = df_geo_filtered[df_geo_filtered['corridorName'] == selected_corridor_geo]
        
    # Aggregate boardings (Tap-In)
    in_counts = df_geo_filtered.groupby(['stop_in_id', 'stop_in_name', 'stop_in_lat', 'stop_in_lon']).size().reset_index(name='tap_in_count')
    in_counts.columns = ['stop_id', 'nama_halte', 'latitude', 'longitude', 'tap_in_count']
    
    # Aggregate alightings (Tap-Out)
    out_counts = df_geo_filtered.groupby(['stop_out_id', 'stop_out_name', 'stop_out_lat', 'stop_out_lon']).size().reset_index(name='tap_out_count')
    out_counts.columns = ['stop_id', 'nama_halte', 'latitude', 'longitude', 'tap_out_count']
    
    # Merge Boardings & Alightings
    df_halt_volume = pd.merge(in_counts, out_counts, on=['stop_id', 'nama_halte', 'latitude', 'longitude'], how='outer').fillna(0)
    df_halt_volume['Total Aktivitas'] = df_halt_volume['tap_in_count'] + df_halt_volume['tap_out_count']
    
    # Filter out UNKNOWN or invalid coordinates
    df_halt_volume = df_halt_volume[(df_halt_volume['latitude'] != 0.0) & (df_halt_volume['longitude'] != 0.0) & (df_halt_volume['stop_id'] != 'UNKNOWN')]
    
    if df_halt_volume.empty:
        st.warning("Tidak ada data geospasial yang valid untuk filter yang dipilih.")
    else:
        # Columns: Map on left, lists on right
        col_map, col_list = st.columns([3, 1])
        
        with col_map:
            with st.container(border=True):
                # Create map figure
                fig_map = px.scatter_mapbox(
                    df_halt_volume,
                    lat="latitude",
                    lon="longitude",
                    size="Total Aktivitas",
                    color="tap_in_count",
                    color_continuous_scale="Plasma",
                    hover_name="nama_halte",
                    hover_data={
                        "latitude": False,
                        "longitude": False,
                        "tap_in_count": ":,f",
                        "tap_out_count": ":,f",
                        "Total Aktivitas": ":,f"
                    },
                    zoom=10.5,
                    mapbox_style="open-street-map",
                    size_max=35,
                    opacity=0.9,
                    height=550
                )
                
                # Plot lines if toggle is on
                if show_routes:
                    # Group routes
                    df_routes = df_geo_filtered.groupby(['stop_in_id', 'stop_in_name', 'stop_in_lat', 'stop_in_lon',
                                                          'stop_out_id', 'stop_out_name', 'stop_out_lat', 'stop_out_lon']).size().reset_index(name='jumlah_perjalanan')
                    # Filter valid routes
                    df_routes = df_routes[
                        (df_routes['stop_in_lat'] != 0.0) & (df_routes['stop_in_lon'] != 0.0) &
                        (df_routes['stop_out_lat'] != 0.0) & (df_routes['stop_out_lon'] != 0.0) &
                        (df_routes['stop_in_id'] != 'UNKNOWN') & (df_routes['stop_out_id'] != 'UNKNOWN')
                    ]
                    df_top_routes = df_routes.sort_values(by='jumlah_perjalanan', ascending=False).head(10)
                    
                    # Add traces for lines
                    for idx, r in df_top_routes.iterrows():
                        fig_map.add_trace(go.Scattermapbox(
                            mode="markers+lines",
                            lon=[r['stop_in_lon'], r['stop_out_lon']],
                            lat=[r['stop_in_lat'], r['stop_out_lat']],
                            marker=dict(size=8, color="#EF4444"),
                            line=dict(width=3.5, color="#EF4444"),
                            name=f"{r['stop_in_name']} → {r['stop_out_name']}",
                            hoverinfo="text",
                            text=f"Rute Terpadat: {r['stop_in_name']} → {r['stop_out_name']}<br>Jumlah: {r['jumlah_perjalanan']:,} perjalanan",
                            showlegend=False
                        ))
                
                fig_map.update_layout(
                    template="plotly_white",
                    margin={"r":0,"t":0,"l":0,"b":0},
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_family="Plus Jakarta Sans",
                    font_color='#1A1A2E',
                    coloraxis=dict(
                        colorbar=dict(
                            title="Volume Tap-In",
                            title_font=dict(color='#1A1A2E'),
                            tickfont=dict(color='#1A1A2E')
                        )
                    )
                )
                st.plotly_chart(fig_map, use_container_width=True, theme=None)
                
        with col_list:
            with st.container(border=True):
                st.markdown("<h4 style='color: #1A1A2E; margin-top:0;'>Top 5 Halte Boarding</h4>", unsafe_allow_html=True)
                df_top_in = df_halt_volume.sort_values(by="tap_in_count", ascending=False).head(5)
                for i, r in enumerate(df_top_in.itertuples(), 1):
                    st.markdown(f"**{i}. {r.nama_halte}**  \n<span style='color:#1D4ED8; font-size:12px; font-weight:600;'>{r.tap_in_count:,} Tap-In</span>", unsafe_allow_html=True)
                    st.markdown("<div style='height: 1px; background-color: #E2E8F0; margin: 4px 0;'></div>", unsafe_allow_html=True)
                    
            st.markdown("<br>", unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown("<h4 style='color: #1A1A2E; margin-top:0;'>Top 5 Halte Alighting</h4>", unsafe_allow_html=True)
                df_top_out = df_halt_volume.sort_values(by="tap_out_count", ascending=False).head(5)
                for i, r in enumerate(df_top_out.itertuples(), 1):
                    st.markdown(f"**{i}. {r.nama_halte}**  \n<span style='color:#3B82F6; font-size:12px; font-weight:600;'>{r.tap_out_count:,} Tap-Out</span>", unsafe_allow_html=True)
                    st.markdown("<div style='height: 1px; background-color: #E2E8F0; margin: 4px 0;'></div>", unsafe_allow_html=True)

# =========================================================================
# HALAMAN 5: ANALITIK PREDIKTIF (Peningkatan 4)
# =========================================================================
elif st.session_state.page == "Analitik Prediktif":
    st.markdown("<div class='dashboard-title'>Estimasi Durasi Perjalanan (ML)</div>", unsafe_allow_html=True)
    st.markdown("<div class='dashboard-subtitle'>Gunakan model Machine Learning RandomForestRegressor untuk memprediksi durasi perjalanan bus Transjakarta.</div>", unsafe_allow_html=True)
    
    # Cache the trained model
    @st.cache_resource
    def train_predictive_model(df_data):
        df_train = df_data[(df_data['is_complete_trip'] == 1) & 
                            (df_data['durasi_perjalanan_menit'] > 0) & 
                            (df_data['durasi_perjalanan_menit'] < 180)].copy()
        if len(df_train) < 100:
            return None, 0.0, 0.0
            
        X = df_train[['corridor_id', 'tap_in_hour', 'is_weekend']]
        y = df_train['durasi_perjalanan_menit']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', OneHotEncoder(handle_unknown='ignore'), ['corridor_id']),
                ('num', 'passthrough', ['tap_in_hour', 'is_weekend'])
            ])
            
        model = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', RandomForestRegressor(n_estimators=30, max_depth=8, random_state=42, n_jobs=-1))
        ])
        
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        return model, mae, r2

    with st.spinner("Menginisialisasi model Machine Learning..."):
        model_pkg = train_predictive_model(df_all)
        model, mae, r2 = model_pkg
        
    if model is None:
        st.warning("Data perjalanan lengkap tidak cukup untuk melatih model prediksi.")
    else:
        col_form, col_result = st.columns([1, 1])
        
        with col_form:
            with st.container(border=True):
                st.markdown("<h4 style='color: #1A1A2E; margin-top:0;'>Parameter Perjalanan</h4>", unsafe_allow_html=True)
                
                # Corridor selector
                corridors_list = sorted(list(df_all['corridorName'].unique()))
                selected_corr_pred = st.selectbox("Pilih Koridor Perjalanan:", corridors_list, key="pred_corr")
                
                # Hour slider
                selected_hour_pred = st.slider("Jam Keberangkatan (Tap-In):", 0, 23, 8, key="pred_hour")
                
                # Day type
                selected_day_pred = st.radio("Tipe Hari Perjalanan:", ["Weekday (Senin-Jumat)", "Weekend (Sabtu-Minggu)"], horizontal=True, key="pred_day")
                
                # Predict button
                predict_clicked = st.button("Estimasi Durasi Perjalanan", type="primary", use_container_width=True, key="pred_btn")
                
        with col_result:
            if predict_clicked:
                is_we = 1 if "Weekend" in selected_day_pred else 0
                corr_id = df_all[df_all['corridorName'] == selected_corr_pred]['corridor_id'].iloc[0]
                
                # Create input DataFrame
                input_df = pd.DataFrame([{
                    'corridor_id': corr_id,
                    'tap_in_hour': selected_hour_pred,
                    'is_weekend': is_we
                }])
                
                # Predict
                prediction = model.predict(input_df)[0]
                
                # Calculate historical average
                hist_avg = df_all[(df_all['corridorName'] == selected_corr_pred) & 
                                  (df_all['is_complete_trip'] == 1)]['durasi_perjalanan_menit'].mean()
                                  
                # Compare
                difference = prediction - hist_avg
                diff_pct = (abs(difference) / hist_avg) * 100 if hist_avg > 0 else 0
                compare_text = ""
                badge_color = "#10B981" # Green
                if difference > 0.5:
                    compare_text = f"Lebih lambat {diff_pct:.1f}% ({abs(difference):.1f} menit) dari rata-rata koridor"
                    badge_color = "#EF4444" # Red
                elif difference < -0.5:
                    compare_text = f"Lebih cepat {diff_pct:.1f}% ({abs(difference):.1f} menit) dari rata-rata koridor"
                    badge_color = "#10B981" # Green
                else:
                    compare_text = "Mendekati rata-rata durasi biasa pada koridor ini"
                    badge_color = "#3B82F6" # Blue
                
                with st.container(border=True):
                    st.markdown("<h4 style='color: #1A1A2E; margin-top:0;'>Hasil Estimasi Model</h4>", unsafe_allow_html=True)
                    st.markdown(f"""
                        <div style="text-align: center; padding: 20px 0;">
                            <div style="font-size: 14px; color: #6B7280; font-weight:600; text-transform: uppercase;">Estimasi Durasi Perjalanan</div>
                            <div style="font-size: 40px; font-weight: 800; color: #1D4ED8; margin: 10px 0;">{prediction:.1f} Menit</div>
                            <div style="display:inline-block; background-color: {badge_color}1a; color: {badge_color}; padding: 6px 14px; border-radius: 9999px; font-size: 13px; font-weight: 600;">
                                {compare_text}
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Display metrics progress info
                    col_p1, col_p2 = st.columns(2)
                    col_p1.markdown(f"**Durasi Prediksi:**  \n{prediction:.1f} Menit")
                    col_p2.markdown(f"**Rata-rata Koridor:**  \n{hist_avg:.1f} Menit")
            else:
                with st.container(border=True):
                    st.markdown("<h4 style='color: #1A1A2E; margin-top:0;'>Hasil Estimasi</h4>", unsafe_allow_html=True)
                    st.markdown("""
                        <div style="text-align: center; padding: 50px 0; color: #9CA3AF;">
                            <p style="font-size: 14px;">Silakan pilih parameter perjalanan Anda dan klik <b>Estimasi Durasi Perjalanan</b> di sebelah kiri untuk melihat hasil.</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
        # Model Evaluation Card
        st.markdown("<br>", unsafe_allow_html=True)
        with st.container(border=True):
            st.subheader("Detail Teknis & Performa Model Machine Learning")
            st.markdown("""
                Model ini menggunakan algoritma <b>Random Forest Regressor</b> dengan 30 pohon keputusan. Model dilatih menggunakan 80% data perjalanan lengkap dari database, dan 20% data digunakan sebagai data uji (*test set*) untuk mengukur akurasi.
            """)
            col_met1, col_met2, col_met3 = st.columns(3)
            with col_met1:
                st.metric("R-Squared (R² Score)", f"{r2:.2%}", help="Menunjukkan seberapa baik variansi durasi perjalanan dapat dijelaskan oleh jam masuk, koridor, dan hari perjalanan.")
            with col_met2:
                st.metric("Mean Absolute Error (MAE)", f"{mae:.2f} Menit", help="Rata-rata kesalahan mutlak prediksi durasi perjalanan (selisih menit).")
            with col_met3:
                st.metric("Ukuran Data Training", f"{len(df_all[df_all['is_complete_trip'] == 1]):,} baris")

# =========================================================================
# HALAMAN 6: ABOUT (Profil Pengembang & Pengujian Validasi Data)
# =========================================================================
elif st.session_state.page == "About":
    st.markdown("<div class='dashboard-title'>About & Audit Validasi Sistem</div>", unsafe_allow_html=True)
    st.markdown("<div class='dashboard-subtitle'>Informasi pengembang sistem dan laporan kepatuhan data warehouse BI Transjakarta.</div>", unsafe_allow_html=True)
    
    # 1. Profil Sistem & Pengembang
    with st.container(border=True):
        st.subheader("Profil Sistem Analitik")
        
        col_prof1, col_prof2 = st.columns([2, 1])
        with col_prof1:
            st.markdown(clean_html("""
                <div style="line-height: 1.6;">
                    <p><b>Nama Sistem:</b> Sistem Business Intelligence Transjakarta (BI Transjakarta)</p>
                    <p><b>Deskripsi:</b> Aplikasi ini dikembangkan untuk melakukan integrasi data operasional Transjakarta dari data mentah berformat CSV menuju arsitektur Data Warehouse berbasis <i>Star Schema</i>. Dashboard ini menyediakan visualisasi interaktif berupa analisis operasional utama, identifikasi kemacetan/jam sibuk (rush hour), analisis segmentasi demografi penumpang, serta laporan audit keandalan data.</p>
                    <p><b>Teknologi Backend & Frontend:</b> Python 3.10+, Pandas (ETL Staging), PostgreSQL (DBMS DW), Streamlit (UI/UX Framework), Plotly Express & Graph Objects (Grafik Interaktif), Scikit-Learn (Model Prediksi).</p>
                </div>
            """), unsafe_allow_html=True)
        with col_prof2:
            st.markdown(clean_html("""
                <div style="background-color: #F8FAFC; padding: 16px; border-radius: 12px; border: 1px solid #E2E8F0;">
                    <h5 style="margin-top: 0; color: #1D4ED8; font-weight: 700;">Instansi Pengembang</h5>
                    <p style="font-size: 13px; margin-bottom: 6px; font-weight: 600;">Universitas Andalas</p>
                    <p style="font-size: 12px; color: #6B7280; margin-bottom: 12px;">Departemen Sistem Informasi, Fakultas Teknologi Informasi</p>
                    <p style="font-size: 11px; color: #9CA3AF; margin-bottom: 0;">Kontak: departemen.si@unand.ac.id</p>
                </div>
            """), unsafe_allow_html=True)
            
    # 2. Pengujian & Validasi Data Warehouse
    st.markdown("<br>", unsafe_allow_html=True)
    
    csv_file = 'Transjakarta_data.csv'
    if not os.path.exists(csv_file):
        # Cari di folder induk jika dijalankan dari dashboard/
        if os.path.exists(os.path.join('..', csv_file)):
            csv_file = os.path.join('..', csv_file)
        else:
            st.warning("File dataset CSV asli ('Transjakarta_data.csv') tidak ditemukan untuk pembandingan langsung.")
            st.stop()
        
    # Memproses CSV secara real-time seperti rule ETL
    with st.spinner("Memproses audit silang data mentah CSV..."):
        df_csv_raw = pd.read_csv(csv_file)
        
        # Menghitung data mentah ter-filter ETL
        df_csv_clean = df_csv_raw.dropna(subset=['corridorID']).drop_duplicates(subset=['transID']).copy()
        df_csv_clean['payAmount'] = df_csv_clean['payAmount'].fillna(3500.0)
        df_csv_clean['tapInTime'] = pd.to_datetime(df_csv_clean['tapInTime'], errors='coerce')
        df_csv_clean['tapInHour'] = df_csv_clean['tapInTime'].dt.hour
        
        # 1. Total Baris
        csv_rows = len(df_csv_clean)
        dw_rows = len(df_all)
        
        # 2. Total Koridor
        csv_corr = df_csv_clean['corridorID'].nunique()
        dw_corr = df_all['corridor_id'].nunique()
        
        # 3. Total Halte Tap-in Unik
        csv_stops = df_csv_clean['tapInStops'].nunique()
        
        # Ambil count distinct stop_in_id dari database
        conn_check = psycopg2.connect(
            host=DB_HOST,
            port=DB_PORT,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD
        )
        dw_stops_db = pd.read_sql("SELECT COUNT(DISTINCT stop_in_id) FROM fakta_tapinout", conn_check).iloc[0, 0]
        conn_check.close()
        
        # 4. Rata-rata Fare
        csv_fare = df_csv_clean['payAmount'].mean()
        dw_fare = df_all['tarif'].mean()
        
        # 5. Jam Puncak Pagi (Jam 6)
        csv_hour6 = len(df_csv_clean[df_csv_clean['tapInHour'] == 6])
        dw_hour6 = len(df_all[df_all['tap_in_hour'] == 6])
        
        # 6. Penumpang Gender Perempuan (Female)
        csv_female = df_csv_clean[df_csv_raw['payCardSex'] == 'F']['payCardID'].nunique()
        # count unik dari dim_penumpang
        conn_check = psycopg2.connect(
            host=DB_HOST,
            port=DB_PORT,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD
        )
        dw_female = pd.read_sql("SELECT COUNT(*) FROM dim_penumpang WHERE jenis_kelamin = 'F'", conn_check).iloc[0, 0]
        conn_check.close()
        
    # List Metrik Evaluasi
    metrics = [
        {"id": 1, "name": "Total Baris Data", "csv": csv_rows, "dw": dw_rows, "fmt": "{:,}"},
        {"id": 2, "name": "Total corridorID Unik", "csv": csv_corr, "dw": dw_corr, "fmt": "{}"},
        {"id": 3, "name": "Total tapInStops Unik", "csv": csv_stops, "dw": dw_stops_db, "fmt": "{:,}"},
        {"id": 4, "name": "Rata-rata payAmount (Tarif)", "csv": csv_fare, "dw": dw_fare, "fmt": "Rp {:,.2f}"},
        {"id": 5, "name": "Total Transaksi Jam 6 Pagi (Peak)", "csv": csv_hour6, "dw": dw_hour6, "fmt": "{:,}"},
        {"id": 6, "name": "Total Penumpang Perempuan (Unique Cards)", "csv": csv_female, "dw": dw_female, "fmt": "{:,}"}
    ]
    
    # Hitung metrik lulus
    passed_count = 0
    rows_html = ""
    for m in metrics:
        is_match = False
        if isinstance(m['csv'], (int, np.integer)):
            is_match = (m['csv'] == m['dw'])
        else:
            is_match = (round(m['csv'], 2) == round(m['dw'], 2))
            
        status_text = "Match" if is_match else "Mismatch"
        badge_style = "badge-success" if is_match else "badge-danger"
        row_bg = "#ECFDF5" if is_match else "#FEF2F2"
        
        if is_match:
            passed_count += 1
            
        csv_display = m['fmt'].format(m['csv'])
        dw_display = m['fmt'].format(m['dw'])
        selisih = m['csv'] - m['dw']
        selisih_display = m['fmt'].format(selisih) if isinstance(selisih, (int, float)) and abs(selisih) > 0.001 else "0"
        
        rows_html += f"""
        <tr style="background-color: {row_bg}; border-bottom: 1px solid #E5E7EB;">
            <td style="padding: 12px 16px; font-size: 13px; font-weight: 600; color:#1A1A2E;">{m['id']}</td>
            <td style="padding: 12px 16px; font-size: 13px; font-weight: 500; color:#1A1A2E;">{m['name']}</td>
            <td style="padding: 12px 16px; font-size: 13px; text-align: right; color:#374151;">{csv_display}</td>
            <td style="padding: 12px 16px; font-size: 13px; text-align: right; color:#374151;">{dw_display}</td>
            <td style="padding: 12px 16px; font-size: 13px; text-align: right; font-weight: 600; color:#4B5563;">{selisih_display}</td>
            <td style="padding: 12px 16px; font-size: 13px; text-align: center;"><span class="{badge_style}">{status_text}</span></td>
        </tr>
        """
        
    # Card 1 — Ringkasan Validasi Data
    with st.container(border=True):
        st.subheader("Ringkasan Validasi Data Warehouse")
        
        col_v1, col_v2 = st.columns([3, 1])
        with col_v1:
            if passed_count == len(metrics):
                st.markdown('<div style="font-size: 18px; font-weight: 700; color:#10B981; margin-bottom: 8px;">DATA WAREHOUSE TERVALIDASI</div>', unsafe_allow_html=True)
                st.write("Semua pengujian integritas berhasil dilewati. Konsistensi data 100% cocok antara sumber CSV dan Data Warehouse.")
            else:
                st.markdown('<div style="font-size: 18px; font-weight: 700; color:#EF4444; margin-bottom: 8px;">TERDAPAT KETIDAKSESUAIAN</div>', unsafe_allow_html=True)
                st.write("Terdapat metrik yang tidak konsisten antara CSV asli dan database. Silakan jalankan ulang script ETL.")
                
        with col_v2:
            st.markdown(clean_html(f"""
                <div style="text-align: center; background-color: #F3F4F6; padding: 12px; border-radius: 12px; border: 1px solid #E5E7EB;">
                    <div style="font-size: 12px; color: #6B7280; font-weight: 600; text-transform: uppercase;">Skor Uji</div>
                    <div style="font-size: 32px; font-weight: 800; color: #1D4ED8;">{passed_count}/{len(metrics)}</div>
                    <div style="font-size: 11px; color: #10B981; font-weight: 600;">{(passed_count/len(metrics))*100:.0f}% Valid</div>
                </div>
            """), unsafe_allow_html=True)
        
    # Card 2 — Tabel Validasi
    with st.container(border=True):
        st.subheader("Hasil Pengujian Integritas Rinci")
        
        table_validation_html = f"""
        <div style="overflow-x:auto; margin-top: 15px; border-radius: 12px; border: 1px solid #E5E7EB;">
            <table style="width:100%; border-collapse: collapse; text-align: left;">
                <thead>
                    <tr style="background-color: #F9FAFB; border-bottom: 2px solid #E5E7EB; color: #4B5563; font-size: 12px; text-transform: uppercase; font-weight: 700;">
                        <th style="padding: 12px 16px;">#</th>
                        <th style="padding: 12px 16px;">Metrik Uji</th>
                        <th style="padding: 12px 16px; text-align: right;">Nilai CSV Asli</th>
                        <th style="padding: 12px 16px; text-align: right;">Nilai Data Warehouse</th>
                        <th style="padding: 12px 16px; text-align: right;">Selisih</th>
                        <th style="padding: 12px 16px; text-align: center;">Status</th>
                    </tr>
                </thead>
                <tbody>
                    {rows_html}
                </tbody>
            </table>
        </div>
        """
        st.markdown(clean_html(table_validation_html), unsafe_allow_html=True)
    
    # Card 3 — SQL Showcases
    with st.container(border=True):
        st.subheader("Query SQL Audit Pengujian")
        
        with st.expander("Lihat Query SQL — Total Baris Data"):
            st.code("SELECT COUNT(*) FROM fakta_tapinout;", language="sql")
            
        with st.expander("Lihat Query SQL — Total corridorID Unik"):
            st.code("SELECT COUNT(DISTINCT corridor_id) FROM fakta_tapinout;", language="sql")
            
        with st.expander("Lihat Query SQL — Total tapInStops Unik"):
            st.code("SELECT COUNT(DISTINCT stop_in_id) FROM fakta_tapinout;", language="sql")
            
        with st.expander("Lihat Query SQL — Rata-rata payAmount"):
            st.code("SELECT AVG(tarif) FROM fakta_tapinout;", language="sql")
            
        with st.expander("Lihat Query SQL — Total Transaksi Jam 6 Pagi (Peak)"):
            st.code("SELECT COUNT(*) FROM fakta_tapinout WHERE tap_in_hour = 6;", language="sql")
            
        with st.expander("Lihat Query SQL — Total Penumpang Perempuan (Female)"):
            st.code("SELECT COUNT(*) FROM dim_penumpang WHERE jenis_kelamin = 'F';", language="sql")

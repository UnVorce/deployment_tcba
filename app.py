import gc
import io
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import unquote
import requests
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from azure.identity import ClientSecretCredential, InteractiveBrowserCredential

load_dotenv()

st.set_page_config(page_title="Smart Mobility Analytics — Kelompok 4", layout="wide", initial_sidebar_state="collapsed")

# Cyberpunk 2077 HUD Styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;700&family=Share+Tech+Mono&display=swap');
    .stApp {
        background-color: #00060E;
        color: #e2e8f0;
        font-family: 'Rajdhani', sans-serif;
    }
    h1, h2, h3 {
        font-family: 'Rajdhani', sans-serif;
        color: #F3E600 !important;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }
    [data-testid="stMetricValue"] {
        font-family: 'Share Tech Mono', monospace;
        color: #04DAF6 !important;
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        text-transform: uppercase;
        font-size: 0.8rem;
    }
    div[data-testid="stMetric"] {
        background: #080d16;
        border: 1px solid #554B41;
        border-left: 4px solid #F3E600;
        padding: 12px 16px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #FF003C88;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #080d16;
        color: #E2E8F0 !important;
        border: 1px solid #554B41;
        font-family: 'Share Tech Mono', monospace;
    }
    .stTabs [data-baseweb="tab"] p {
        color: #E2E8F0 !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #F3E600 !important;
        color: #000000 !important;
        font-weight: 700;
    }
    .stTabs [aria-selected="true"] p {
        color: #000000 !important;
    }
    .stButton > button {
        background-color: #080d16 !important;
        color: #04DAF6 !important;
        border: 1px solid #04DAF6 !important;
        font-family: 'Share Tech Mono', monospace;
    }
    label, .stMarkdown p, [data-testid="stExpander"] summary {
        color: #E2E8F0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

TENANT_ID = "jimlysyahbatin2gmail.onmicrosoft.com"
ADLS_ACCOUNT = "adls1tcba"
ML_API_BASE = "https://traffic-ml-func-kelompok4.azurewebsites.net/api"
LOCAL_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gold_499_hourly_cache.parquet")


@st.cache_resource
def _get_credential():
    def _get_cfg(key: str):
        val = os.getenv(key)
        if val:
            return val
        try:
            return st.secrets[key]
        except Exception:
            return None

    tenant_id = _get_cfg("AZURE_TENANT_ID")
    client_id = _get_cfg("AZURE_CLIENT_ID")
    client_secret = _get_cfg("AZURE_CLIENT_SECRET")
    if tenant_id and client_id and client_secret:
        return ClientSecretCredential(
            tenant_id=tenant_id,
            client_id=client_id,
            client_secret=client_secret,
        )
    return InteractiveBrowserCredential(tenant_id=TENANT_ID)


@st.cache_data(ttl=3600, show_spinner="SYNCING 499 CITIES × 24H // ADLS GEN2 GOLD LAYER...")
def load_gold_hourly(force_refresh: bool = False) -> pd.DataFrame:
    if not force_refresh and os.path.exists(LOCAL_CACHE_PATH):
        return pd.read_parquet(LOCAL_CACHE_PATH)

    token = _get_credential().get_token("https://storage.azure.com/.default").token
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {token}", "x-ms-version": "2021-06-08"})

    from email.utils import parsedate_to_datetime

    paths = []
    continuation = None
    while True:
        list_url = f"https://{ADLS_ACCOUNT}.dfs.core.windows.net/lakehouse?resource=filesystem&directory=gold/tomtom/traffic_city&recursive=true"
        if continuation:
            list_url += f"&continuation={continuation}"
        resp = session.get(list_url, timeout=30)
        if resp.status_code != 200:
            raise RuntimeError(f"ADLS list failed ({resp.status_code}): {resp.text[:300]}")
        paths.extend(p for p in resp.json().get("paths", []) if not p.get("isDirectory"))
        continuation = resp.headers.get("x-ms-continuation")
        if not continuation:
            break

    # Pick only the latest Parquet file per Country= partition (avoids loading 10 historical Delta versions / 10GB RAM!)
    latest_by_country: dict[str, tuple[float, str]] = {}
    for p in paths:
        name = p["name"]
        if not name.lower().endswith(".parquet") or "_delta_log" in name.lower():
            continue
        m = re.search(r"Country=([^/]+)", name)
        country_key = m.group(1) if m else name
        ts = parsedate_to_datetime(p["lastModified"]).timestamp() if p.get("lastModified") else 0.0
        if country_key not in latest_by_country or ts > latest_by_country[country_key][0]:
            latest_by_country[country_key] = (ts, name)

    city_parquets = [v[1] for v in latest_by_country.values()]

    def _fetch_parquet(rel_path: str) -> pd.DataFrame | None:
        blob_url = f"https://{ADLS_ACCOUNT}.blob.core.windows.net/lakehouse/{rel_path}"
        b_resp = session.get(blob_url, timeout=30)
        if b_resp.status_code != 200:
            return None
        df_part = pd.read_parquet(io.BytesIO(b_resp.content))
        if df_part.empty:
            return None
        cols_l = {c.lower(): c for c in df_part.columns}
        c_col = cols_l.get("city") or cols_l.get("cityname")
        h_col = cols_l.get("observation_hour")
        group_cols = [c for c in [c_col, h_col] if c]
        if group_cols:
            keep_nums = [
                cols_l[k]
                for k in ["avg_traffic_index", "avg_jams_count", "avg_jams_delay", "avg_mins_delay"]
                if k in cols_l
            ]
            if not keep_nums:
                keep_nums = df_part.select_dtypes(include="number").columns.tolist()
            df_part = df_part.groupby(group_cols, as_index=False)[keep_nums].mean()
        m = re.search(r"Country=([^/]+)", rel_path)
        if m and "Country" not in df_part.columns:
            df_part["Country"] = unquote(m.group(1))
        return df_part

    frames = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_fetch_parquet, p) for p in city_parquets]
        for idx, fut in enumerate(as_completed(futures)):
            res = fut.result()
            if res is not None and not res.empty:
                frames.append(res)
            if idx % 15 == 0:
                gc.collect()

    if not frames:
        return pd.DataFrame()
    df_all = pd.concat(frames, ignore_index=True)
    df_all.to_parquet(LOCAL_CACHE_PATH, index=False)
    return df_all


h1, h2 = st.columns([5, 1])
h1.title("DASHBOARD PEMANTAUAN KEMACETAN GLOBAL")
h1.caption("Data diperbarui otomatis dari penyimpanan cloud grup | Disimpan sementara 1 jam agar hemat kuota")
if h2.button("PERBARUI DATA", use_container_width=True):
    if os.path.exists(LOCAL_CACHE_PATH):
        os.remove(LOCAL_CACHE_PATH)
    load_gold_hourly.clear()
    st.rerun()

try:
    df_raw = load_gold_hourly()
except Exception as e:
    st.error(f"Gagal memuat data Gold ADLS Gen2: {e}")
    st.stop()

if df_raw.empty:
    st.error("Data Gold `traffic_city` kosong.")
    st.stop()

cols_lower = {c.lower(): c for c in df_raw.columns}
country_col = cols_lower.get("country")
city_col = cols_lower.get("city")
hour_col = cols_lower.get("observation_hour")
idx_col = cols_lower.get("avg_traffic_index")
jams_col = cols_lower.get("avg_jams_count")
delay_col = cols_lower.get("avg_jams_delay")

if country_col:
    df_raw[country_col] = (
        df_raw[country_col].astype(str).str.replace(r"[-_]+", " ", regex=True).str.strip().str.upper()
    )
if city_col:
    df_raw[city_col] = (
        df_raw[city_col].astype(str).str.replace(r"[-_]+", " ", regex=True).str.strip().str.upper()
    )

DISPLAY_LABELS = {
    "Country": "Negara",
    "City": "Kota",
    "observation_hour": "Waktu Observasi",
    "avg_traffic_index": "Skor Kemacetan",
    "avg_jams_count": "Jumlah Titik Macet",
    "avg_jams_delay": "Total Keterlambatan",
    "avg_mins_delay": "Rata-rata Keterlambatan (Menit)",
    "avg_index": "Skor Kemacetan",
    "total_cities": "Jumlah Kota",
    "jam": "Jam",
    "rekomendasi_kebijakan": "Rekomendasi Kebijakan",
}
if country_col:
    DISPLAY_LABELS[country_col] = "Negara"
if city_col:
    DISPLAY_LABELS[city_col] = "Kota"
if hour_col:
    DISPLAY_LABELS[hour_col] = "Waktu Observasi"
if idx_col:
    DISPLAY_LABELS[idx_col] = "Skor Kemacetan"
if jams_col:
    DISPLAY_LABELS[jams_col] = "Jumlah Titik Macet"
if delay_col:
    DISPLAY_LABELS[delay_col] = "Total Keterlambatan"

tab1, tab2, tab3 = st.tabs(["Peta Global & Sebaran Kota", "Pola Jam Sibuk & Rekomendasi", "Simulasi Prediksi & Profil Kota"])

with tab1:
    if country_col:
        countries = sorted(df_raw[country_col].dropna().unique().tolist())
        with st.expander(f"Filter Negara ({len(countries)} Negara)"):
            sel_countries = st.multiselect("Pilih Negara", countries, default=countries)
        dfc = df_raw[df_raw[country_col].isin(sel_countries)].copy() if sel_countries else df_raw.copy()
    else:
        dfc = df_raw.copy()

    group_cols = [c for c in [country_col, city_col] if c]
    num_cols = [c for c in [idx_col, jams_col, delay_col] if c]
    city_agg = dfc.groupby(group_cols, as_index=False)[num_cols].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Kota Terpantau", f"{city_agg[city_col].nunique() if city_col else len(city_agg)}")
    c2.metric("Total Negara", f"{city_agg[country_col].nunique() if country_col else '-'}")
    c3.metric("Rata-rata Skor Macet", f"{city_agg[idx_col].mean():.2f}" if idx_col else "-")
    c4.metric("Rata-rata Titik Macet", f"{city_agg[jams_col].mean():.1f}" if jams_col else "-")

    if country_col and idx_col:
        country_agg = city_agg.groupby(country_col, as_index=False).agg(
            avg_index=(idx_col, "mean"),
            total_cities=(city_col, "nunique") if city_col else (idx_col, "count"),
        )
        fig_map = px.choropleth(
            country_agg,
            locations=country_col,
            locationmode="ISO-3",
            color="avg_index",
            hover_name=country_col,
            hover_data=["total_cities", "avg_index"],
            labels=DISPLAY_LABELS,
            color_continuous_scale=["#04DAF6", "#F3E600", "#FF003C"],
            projection="natural earth",
            title="Peta Tingkat Kemacetan Dunia (60 Negara / 498 Kota)",
        )
        fig_map.update_geos(
            scope="world",
            bgcolor="#00060E",
            showland=True,
            landcolor="#0b101b",
            showocean=True,
            oceancolor="#00060E",
            showcountries=True,
            countrycolor="#554B41",
            showcoastlines=True,
            coastlinecolor="#04DAF6",
            showframe=True,
            framecolor="#554B41",
        )
        fig_map.update_layout(
            template="plotly_dark",
            paper_bgcolor="#00060E",
            plot_bgcolor="#00060E",
            margin=dict(l=0, r=0, t=42, b=0),
            height=500,
        )
        st.plotly_chart(fig_map, use_container_width=True)

    col_a, col_b = st.columns(2)
    if city_col and idx_col:
        top15 = city_agg.sort_values(idx_col, ascending=False).head(15)
        fig_bar = px.bar(
            top15,
            x=idx_col,
            y=city_col,
            orientation="h",
            color=idx_col,
            hover_data=[country_col] if country_col else None,
            labels=DISPLAY_LABELS,
            color_continuous_scale=["#04DAF6", "#F3E600", "#FF003C"],
            title="15 Kota Paling Macet di Dunia",
        )
        fig_bar.update_layout(template="plotly_dark", paper_bgcolor="#00060E", plot_bgcolor="#080d16", yaxis=dict(autorange="reversed"), height=420)
        col_a.plotly_chart(fig_bar, use_container_width=True)

        if jams_col:
            fig_scat = px.scatter(
                city_agg,
                x=jams_col,
                y=idx_col,
                color=delay_col if delay_col else idx_col,
                hover_name=city_col,
                hover_data=[country_col] if country_col else None,
                labels=DISPLAY_LABELS,
                color_continuous_scale=["#04DAF6", "#F3E600", "#FF003C"],
                title="Hubungan Jumlah Titik Macet vs Skor Kemacetan",
            )
            fig_scat.update_layout(template="plotly_dark", paper_bgcolor="#00060E", plot_bgcolor="#080d16", height=420)
            col_b.plotly_chart(fig_scat, use_container_width=True)

    st.subheader("Daftar Lengkap Kota & Skor Kemacetan")
    df_city_display = city_agg.sort_values(idx_col, ascending=False) if idx_col else city_agg
    st.dataframe(df_city_display.rename(columns=DISPLAY_LABELS), use_container_width=True, height=340)

with tab2:
    if hour_col and city_col and idx_col:
        top5_default = city_agg.sort_values(idx_col, ascending=False)[city_col].head(5).tolist()
        all_cities = sorted(df_raw[city_col].dropna().unique().tolist())
        f1, f2 = st.columns([3, 1])
        sel_cities = f1.multiselect("Pilih Kota (Default: 5 Kota Paling Macet)", all_cities, default=top5_default)
        metric_h = f2.selectbox(
            "Pilih Ukuran",
            [c for c in [idx_col, jams_col, delay_col] if c],
            index=0,
            format_func=lambda c: DISPLAY_LABELS.get(c, c.replace("_", " ").title()),
        )

        dfh = df_raw[df_raw[city_col].isin(sel_cities)].copy() if sel_cities else df_raw[df_raw[city_col].isin(top5_default)].copy()
        hr_series = pd.to_numeric(dfh[hour_col], errors="coerce")
        if hr_series.max() > 23:
            hr_series = pd.to_datetime(hr_series, unit="ms", errors="coerce").dt.hour
        dfh["jam"] = hr_series.fillna(0).astype(int).map(lambda h: f"{h:02d}:00")
        dfh["rekomendasi_kebijakan"] = dfh[idx_col].apply(
            lambda v: "PADAT (>=28) // Contraflow & Pembatasan Jam Sibuk"
            if v >= 28
            else ("SEDANG (8-28) // Optimasi Lampu Merah & Rute Alternatif" if v >= 8 else "LANCAR (<8) // Pemantauan Berkala")
        )

        pivot = dfh.pivot_table(index="jam", columns=city_col, values=metric_h, aggfunc="mean").sort_index()
        fig_h = px.imshow(
            pivot,
            labels=dict(x="Kota", y="Jam", color=DISPLAY_LABELS.get(metric_h, metric_h)),
            color_continuous_scale=["#04DAF6", "#F3E600", "#FF003C"],
            aspect="auto",
            text_auto=".1f",
            title="Pola Kemacetan 24 Jam per Kota",
        )
        fig_h.update_layout(template="plotly_dark", paper_bgcolor="#00060E", plot_bgcolor="#00060E", height=560)
        st.plotly_chart(fig_h, use_container_width=True)

        st.subheader("Tabel Analisis & Rekomendasi Penanganan Lalu Lintas")
        st.dataframe(dfh.sort_values(metric_h, ascending=False).rename(columns=DISPLAY_LABELS), use_container_width=True, height=340)
    else:
        st.info("Data jam per kota tidak tersedia.")

with tab3:
    st.markdown("### Simulasi Prediksi Kemacetan & Profil Kota")
    st.caption("Masukkan kondisi jalan di bawah ini (atau langsung gunakan angka bawaan), lalu klik tombol untuk melihat hasil prediksi kategori, perkiraan skor kemacetan, dan kelompok profil kota. Klik pertama dapat memakan waktu 20–45 detik karena server baru aktif.")
    with st.form("ml_form"):
        c1, c2, c3 = st.columns(3)
        avg_traffic_index = c1.number_input("Skor Kemacetan Saat Ini", value=25.0)
        avg_traffic_index_week_ago = c2.number_input("Skor Kemacetan Minggu Lalu", value=24.0)
        avg_jams_count = c3.number_input("Jumlah Titik Kemacetan", value=12.0)

        avg_jams_delay = c1.number_input("Total Keterlambatan (detik)", value=45.0)
        avg_mins_delay = c2.number_input("Rata-rata Keterlambatan (menit)", value=1.5)
        avg_travel_time_live = c3.number_input("Waktu Tempuh Aktual (menit)", value=18.0)

        avg_travel_time_historic = c1.number_input("Waktu Tempuh Normal (menit)", value=14.0)
        total_observations = c2.number_input("Jumlah Sampel Pantauan", value=100)
        lag_1 = c3.number_input("Skor Macet 1 Jam Lalu", value=25.0)

        lag_2 = c1.number_input("Skor Macet 2 Jam Lalu", value=23.0)
        lag_3 = c2.number_input("Skor Macet 3 Jam Lalu", value=22.0)
        hour = c3.number_input("Jam Prediksi (00–23)", min_value=0, max_value=23, value=17)
        day_of_week = c1.number_input("Hari (0=Senin .. 6=Minggu)", min_value=0, max_value=6, value=2)

        submitted = st.form_submit_button("JALANKAN SIMULASI PREDIKSI")
    if submitted:
        payload = {
            "avg_traffic_index": avg_traffic_index,
            "avg_traffic_index_week_ago": avg_traffic_index_week_ago,
            "avg_traffic_index_change": round(avg_traffic_index - avg_traffic_index_week_ago, 2),
            "avg_jams_count": avg_jams_count,
            "avg_jams_delay": avg_jams_delay,
            "avg_mins_delay": avg_mins_delay,
            "avg_travel_time_live": avg_travel_time_live,
            "avg_travel_time_historic": avg_travel_time_historic,
            "total_observations": total_observations,
            "lag_1": lag_1,
            "lag_2": lag_2,
            "lag_3": lag_3,
            "hour": hour,
            "day_of_week": day_of_week,
        }

        def _call_api(endpoint: str):
            res = requests.post(f"{ML_API_BASE}/{endpoint}", json=payload, timeout=90)
            return res.json()

        with st.spinner("Menghubungi 3 model prediksi di server cloud..."):
            with ThreadPoolExecutor(max_workers=3) as pool:
                f_cls = pool.submit(_call_api, "predict/classifier")
                f_reg = pool.submit(_call_api, "predict/regressor")
                f_km = pool.submit(_call_api, "predict/kmeans")
                res_cls = f_cls.result() if not f_cls.exception() else {"error": str(f_cls.exception())}
                res_reg = f_reg.result() if not f_reg.exception() else {"error": str(f_reg.exception())}
                res_km = f_km.result() if not f_km.exception() else {"error": str(f_km.exception())}

        r1, r2, r3 = st.columns(3)
        cls_val = res_cls.get("traffic_status") or res_cls.get("prediction") or res_cls.get("predicted_class") or res_cls.get("class") or "-"
        reg_val = (
            res_reg.get("traffic_index_next_observation")
            if "traffic_index_next_observation" in res_reg
            else (res_reg.get("prediction") or res_reg.get("predicted_traffic_index") or res_reg.get("value"))
        )
        km_val = res_km.get("cluster") if "cluster" in res_km else res_km.get("prediction", "-")

        r1.metric("Prediksi Status Kondisi (Classifier)", str(cls_val))
        r2.metric("Perkiraan Skor Berikutnya (Regressor)", f"{reg_val:.2f}" if isinstance(reg_val, (int, float)) else str(reg_val or "-"))
        r3.metric("Kelompok Profil Kota (K-Means)", f"Cluster {km_val}" if km_val != "-" else "-")

        with st.expander("Lihat Detail Respons Server (Untuk Verifikasi Teknis)"):
            st.write("Classifier:", res_cls)
            st.write("Regressor:", res_reg)
            st.write("K-Means:", res_km)

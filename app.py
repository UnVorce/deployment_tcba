import io
import os
import re
import struct
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import unquote
import requests
import pandas as pd
import plotly.express as px
import streamlit as st
try:
    import pyodbc
except Exception:
    pyodbc = None
from dotenv import load_dotenv
from azure.identity import ClientSecretCredential, InteractiveBrowserCredential

load_dotenv()

st.set_page_config(page_title="NIGHT CITY // MOBILITY ANALYTICS", layout="wide", initial_sidebar_state="collapsed")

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
        color: #94a3b8;
        border: 1px solid #554B41;
        font-family: 'Share Tech Mono', monospace;
    }
    .stTabs [aria-selected="true"] {
        background-color: #F3E600 !important;
        color: #000000 !important;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SERVER = "synapseprojek-ondemand.sql.azuresynapse.net"
DATABASE = "synapseprojek"
TENANT_ID = "jimlysyahbatin2gmail.onmicrosoft.com"
ADLS_ACCOUNT = "adls1tcba"
ML_API_BASE = "https://traffic-ml-func-kelompok4.azurewebsites.net/api"

POLLUTION_HEATMAP_QUERY = """
SELECT
    kota,
    RIGHT('0' + CAST(DATEPART(hour, TRY_CAST(waktu_dt AS datetime2)) AS varchar(2)), 2) + ':00' AS jam_wib,
    ROUND(AVG(CAST(pm2_5_ug_m3 AS float)), 2) AS avg_pm2_5,
    ROUND(AVG(CAST(pm10_ug_m3 AS float)), 2) AS avg_pm10,
    ROUND(AVG(CAST(no2_ug_m3 AS float)), 2) AS avg_no2,
    ROUND(AVG(CAST(so2_ug_m3 AS float)), 2) AS avg_so2,
    ROUND(AVG(CAST(o3_ug_m3 AS float)), 2) AS avg_o3,
    ROUND(AVG(CAST(co_ug_m3 AS float)), 2) AS avg_co
FROM [dbo].[v_gabungan]
GROUP BY kota, DATEPART(hour, TRY_CAST(waktu_dt AS datetime2))
ORDER BY kota, jam_wib;
"""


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


def _get_sql_conn():
    if pyodbc is None:
        raise RuntimeError("pyodbc tidak tersedia di environment ini.")
    token = _get_credential().get_token("https://database.windows.net/.default").token
    token_bytes = token.encode("UTF-16-LE")
    token_struct = struct.pack(f"<I{len(token_bytes)}s", len(token_bytes), token_bytes)
    drivers = pyodbc.drivers()
    driver = (
        "ODBC Driver 18 for SQL Server"
        if "ODBC Driver 18 for SQL Server" in drivers
        else "ODBC Driver 17 for SQL Server"
    )
    conn_str = (
        f"Driver={{{driver}}};"
        f"Server=tcp:{SERVER},1433;"
        f"Database={DATABASE};"
        "Encrypt=yes;TrustServerCertificate=no;Connection Timeout=30;"
    )
    return pyodbc.connect(conn_str, attrs_before={1256: token_struct})


LOCAL_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gold_499_cache.parquet")


@st.cache_data(ttl=3600, show_spinner="SYNCING 499 CITIES // ADLS GEN2 GOLD LAYER...")
def load_global_499_cities(force_refresh: bool = False) -> tuple[pd.DataFrame, list[str]]:
    if not force_refresh and os.path.exists(LOCAL_CACHE_PATH):
        return pd.read_parquet(LOCAL_CACHE_PATH), ["Loaded from local Gold cache (gold_499_cache.parquet)"]

    token = _get_credential().get_token("https://storage.azure.com/.default").token
    headers = {"Authorization": f"Bearer {token}", "x-ms-version": "2021-06-08"}
    session = requests.Session()
    session.headers.update(headers)

    paths = []
    continuation = None
    while True:
        list_url = f"https://{ADLS_ACCOUNT}.dfs.core.windows.net/lakehouse?resource=filesystem&directory=gold&recursive=true"
        if continuation:
            list_url += f"&continuation={continuation}"
        resp = session.get(list_url, timeout=30)
        if resp.status_code != 200:
            raise RuntimeError(f"ADLS list failed ({resp.status_code}): {resp.text[:300]}")
        paths.extend(p["name"] for p in resp.json().get("paths", []) if not p.get("isDirectory"))
        continuation = resp.headers.get("x-ms-continuation")
        if not continuation:
            break

    city_parquets = [p for p in paths if "traffic_city" in p.lower() and p.lower().endswith(".parquet") and "_delta_log" not in p.lower()]
    if not city_parquets:
        city_parquets = [p for p in paths if p.lower().endswith(".parquet") and "_delta_log" not in p.lower()]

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
        if c_col:
            num_cols = df_part.select_dtypes(include="number").columns.tolist()
            df_part = df_part.groupby(c_col, as_index=False)[num_cols].mean()
        m = re.search(r"Country=([^/]+)", rel_path)
        if m and "Country" not in df_part.columns:
            df_part["Country"] = unquote(m.group(1))
        return df_part

    frames = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(_fetch_parquet, p) for p in city_parquets]
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None and not res.empty:
                frames.append(res)

    if not frames:
        return pd.DataFrame(), paths
    df_all = pd.concat(frames, ignore_index=True)
    df_all.to_parquet(LOCAL_CACHE_PATH, index=False)
    return df_all, paths


@st.cache_data(ttl=3600, show_spinner="SYNCING 24H EMISSION MATRIX // SYNAPSE SQL...")
def load_hourly_gold() -> pd.DataFrame:
    with _get_sql_conn() as conn:
        return pd.read_sql(POLLUTION_HEATMAP_QUERY, conn)


h1, h2 = st.columns([5, 1])
h1.title("SMART MOBILITY // GLOBAL GOLD TELEMETRY HUD")
h1.caption("SOURCE: ADLS GEN2 (lakehouse/gold) & SYNAPSE SERVERLESS SQL | CACHE TTL: 3600s")
if h2.button("FORCE SYNC GOLD", use_container_width=True):
    if os.path.exists(LOCAL_CACHE_PATH):
        os.remove(LOCAL_CACHE_PATH)
    load_global_499_cities.clear()
    load_hourly_gold.clear()
    st.rerun()

df_city = pd.DataFrame()
adls_paths = []
try:
    df_city, adls_paths = load_global_499_cities()
except Exception as e:
    st.warning(f"ADLS Gold (499 kota) info: {e}")

df_heat = pd.DataFrame()
try:
    df_heat = load_hourly_gold()
except Exception as e:
    st.warning(f"Synapse SQL (dbo.v_gabungan) info: {e}")

tab1, tab2, tab3 = st.tabs(["GLOBAL MAP & 499 CITIES (GOLD)", "24H HEATMAP & POLICY", "LIVE ML INFERENCE"])

with tab1:
    if not df_city.empty:
        cols_lower = {c.lower(): c for c in df_city.columns}
        country_col = cols_lower.get("country") or cols_lower.get("countryname")
        city_col = cols_lower.get("city") or cols_lower.get("cityname")
        lat_col = cols_lower.get("latitude") or cols_lower.get("lat")
        lon_col = cols_lower.get("longitude") or cols_lower.get("lon") or cols_lower.get("lng")
        idx_col = (
            cols_lower.get("avg_traffic_index")
            or cols_lower.get("traffic_index")
            or cols_lower.get("trafficindexlive")
            or cols_lower.get("avg_traffic_index_live")
        )
        jams_col = cols_lower.get("avg_jams_count") or cols_lower.get("jamscount")
        delay_col = cols_lower.get("avg_jams_delay") or cols_lower.get("jamsdelay")
        cluster_col = cols_lower.get("cluster") or cols_lower.get("cluster_id")

        if country_col:
            countries = sorted(df_city[country_col].dropna().unique().tolist())
            with st.expander(f"FILTER NEGARA ({len(countries)} COUNTRIES)"):
                sel_countries = st.multiselect("PILIH NEGARA", countries, default=countries)
            dfc = df_city[df_city[country_col].isin(sel_countries)].copy() if sel_countries else df_city.copy()
        else:
            dfc = df_city.copy()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("TOTAL CITIES", f"{dfc[city_col].nunique() if city_col else len(dfc)}")
        c2.metric("TOTAL COUNTRIES", f"{dfc[country_col].nunique() if country_col else '-'}")
        c3.metric("AVG TRAFFIC INDEX", f"{dfc[idx_col].mean():.2f}" if idx_col else "-")
        c4.metric("AVG JAMS COUNT", f"{dfc[jams_col].mean():.1f}" if jams_col else "-")

        # World Map: use lat/lon points if available, else country choropleth
        if lat_col and lon_col and idx_col:
            fig_map = px.scatter_geo(
                dfc.dropna(subset=[lat_col, lon_col]),
                lat=lat_col,
                lon=lon_col,
                color=idx_col,
                size=idx_col,
                hover_name=city_col if city_col else None,
                hover_data=[c for c in [country_col, jams_col, delay_col] if c],
                color_continuous_scale=["#04DAF6", "#F3E600", "#FF003C"],
                size_max=14,
                projection="natural earth",
                title="GLOBAL CYBERPUNK TRAFFIC MAP (499 CITIES / 60 COUNTRIES)",
            )
        elif country_col and idx_col:
            country_agg = dfc.groupby(country_col, as_index=False).agg(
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
                color_continuous_scale=["#04DAF6", "#F3E600", "#FF003C"],
                projection="natural earth",
                title="GLOBAL CYBERPUNK TRAFFIC MAP (60 COUNTRIES / 499 CITIES)",
            )
        else:
            fig_map = None

        if fig_map is not None:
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
                height=520,
            )
            st.plotly_chart(fig_map, use_container_width=True)

        col_a, col_b = st.columns(2)
        if city_col and idx_col:
            group_cols = [c for c in [country_col, city_col] if c]
            num_cols = [c for c in [idx_col, jams_col, delay_col] if c]
            city_agg = dfc.groupby(group_cols, as_index=False)[num_cols].mean()
            top15 = city_agg.sort_values(idx_col, ascending=False).head(15)
            fig_bar = px.bar(
                top15,
                x=idx_col,
                y=city_col,
                orientation="h",
                color=idx_col,
                hover_data=[country_col] if country_col else None,
                color_continuous_scale=["#04DAF6", "#F3E600", "#FF003C"],
                title="TOP 15 HIGHEST CONGESTION CITIES (GLOBAL)",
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
                    color_continuous_scale=["#04DAF6", "#F3E600", "#FF003C"],
                    title="CORRELATION: AVG JAMS COUNT VS AVG TRAFFIC INDEX (PER CITY)",
                )
                fig_scat.update_layout(template="plotly_dark", paper_bgcolor="#00060E", plot_bgcolor="#080d16", height=420)
                col_b.plotly_chart(fig_scat, use_container_width=True)

        st.subheader("GLOBAL GOLD CITIES TABLE (499 CITIES)")
        st.dataframe(dfc, use_container_width=True, height=340)
    else:
        st.info("File parquet `traffic_city` belum ditemukan di `adls1tcba/lakehouse/gold/`.")

    if adls_paths:
        with st.expander("// ADLS GOLD FILES DISCOVERED"):
            st.write(adls_paths[:50])

with tab2:
    if not df_heat.empty:
        f1, f2 = st.columns([3, 1])
        cities_h = sorted(df_heat["kota"].dropna().unique().tolist())
        sel_h = f1.multiselect("FILTER WILAYAH (24H)", cities_h, default=cities_h)
        metric_h = f2.selectbox("METRIK UTAMA", ["avg_pm2_5", "avg_pm10", "avg_no2", "avg_co", "avg_so2", "avg_o3"], index=0)

        dfh = df_heat[df_heat["kota"].isin(sel_h)].copy() if sel_h else df_heat.copy()
        dfh["rekomendasi_kebijakan"] = dfh["avg_pm2_5"].apply(
            lambda v: "PADAT // CONTRAFLOW & JAM SIBUK" if v >= 35 else ("SEDANG // OPTIMASI ATCS" if v >= 20 else "NORMAL // PANTAU BERKALA")
        )

        pivot = dfh.pivot(index="jam_wib", columns="kota", values=metric_h).sort_index()
        fig_h = px.imshow(
            pivot,
            color_continuous_scale=["#04DAF6", "#F3E600", "#FF003C"],
            aspect="auto",
            text_auto=".1f",
            title=f"24-HOUR TEMPORAL HEATMAP ({metric_h.upper()})",
        )
        fig_h.update_layout(template="plotly_dark", paper_bgcolor="#00060E", plot_bgcolor="#00060E", height=540)
        st.plotly_chart(fig_h, use_container_width=True)

        st.dataframe(dfh.sort_values(metric_h, ascending=False), use_container_width=True, height=320)

with tab3:
    st.markdown("### // AZURE FUNCTIONS REAL-TIME CLASSIFIER")
    with st.form("ml_form"):
        c1, c2, c3 = st.columns(3)
        traffic_idx = c1.number_input("TrafficIndexLive", value=25.0)
        jams_count = c2.number_input("JamsCount", value=12)
        jams_delay = c3.number_input("JamsDelay", value=45.0)
        submitted = st.form_submit_button("EXECUTE INFERENCE")
    if submitted:
        payload = {"TrafficIndexLive": traffic_idx, "JamsCount": jams_count, "JamsDelay": jams_delay}
        try:
            r = requests.post(f"{ML_API_BASE}/predict/classifier", json=payload, timeout=60)
            st.json(r.json())
        except Exception as err:
            st.error(f"API Error: {err}")

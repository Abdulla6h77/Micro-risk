from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import requests
import streamlit as st


API_BASE_URL = "http://localhost:8000"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MASTER_DATASET_PATH = PROJECT_ROOT / "data" / "master_dataset.csv"
TARIFF_EXPOSURE_PATH = PROJECT_ROOT / "data" / "tariff_exposure.csv"
SECTORS = [
    "ConsumerDisc",
    "ConsumerStap",
    "Energy",
    "Financials",
    "Healthcare",
    "Industrials",
    "Materials",
    "RealEstate",
    "Technology",
    "Utilities",
]
FEATURE_DEFAULTS = {
    "yield_curve": 0.55,
    "unemployment": 4.3,
    "cpi": 326.588,
    "fed_rate": 3.64,
    "pmi": 12582.0,
    "retail_sales": 733955.0,
    "tariff_exposure_score": 16.4,
}
EMPTY_SECTOR_COLUMNS = [
    "sector",
    "risk_score",
    "regime_deviation",
    "risk_label",
    "primary_driver",
    "most_affected_sector",
    "timestamp",
    "interpretation",
]

pio.templates.default = "plotly_white"
st.set_page_config(page_title="MacroRisk Dashboard", layout="wide")


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        body {
            color: #1a1a1a !important;
        }
        .stApp {
            color: #1a1a1a !important;
            background:
                radial-gradient(circle at top left, rgba(188, 36, 60, 0.07), transparent 28%),
                radial-gradient(circle at top right, rgba(196, 121, 42, 0.10), transparent 26%),
                linear-gradient(180deg, #f6f2eb 0%, #f9fafb 45%, #ffffff 100%);
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        h1, h2, h3, h4, h5, h6, p, div, span, label {
            color: #1a1a1a !important;
        }
        .hero {
            padding: 1.6rem 1.8rem;
            border-radius: 24px;
            background: linear-gradient(135deg, #111827 0%, #8f2d2d 55%, #d97706 100%);
            color: #fff7ed !important;
            box-shadow: 0 18px 40px rgba(17, 24, 39, 0.20);
            margin-bottom: 1.2rem;
        }
        .hero, .hero * {
            color: #fff7ed !important;
        }
        .hero h1, .hero p, .hero .status-pill {
            color: #fff7ed !important;
        }
        .hero h1 {
            margin: 0;
            font-size: 2.2rem;
            font-weight: 800;
            letter-spacing: -0.03em;
        }
        .hero p {
            margin: 0.45rem 0 0 0;
            font-size: 1rem;
            color: rgba(255, 247, 237, 0.92) !important;
        }
        .status-pill {
            display: inline-block;
            margin-top: 0.85rem;
            padding: 0.3rem 0.7rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.12);
            font-size: 0.85rem;
            font-weight: 600;
        }
        .warning-banner {
            padding: 0.9rem 1rem;
            border-radius: 16px;
            border: 1px solid rgba(180, 83, 9, 0.25);
            background: #fff7ed;
            color: #9a3412 !important;
            margin-bottom: 1rem;
            font-weight: 600;
        }
        .metric-card {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            background: rgba(255,255,255,0.88);
            border: 1px solid rgba(17,24,39,0.06);
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.07);
            min-height: 130px;
            color: #111827 !important;
        }
        .metric-label {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #6b7280 !important;
            font-weight: 700;
        }
        .metric-value {
            margin-top: 0.5rem;
            font-size: 1.75rem;
            font-weight: 800;
            color: #111827 !important;
            line-height: 1.1;
        }
        .metric-subtitle {
            margin-top: 0.45rem;
            font-size: 0.92rem;
            color: #4b5563 !important;
        }
        .section-card {
            background: rgba(255,255,255,0.84);
            border: 1px solid rgba(17,24,39,0.06);
            border-radius: 22px;
            padding: 0.9rem 1rem 0.6rem 1rem;
            box-shadow: 0 14px 35px rgba(15, 23, 42, 0.06);
            color: #111827 !important;
        }
        .result-card {
            padding: 1.25rem 1.25rem;
            border-radius: 22px;
            background: linear-gradient(180deg, #fffaf0 0%, #ffffff 100%);
            border: 1px solid rgba(217, 119, 6, 0.15);
            box-shadow: 0 14px 30px rgba(217, 119, 6, 0.10);
            color: #111827 !important;
        }
        .result-card p, .result-card strong, .result-title, .result-sector {
            color: #111827 !important;
        }
        .result-title {
            font-size: 0.84rem;
            color: #92400e !important;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        .result-sector {
            margin-top: 0.35rem;
            font-size: 1.9rem;
            font-weight: 800;
        }
        .stMarkdown p, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
        .stMarkdown h4, .stMarkdown h5, .stMarkdown h6,
        .stText, .stCaption, .stAlert, .stDataFrame,
        .stSelectbox label, .stSlider label, .stNumberInput label,
        .stMultiSelect label, .stSubheader, .stExpander, .stForm,
        .stRadio label, .stCheckbox label {
            color: #333333 !important;
        }
        div[data-testid="stMetricValue"] {
            color: #1a1a1a !important;
        }
        div[data-testid="stMetricLabel"] {
            color: #666666 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def api_get(path: str, params: dict | None = None):
    response = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict):
    response = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=60)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=30)
def load_health():
    return api_get("/health")


@st.cache_data(ttl=30)
def load_pipeline_status():
    return api_get("/pipeline/status")


@st.cache_data(ttl=30)
def load_all_risk():
    return api_get("/risk/all")


@st.cache_data(ttl=60)
def load_model_info():
    return api_get("/model/info")


@st.cache_data(ttl=60)
def load_history(selected_sectors: list[str]):
    return api_get("/risk/history", params={"sectors": ",".join(selected_sectors)})


@st.cache_data(ttl=300)
def load_master_dataset():
    return pd.read_csv(MASTER_DATASET_PATH, parse_dates=["date"])


@st.cache_data(ttl=300)
def load_tariff_exposure():
    return pd.read_csv(TARIFF_EXPOSURE_PATH)


def safe_load_shap_image() -> bytes | None:
    try:
        response = requests.get(f"{API_BASE_URL}/model/shap", timeout=30)
        if response.status_code == 200:
            return response.content
    except requests.RequestException:
        return None
    return None


def apply_dark_plotly_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        font=dict(color="#1a1a1a"),
        title_font=dict(color="#1a1a1a"),
        legend_font=dict(color="#1a1a1a"),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    fig.update_xaxes(
        tickfont=dict(color="#1a1a1a"),
        title_font=dict(color="#1a1a1a"),
        color="#1a1a1a",
        gridcolor="rgba(26,26,26,0.08)",
        zerolinecolor="rgba(26,26,26,0.10)",
    )
    fig.update_yaxes(
        tickfont=dict(color="#1a1a1a"),
        title_font=dict(color="#1a1a1a"),
        color="#1a1a1a",
        gridcolor="rgba(26,26,26,0.08)",
        zerolinecolor="rgba(26,26,26,0.10)",
    )
    return fig


def make_recession_gauge(yield_curve: float, unemployment: float) -> go.Figure:
    yield_curve_inversion = max(0.0, -yield_curve)
    recession_probability = max(0.0, min(100.0, (yield_curve_inversion * 20) + (unemployment - 4.0) * 10))

    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=recession_probability,
            number={"suffix": "%", "font": {"color": "#1a1a1a"}},
            title={"text": "Macro Stress Gauge", "font": {"color": "#1a1a1a"}},
            gauge={
                "axis": {"range": [0, 100], "tickfont": {"color": "#1a1a1a"}},
                "bar": {"color": "#991b1b"},
                "steps": [
                    {"range": [0, 25], "color": "#d1fae5"},
                    {"range": [25, 50], "color": "#fef3c7"},
                    {"range": [50, 75], "color": "#fed7aa"},
                    {"range": [75, 100], "color": "#fecaca"},
                ],
            },
        )
    )
    figure.update_layout(height=320, margin=dict(l=10, r=10, t=60, b=10))
    return apply_dark_plotly_theme(figure)


def regime_color(score: float) -> str:
    if score >= 75:
        return "#b91c1c"
    if score >= 50:
        return "#ea580c"
    if score >= 25:
        return "#ca8a04"
    return "#15803d"


def render_metric_card(title: str, value: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(api_status: str, most_affected_sector: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <h1>MacroRisk - Economic Shock Early Warning System</h1>
            <p>Detects abnormal macro stress regimes across sectors instead of pretending short-horizon market noise is a clean forecast.</p>
            <div class="status-pill">API: {api_status} | Most affected sector: {most_affected_sector}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_warning_banner(message: str) -> None:
    st.markdown(f'<div class="warning-banner">{message}</div>', unsafe_allow_html=True)


inject_styles()

pipeline_status = {
    "used_fallbacks": False,
    "fallback_sources": [],
    "message": None,
}
health_status = {"status": "degraded", "model_loaded": False}
api_status = "Unavailable"

try:
    health_status = load_health()
    pipeline_status = load_pipeline_status()
    api_status = "Connected" if health_status.get("status") == "healthy" else "Degraded"
except requests.RequestException as exc:
    render_warning_banner(
        f"API health check failed. The dashboard will use whatever local data is available. Details: {exc}"
    )

master_df = load_master_dataset() if MASTER_DATASET_PATH.exists() else pd.DataFrame()
tariff_df = load_tariff_exposure() if TARIFF_EXPOSURE_PATH.exists() else pd.DataFrame()

risk_all: dict | None = None
model_info: dict | None = None
try:
    risk_all = load_all_risk()
except requests.HTTPError as exc:
    if exc.response is not None and exc.response.status_code == 503:
        render_warning_banner(
            "Running with fallback or incomplete API data - some features may use synthetic values."
        )
    else:
        render_warning_banner(f"Latest risk snapshot is unavailable right now. Details: {exc}")
except requests.RequestException as exc:
    render_warning_banner(f"Could not load sector risk scores from the API. Details: {exc}")

try:
    model_info = load_model_info()
except requests.RequestException:
    model_info = None

if pipeline_status.get("used_fallbacks"):
    render_warning_banner("Running with fallback data - some features may use synthetic values.")

if health_status.get("status") == "degraded" and not pipeline_status.get("used_fallbacks"):
    render_warning_banner("API is in a degraded state - some model-driven panels may be temporarily unavailable.")

sector_df = pd.DataFrame(risk_all["sectors"]) if risk_all and risk_all.get("sectors") else pd.DataFrame(columns=EMPTY_SECTOR_COLUMNS)
if not sector_df.empty:
    sector_df = sector_df.sort_values("risk_score", ascending=False).reset_index(drop=True)
    top_sector = sector_df.iloc[0]
    most_affected_sector = risk_all["most_affected_sector"]
    critical_count = int((sector_df["risk_label"] == "Critical").sum())
    elevated_plus_count = int((sector_df["risk_score"] >= 25).sum())
else:
    top_sector = {"sector": "Unavailable", "risk_score": 0.0, "risk_label": "Unavailable"}
    most_affected_sector = "Unavailable"
    critical_count = 0
    elevated_plus_count = 0

latest_data_date = (
    pd.to_datetime(master_df["date"]).max().strftime("%Y-%m-%d")
    if not master_df.empty and "date" in master_df
    else "Unavailable"
)

render_hero(api_status=api_status, most_affected_sector=most_affected_sector)

metric_cols = st.columns(4)
with metric_cols[0]:
    render_metric_card(
        "Most Affected Sector",
        str(top_sector["sector"]),
        f"{float(top_sector['risk_score']):.1f} | {top_sector['risk_label']}" if sector_df is not None and not sector_df.empty else "Awaiting API scores",
    )
with metric_cols[1]:
    render_metric_card("Sectors in Critical Regime", str(critical_count), "Score at or above 75")
with metric_cols[2]:
    render_metric_card("Sectors in Elevated+ Regime", str(elevated_plus_count), "Score at or above 25")
with metric_cols[3]:
    render_metric_card("Data Freshness", latest_data_date, "Latest macro regime snapshot")

top_row_left, top_row_right = st.columns([1.6, 1.0])

with top_row_left:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Sector Regime Heatmap")
    if sector_df.empty:
        st.info("Sector risk scores are not available yet.")
    else:
        sector_df["color"] = sector_df["risk_score"].apply(regime_color)
        heatmap = go.Figure(
            go.Bar(
                x=sector_df["risk_score"],
                y=sector_df["sector"],
                orientation="h",
                marker=dict(color=sector_df["color"]),
                text=sector_df["risk_label"],
                textposition="outside",
                textfont=dict(color="#1a1a1a", size=12),
                hovertemplate="<b>%{y}</b><br>Risk Score=%{x:.2f}<br>Label=%{text}<extra></extra>",
            )
        )
        heatmap.update_layout(
            xaxis_title="Risk Score",
            yaxis_title="Sector",
            yaxis=dict(autorange="reversed"),
            height=430,
            margin=dict(l=10, r=10, t=10, b=10),
            title_font=dict(color="#1a1a1a"),
        )
        apply_dark_plotly_theme(heatmap)
        st.plotly_chart(heatmap, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

with top_row_right:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Recession Probability Gauge")
    if master_df.empty:
        st.info("Macro history is not available yet.")
    else:
        latest_macro = master_df.sort_values("date").iloc[-1]
        st.plotly_chart(
            make_recession_gauge(float(latest_macro["yield_curve"]), float(latest_macro["unemployment"])),
            width="stretch",
        )
        st.caption("Derived from yield curve stress and unemployment drift.")
    st.markdown("</div>", unsafe_allow_html=True)


mid_left, mid_right = st.columns([1.15, 1.0])

with mid_left:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Tariff Exposure by Sector")
    if tariff_df.empty:
        st.info("Tariff exposure data is not available yet.")
    else:
        tariff_chart = px.bar(
            tariff_df.sort_values("tariff_exposure_score", ascending=False),
            x="tariff_exposure_score",
            y="sector",
            orientation="h",
            color="tariff_exposure_score",
            color_continuous_scale=["#fde68a", "#f59e0b", "#b45309"],
            labels={"tariff_exposure_score": "Tariff Exposure Score", "sector": "Sector"},
            title="Tariff Exposure by Sector",
        )
        tariff_chart.update_traces(textfont=dict(color="#1a1a1a", size=12))
        tariff_chart.update_layout(
            height=400,
            margin=dict(l=10, r=10, t=50, b=10),
            coloraxis_showscale=False,
            yaxis=dict(autorange="reversed"),
            title_font=dict(color="#1a1a1a"),
        )
        apply_dark_plotly_theme(tariff_chart)
        st.plotly_chart(tariff_chart, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

with mid_right:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Top Risk Drivers")
    shap_image_bytes = safe_load_shap_image()
    if shap_image_bytes:
        st.image(shap_image_bytes, width="stretch", caption="Feature pressure across the anomaly model")
    else:
        st.warning("SHAP summary image is not available yet.")
    st.markdown("</div>", unsafe_allow_html=True)


st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("Historical Regime Timeline")
selected_sectors = st.multiselect(
    "Select 1-3 sectors",
    options=SECTORS,
    default=["Technology", "Energy"],
    max_selections=3,
)

if selected_sectors:
    try:
        history_payload = load_history(selected_sectors)
        history_df = pd.DataFrame(history_payload["history"])
        if not history_df.empty:
            history_df["timestamp"] = pd.to_datetime(history_df["timestamp"])
            timeline = px.line(
                history_df.sort_values("timestamp"),
                x="timestamp",
                y="risk_score",
                color="sector",
                labels={"timestamp": "Date", "risk_score": "Risk Score", "sector": "Sector"},
                line_shape="linear",
                title="Historical Regime Timeline",
            )
            timeline.update_layout(
                height=430,
                margin=dict(l=10, r=10, t=50, b=10),
                title_font=dict(color="#1a1a1a"),
                legend_font=dict(color="#1a1a1a"),
            )
            timeline.update_traces(line=dict(width=3))
            apply_dark_plotly_theme(timeline)
            st.plotly_chart(timeline, width="stretch")
        else:
            st.info("No historical regime data returned for the selected sectors.")
    except requests.RequestException as exc:
        st.warning(f"Historical regime timeline is temporarily unavailable: {exc}")
else:
    st.info("Select at least one sector to view the historical regime timeline.")
st.markdown("</div>", unsafe_allow_html=True)


bottom_left, bottom_right = st.columns([1.05, 0.95])

with bottom_left:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Custom Scenario Simulator")
    with st.form("custom_scenario_form"):
        sector_choice = st.selectbox("Sector", options=SECTORS, index=SECTORS.index("Technology"))
        yield_curve = st.slider("Yield Curve", min_value=-2.0, max_value=3.0, value=float(FEATURE_DEFAULTS["yield_curve"]), step=0.05)
        unemployment = st.slider("Unemployment", min_value=2.0, max_value=15.0, value=float(FEATURE_DEFAULTS["unemployment"]), step=0.1)
        cpi = st.number_input("CPI", min_value=100.0, max_value=400.0, value=float(FEATURE_DEFAULTS["cpi"]), step=0.1)
        fed_rate = st.slider("Fed Rate", min_value=0.0, max_value=10.0, value=float(FEATURE_DEFAULTS["fed_rate"]), step=0.05)
        pmi = st.number_input("PMI / Manufacturing Activity Proxy", min_value=0.0, max_value=20000.0, value=float(FEATURE_DEFAULTS["pmi"]), step=1.0)
        retail_sales = st.number_input("Retail Sales", min_value=0.0, max_value=1000000.0, value=float(FEATURE_DEFAULTS["retail_sales"]), step=1000.0)
        tariff_exposure_score = st.slider("Tariff Exposure Score", min_value=0.0, max_value=25.0, value=float(FEATURE_DEFAULTS["tariff_exposure_score"]), step=0.1)
        simulate = st.form_submit_button("Simulate Regime Shock")
    st.markdown("</div>", unsafe_allow_html=True)

with bottom_right:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Scenario Readout")
    if simulate:
        payload = {
            "sector": sector_choice,
            "yield_curve": yield_curve,
            "unemployment": unemployment,
            "cpi": cpi,
            "fed_rate": fed_rate,
            "pmi": pmi,
            "retail_sales": retail_sales,
            "tariff_exposure_score": tariff_exposure_score,
        }
        try:
            custom_result = api_post("/risk/custom", payload)
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-title">Simulated Sector</div>
                    <div class="result-sector">{custom_result['sector']}</div>
                    <p><strong>Risk Score:</strong> {custom_result['risk_score']:.2f}</p>
                    <p><strong>Regime Label:</strong> {custom_result['risk_label']}</p>
                    <p><strong>Primary Driver:</strong> {custom_result['primary_driver']}</p>
                    <p><strong>Most Affected Sector:</strong> {custom_result['most_affected_sector']}</p>
                    <p style="margin-top:0.8rem;color:#4b5563 !important;">{custom_result['interpretation']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except requests.RequestException as exc:
            st.error(f"Simulation failed: {exc}")
    else:
        st.info("Set a custom macro scenario and run a simulation to see which sector moves furthest away from historical macro norms.")
    st.markdown("</div>", unsafe_allow_html=True)


st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("Latest Sector Stress Snapshot")
if sector_df.empty:
    st.info("Latest sector stress snapshot is not available.")
else:
    snapshot_df = sector_df[["sector", "risk_score", "risk_label", "primary_driver"]].copy()
    snapshot_df["risk_score"] = snapshot_df["risk_score"].map(lambda value: f"{value:.2f}")
    st.dataframe(snapshot_df, width="stretch", hide_index=True)
with st.expander("Model Context"):
    if model_info is not None:
        st.json(model_info)
    else:
        st.info("Model metadata is not available yet.")
st.markdown("</div>", unsafe_allow_html=True)

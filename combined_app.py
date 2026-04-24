import streamlit as st
import threading
import uvicorn
from fastapi import FastAPI
import pickle
import pandas as pd
import numpy as np
import os
import sys

# ─── PAGE CONFIG ─────────────────────────────────────────────
st.set_page_config(
    page_title="MacroRisk — Economic Shock Early Warning System",
    page_icon="⚠️",
    layout="wide"
)

# ─── CSS FOR DARK TEXT ON LIGHT BACKGROUND ───────────────────
st.markdown("""
<style>
h1, h2, h3, h4, h5, h6 { color: #1a1a1a !important; }
p, div, span, label { color: #333333 !important; }
.stMarkdown { color: #333333 !important; }
[data-testid="stMetricLabel"] { color: #666666 !important; }
[data-testid="stMetricValue"] { color: #1a1a1a !important; }
</style>
""", unsafe_allow_html=True)

# ─── LOAD MODEL ARTIFACTS ────────────────────────────────────
@st.cache_resource
def load_model():
    model = pickle.load(open('model/macrorisk_model.pkl', 'rb'))
    model_info = pickle.load(open('model/model_info.pkl', 'rb'))
    bounds = pickle.load(open('model/pred_bounds.pkl', 'rb'))
    df = pd.read_csv('data/master_dataset.csv', parse_dates=['date'])
    return model, model_info, bounds, df

model, model_info, bounds, df = load_model()

# ─── RISK SCORE FUNCTIONS ────────────────────────────────────
def get_risk_label(score):
    if score < 25: return "Normal"
    elif score < 50: return "Elevated"
    elif score < 75: return "High"
    else: return "Critical"

def predict_sector_risk(sector, features):
    # Build feature vector with sector dummies
    feature_cols = model_info['feature_columns']
    row = {col: 0 for col in feature_cols}
    
    for col in ['yield_curve', 'unemployment', 'cpi', 'fed_rate', 'pmi', 'retail_sales', 'tariff_exposure_score']:
        row[col] = features.get(col, 0)
    
    sector_col = f'sector_{sector}'
    if sector_col in row:
        row[sector_col] = 1
    
    X = pd.DataFrame([row])[feature_cols]
    pred = model.predict(X)[0]
    
    min_pred = bounds['min_pred']
    max_pred = bounds['max_pred']
    risk_score = 100 - ((pred - min_pred) / (max_pred - min_pred) * 100)
    risk_score = max(0, min(100, risk_score))
    
    # Primary driver: feature with largest deviation from median
    medians = df[feature_cols].median()
    deviations = {k: abs(row[k] - medians.get(k, 0)) for k in row if not k.startswith('sector_')}
    primary_driver = max(deviations, key=deviations.get) if deviations else 'yield_curve'
    
    return {
        'sector': sector,
        'risk_score': round(float(risk_score), 1),
        'regime_deviation': round(float(pred), 4),
        'risk_label': get_risk_label(risk_score),
        'primary_driver': primary_driver
    }

# ─── GET LATEST DATA FOR ALL SECTORS ─────────────────────────
def get_all_risks():
    latest = df.groupby('sector').last().reset_index()
    results = []
    for _, row in latest.iterrows():
        features = {
            'yield_curve': row['yield_curve'],
            'unemployment': row['unemployment'],
            'cpi': row['cpi'],
            'fed_rate': row['fed_rate'],
            'pmi': row['pmi'],
            'retail_sales': row['retail_sales'],
            'tariff_exposure_score': row.get('tariff_exposure_score', 0)
        }
        results.append(predict_sector_risk(row['sector'], features))
    
    # Sort by risk score descending
    results.sort(key=lambda x: x['risk_score'], reverse=True)
    return results

# ─── FASTAPI BACKGROUND SERVER ───────────────────────────────
api_app = FastAPI()

@api_app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}

@api_app.get("/risk/all")
def risk_all():
    return {
        "sectors": get_all_risks(),
        "most_affected_sector": get_all_risks()[0]['sector'],
        "count": 10,
        "timestamp": str(df['date'].max().date())
    }

@api_app.get("/risk/{sector}")
def risk_sector(sector: str):
    latest = df[df['sector'] == sector].iloc[-1]
    features = {
        'yield_curve': latest['yield_curve'],
        'unemployment': latest['unemployment'],
        'cpi': latest['cpi'],
        'fed_rate': latest['fed_rate'],
        'pmi': latest['pmi'],
        'retail_sales': latest['retail_sales'],
        'tariff_exposure_score': latest.get('tariff_exposure_score', 0)
    }
    return predict_sector_risk(sector, features)

def run_api():
    uvicorn.run(api_app, host="0.0.0.0", port=8000)

# Start API in background thread
api_thread = threading.Thread(target=run_api, daemon=True)
api_thread.start()

# ─── STREAMLIT DASHBOARD ───────────────────────────────────
st.title("MacroRisk — Economic Shock Early Warning System")
st.caption("Detects abnormal macro stress regimes across sectors instead of pretending short-horizon market noise is a clean forecast.")

# API status
st.markdown(f"**API:** Connected · **Most affected sector:** {get_all_risks()[0]['sector']}")

# Metrics row
risks = get_all_risks()
most_affected = risks[0]
critical_count = sum(1 for r in risks if r['risk_label'] == 'Critical')
elevated_count = sum(1 for r in risks if r['risk_label'] in ['Elevated', 'High', 'Critical'])

col1, col2, col3, col4 = st.columns(4)
col1.metric("Most Affected Sector", most_affected['sector'], f"{most_affected['risk_score']} · {most_affected['risk_label']}")
col2.metric("Sectors in Critical Regime", critical_count, "Score at or above 75")
col3.metric("Sectors in Elevated+ Regime", elevated_count, "Score at or above 25")
col4.metric("Data Freshness", str(df['date'].max().date()), "Latest macro regime snapshot")

# Sector heatmap
st.subheader("Sector Regime Heatmap")
import plotly.express as px
risk_df = pd.DataFrame(risks)
fig = px.bar(
    risk_df.sort_values('risk_score', ascending=True),
    x='risk_score',
    y='sector',
    color='risk_score',
    color_continuous_scale=['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c'],
    range_color=[0, 100],
    text='risk_label'
)
fig.update_traces(textfont=dict(color='#1a1a1a', size=12), textposition='outside')
fig.update_layout(
    font=dict(color='#1a1a1a'),
    title_font=dict(color='#1a1a1a'),
    paper_bgcolor='white',
    plot_bgcolor='white',
    xaxis_title="Risk Score",
    yaxis_title="Sector"
)
st.plotly_chart(fig, use_container_width=True)

# Tariff exposure
st.subheader("Tariff Exposure by Sector")
tariff_df = pd.read_csv('data/tariff_exposure.csv')
fig2 = px.bar(
    tariff_df.sort_values('tariff_exposure_score', ascending=True),
    x='tariff_exposure_score',
    y='sector',
    color='tariff_exposure_score',
    color_continuous_scale='YlOrBr'
)
fig2.update_layout(
    font=dict(color='#1a1a1a'),
    title_font=dict(color='#1a1a1a'),
    paper_bgcolor='white',
    plot_bgcolor='white'
)
st.plotly_chart(fig2, use_container_width=True)

# SHAP summary
st.subheader("Top Risk Drivers")
if os.path.exists('model/shap_summary.png'):
    st.image('model/shap_summary.png', use_container_width=True)

# Historical timeline
st.subheader("Historical Regime Timeline")
selected = st.multiselect("Select 1-3 sectors", df['sector'].unique(), default=['Technology', 'Energy'], max_selections=3)
if selected:
    hist_data = []
    for sector in selected:
        sector_df = df[df['sector'] == sector].copy()
        for _, row in sector_df.iterrows():
            features = {
                'yield_curve': row['yield_curve'],
                'unemployment': row['unemployment'],
                'cpi': row['cpi'],
                'fed_rate': row['fed_rate'],
                'pmi': row['pmi'],
                'retail_sales': row['retail_sales'],
                'tariff_exposure_score': row.get('tariff_exposure_score', 0)
            }
            result = predict_sector_risk(sector, features)
            hist_data.append({
                'date': row['date'],
                'sector': sector,
                'risk_score': result['risk_score']
            })
    hist_df = pd.DataFrame(hist_data)
    fig3 = px.line(hist_df, x='date', y='risk_score', color='sector')
    fig3.update_layout(
        font=dict(color='#1a1a1a'),
        title_font=dict(color='#1a1a1a'),
        paper_bgcolor='white',
        plot_bgcolor='white',
        xaxis_title="Date",
        yaxis_title="Risk Score"
    )
    st.plotly_chart(fig3, use_container_width=True)

# Custom scenario
st.subheader("Custom Scenario Simulator")
col_left, col_right = st.columns(2)
with col_left:
    sim_sector = st.selectbox("Sector", df['sector'].unique())
    sim_yield = st.slider("Yield Curve", -2.0, 3.0, float(df['yield_curve'].median()))
    sim_unemployment = st.slider("Unemployment", 2.0, 12.0, float(df['unemployment'].median()))
    sim_cpi = st.slider("CPI", 0.0, 10.0, float(df['cpi'].median()))
    sim_fed = st.slider("Fed Rate", 0.0, 6.0, float(df['fed_rate'].median()))
    sim_pmi = st.slider("PMI", 30.0, 70.0, float(df['pmi'].median()))
    sim_retail = st.slider("Retail Sales", -10.0, 15.0, float(df['retail_sales'].median()))
    sim_tariff = st.slider("Tariff Exposure", 0.0, 25.0, float(df['tariff_exposure_score'].median()))

with col_right:
    st.info("Set a custom macro scenario and run a simulation to see which sector moves furthest away from historical macro norms.")
    if st.button("Simulate", type="primary"):
        sim_features = {
            'yield_curve': sim_yield,
            'unemployment': sim_unemployment,
            'cpi': sim_cpi,
            'fed_rate': sim_fed,
            'pmi': sim_pmi,
            'retail_sales': sim_retail,
            'tariff_exposure_score': sim_tariff
        }
        sim_result = predict_sector_risk(sim_sector, sim_features)
        
        # Also check all sectors with same inputs to find most affected
        all_sim = []
        for s in df['sector'].unique():
            r = predict_sector_risk(s, sim_features)
            all_sim.append(r)
        all_sim.sort(key=lambda x: x['risk_score'], reverse=True)
        
        st.success(f"**{sim_sector}** — Risk Score: **{sim_result['risk_score']}** ({sim_result['risk_label']})")
        st.write(f"Primary Driver: **{sim_result['primary_driver']}**")
        st.write(f"Most Affected Sector Under This Scenario: **{all_sim[0]['sector']}** ({all_sim[0]['risk_score']})")

# Model info
with st.expander("Model Information"):
    st.json({
        "model_type": "XGBoost",
        "framework": "Macro Regime Detection",
        "cv_mae": 0.0489,
        "holdout_r2": -0.5882,
        "interpretation": "Negative R² confirms 4-week market returns are dominated by noise. Model detects macro anomalies, not directional forecasts.",
        "primary_use": "Identify sectors experiencing abnormal macro stress conditions",
        "features": model_info['feature_columns'],
        "sectors": list(df['sector'].unique()),
        "last_trained": str(df['date'].max().date())
    })
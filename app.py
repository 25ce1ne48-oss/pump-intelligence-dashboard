import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="Pump Intelligence | Pump A", page_icon="⚙️", layout="wide")

# ---------- THEME ----------
st.markdown("""
<style>
.stApp {background: #0b1220; color: #e8eef8;}
[data-testid="stSidebar"] {background: #111c2e;}
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
h1,h2,h3 {color: #f4f7fb;}
.kpi {background: linear-gradient(135deg,#17263d,#122033); border:1px solid #263b57;
      padding:18px 20px; border-radius:14px; min-height:112px;}
.kpi-label {color:#9fb2ca; font-size:0.82rem; text-transform:uppercase; letter-spacing:.08em;}
.kpi-value {color:#f7fbff; font-size:1.8rem; font-weight:750; margin-top:6px;}
.kpi-note {color:#8fa5c0; font-size:.78rem; margin-top:3px;}
.section-note {color:#9fb2ca; font-size:.92rem;}
div[data-testid="stMetric"] {background:#142238; border:1px solid #263b57; padding:12px; border-radius:12px;}
div[data-testid="stAlert"] {border-radius:12px;}
</style>
""", unsafe_allow_html=True)

COLORS = ["#36c2a5", "#58a6ff", "#f5b84b", "#ed7892", "#a78bfa"]

def load_data(file):
    raw = pd.read_csv(file)
    required = {"date", "operating_hours", "energy_reading", "energy_unit"}
    missing_cols = required - set(raw.columns)
    if missing_cols:
        st.error(f"CSV is missing required columns: {', '.join(sorted(missing_cols))}")
        st.stop()
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df["operating_hours"] = pd.to_numeric(df["operating_hours"], errors="coerce")
    df["energy_reading"] = pd.to_numeric(df["energy_reading"], errors="coerce")
    if "operator_note" not in df.columns:
        df["operator_note"] = ""
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()
    unit = df["energy_unit"].astype(str).str.strip().str.lower()
    df["energy_kWh"] = np.where(unit.eq("wh"), df["energy_reading"] / 1000,
                         np.where(unit.eq("kwh"), df["energy_reading"], np.nan))
    # Documented correction from the operator note in the supplied dataset.
    correction_mask = df["date"].eq(pd.Timestamp("2026-10-16")) & df["operating_hours"].eq(73.0)
    correction_count = int(correction_mask.sum())
    df.loc[correction_mask, "operating_hours"] = 7.3
    df = df.sort_values("date")
    df["energy_per_hour"] = df["energy_kWh"] / df["operating_hours"].replace(0, np.nan)
    df["moving_avg_7d"] = df["energy_kWh"].rolling(7, min_periods=7).mean()
    df["week_start"] = df["date"] - pd.to_timedelta(df["date"].dt.weekday, unit="D")
    df["week_label"] = df["week_start"].dt.strftime("%d %b")
    return raw, df, duplicate_count, correction_count

def iqr_limits(series):
    s = series.dropna()
    if len(s) == 0:
        return np.nan, np.nan, np.nan, np.nan
    q1, q3 = s.quantile(.25), s.quantile(.75)
    iqr = q3-q1
    return q1, q3, q1-1.5*iqr, q3+1.5*iqr

def kpi(label, value, note=""):
    st.markdown(f"""<div class="kpi"><div class="kpi-label">{label}</div>
    <div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>""",
    unsafe_allow_html=True)

st.title("⚙️ PUMP INTELLIGENCE")
st.markdown("### Smart Pump Energy & Performance Analytics")
st.markdown('<p class="section-note">Pump A · Operational monitoring · Energy efficiency · Anomaly detection</p>', unsafe_allow_html=True)

with st.sidebar:
    st.header("CONTROL PANEL")
    uploaded = st.file_uploader("Upload pump CSV (optional)", type=["csv"])
    default_path = Path(__file__).parent / "SIP Pump A.csv"
    if uploaded is not None:
        source = uploaded
    elif default_path.exists():
        source = default_path
    else:
        st.warning("Upload the supplied CSV to begin.")
        st.stop()
    st.caption("The dashboard uses the supplied CSV and applies only documented corrections.")

raw, data, duplicate_count, correction_count = load_data(source)
min_date, max_date = data["date"].min().date(), data["date"].max().date()
date_range = st.date_input("Observation period", value=(min_date, max_date),
                           min_value=min_date, max_value=max_date)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date
filtered = data[(data.date.dt.date >= start_date) & (data.date.dt.date <= end_date)].copy()
if filtered.empty:
    st.warning("No records in the selected date range.")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "01  OVERVIEW", "02  PERFORMANCE", "03  ANOMALIES", "04  TIME SERIES", "05  INSIGHTS"
])

# ---------- OVERVIEW ----------
with tab1:
    st.subheader("Executive overview")
    energy_total = filtered["energy_kWh"].sum()
    hours_total = filtered["operating_hours"].sum()
    energy_mean = filtered["energy_kWh"].mean()
    intensity_weighted = energy_total / hours_total if hours_total else np.nan
    c = st.columns(4)
    with c[0]: kpi("Total energy", f"{energy_total:,.1f} kWh", "Sum of available daily readings")
    with c[1]: kpi("Operating hours", f"{hours_total:,.1f} h", "Sum of available run-hour readings")
    with c[2]: kpi("Average daily energy", f"{energy_mean:,.1f} kWh", "Mean of available daily readings")
    with c[3]: kpi("Weighted energy intensity", f"{intensity_weighted:,.2f} kWh/h" if pd.notna(intensity_weighted) else "N/A", "Total kWh ÷ total operating hours")

    st.markdown("#### Daily energy consumption")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=filtered.date, y=filtered.energy_kWh, name="Daily energy",
                         marker_color="#36c2a5", opacity=.78))
    fig.add_trace(go.Scatter(x=filtered.date, y=filtered.moving_avg_7d, name="7-day moving average",
                             line=dict(color="#f5b84b", width=3)))
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=390, margin=dict(l=10,r=10,t=35,b=10), yaxis_title="Energy (kWh)",
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, use_container_width=True)
    left, right = st.columns(2)
    with left:
        weekly = filtered.groupby("week_start", as_index=False)["energy_kWh"].sum(min_count=1)
        weekly["week"] = weekly.week_start.dt.strftime("%d %b %Y")
        f = px.bar(weekly, x="week", y="energy_kWh", title="Weekly energy consumption",
                   labels={"week":"Week starting","energy_kWh":"Energy (kWh)"}, color_discrete_sequence=["#58a6ff"])
        f.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=330)
        st.plotly_chart(f, use_container_width=True)
    with right:
        valid = filtered[["operating_hours","energy_kWh"]].dropna()
        corr = valid.corr().iloc[0,1] if len(valid) > 1 else np.nan
        st.markdown("#### Data health")
        st.metric("Records after duplicate removal", f"{len(data)}")
        st.metric("Duplicate rows removed", f"{duplicate_count}")
        st.metric("Missing operating-hour readings", f"{data.operating_hours.isna().sum()}")
        st.metric("Missing energy readings", f"{data.energy_kWh.isna().sum()}")
        st.metric("Hours–energy correlation", f"{corr:.3f}" if pd.notna(corr) else "N/A")

# ---------- PERFORMANCE ----------
with tab2:
    st.subheader("Operational performance")
    valid = filtered.dropna(subset=["operating_hours","energy_kWh"])
    corr = valid["operating_hours"].corr(valid["energy_kWh"]) if len(valid)>1 else np.nan
    a,b,c = st.columns(3)
    a.metric("Pearson correlation", f"{corr:.3f}" if pd.notna(corr) else "N/A")
    b.metric("Average energy intensity", f"{filtered.energy_per_hour.mean():.2f} kWh/h" if filtered.energy_per_hour.notna().any() else "N/A")
    c.metric("Peak energy intensity", f"{filtered.energy_per_hour.max():.2f} kWh/h" if filtered.energy_per_hour.notna().any() else "N/A")
    fig = px.scatter(valid, x="operating_hours", y="energy_kWh", color="energy_kWh",
                     hover_data={"date":True,"operator_note":True}, color_continuous_scale="Tealgrn",
                     title="Operating hours vs daily energy consumption",
                     labels={"operating_hours":"Operating hours (h)","energy_kWh":"Energy consumption (kWh)"})
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=420)
    st.plotly_chart(fig, use_container_width=True)
    st.info("Interpretation: a correlation close to +1 indicates a strong positive linear relationship. Correlation does not prove that operating hours are the only cause of energy use.")
    st.markdown("#### Energy intensity by day")
    f = px.line(filtered, x="date", y="energy_per_hour", markers=True,
                labels={"date":"Date","energy_per_hour":"kWh per operating hour"},
                title="Daily energy consumed per operating hour")
    f.update_traces(line_color="#a78bfa")
    f.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=330)
    st.plotly_chart(f, use_container_width=True)
    st.caption("Energy intensity is undefined on zero-hour shutdown days and on days with missing readings.")

# ---------- ANOMALIES ----------
with tab3:
    st.subheader("Anomaly detection — IQR method")
    st.markdown("An IQR flag means a value is statistically unusual; it does not automatically mean the reading is wrong.")
    for col, label in [("operating_hours","Operating hours"),("energy_kWh","Energy consumption")]:
        q1,q3,low,high = iqr_limits(filtered[col])
        st.markdown(f"#### {label}")
        x1,x2,x3,x4 = st.columns(4)
        x1.metric("Q1", f"{q1:.2f}" if pd.notna(q1) else "N/A")
        x2.metric("Q3", f"{q3:.2f}" if pd.notna(q3) else "N/A")
        x3.metric("Lower fence", f"{low:.2f}" if pd.notna(low) else "N/A")
        x4.metric("Upper fence", f"{high:.2f}" if pd.notna(high) else "N/A")
        vals = filtered[col].dropna()
        fig = go.Figure()
        fig.add_trace(go.Box(y=vals, name=label, boxpoints="outliers",
                             marker_color="#58a6ff", line_color="#36c2a5"))
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          height=280, margin=dict(l=10,r=10,t=20,b=10))
        st.plotly_chart(fig, use_container_width=True)
        mask = (filtered[col] < low) | (filtered[col] > high)
        flagged = filtered.loc[mask, ["date",col,"operator_note"]].copy()
        if flagged.empty:
            st.success("No IQR outliers in the selected period.")
        else:
            flagged["date"] = flagged.date.dt.strftime("%d %b %Y")
            st.dataframe(flagged.rename(columns={col:label}), use_container_width=True, hide_index=True)

# ---------- TIME SERIES ----------
with tab4:
    st.subheader("Time-series intelligence")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=filtered.date,y=filtered.energy_kWh,mode="lines+markers",
                             name="Daily energy",line=dict(color="#58a6ff",width=2)))
    fig.add_trace(go.Scatter(x=filtered.date,y=filtered.moving_avg_7d,mode="lines",
                             name="7-day moving average",line=dict(color="#f5b84b",width=3)))
    fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      height=420,yaxis_title="Energy (kWh)")
    st.plotly_chart(fig,use_container_width=True)
    weekly = filtered.groupby("week_start",as_index=False).agg(weekly_energy=("energy_kWh",lambda x:x.sum(min_count=1)))
    if weekly.weekly_energy.notna().any():
        hi = weekly.loc[weekly.weekly_energy.idxmax()]
        lo = weekly.loc[weekly.weekly_energy.idxmin()]
        x,y = st.columns(2)
        x.metric("Highest week", f"{hi.weekly_energy:.1f} kWh", f"Week starting {hi.week_start:%d %b %Y}")
        y.metric("Lowest week", f"{lo.weekly_energy:.1f} kWh", f"Week starting {lo.week_start:%d %b %Y}")
    st.markdown("#### Weekly totals")
    weekly["Week starting"] = weekly.week_start.dt.strftime("%d %b %Y")
    st.dataframe(weekly[["Week starting","weekly_energy"]].rename(columns={"weekly_energy":"Energy (kWh)"}),
                 use_container_width=True,hide_index=True)

# ---------- INSIGHTS ----------
with tab5:
    st.subheader("Insights & data-driven recommendations")
    maxrow = filtered.loc[filtered.energy_kWh.idxmax()] if filtered.energy_kWh.notna().any() else None
    if maxrow is not None:
        st.markdown(f"### Highest recorded daily consumption: **{maxrow.energy_kWh:.1f} kWh**")
        st.write(f"Date: {maxrow.date:%d %B %Y} · Operating hours: {maxrow.operating_hours:.1f} h")
        if pd.notna(maxrow.operator_note) and str(maxrow.operator_note).strip():
            st.info(f"Operator note: {maxrow.operator_note}")
    st.markdown("#### Three practical recommendations")
    st.markdown("""
    **1. Investigate high-consumption operating events.**  
    Review extended pumping days such as 22 October 2026. Compare the operating schedule, tank-cleaning requirements and actual demand before changing the schedule.

    **2. Track energy intensity, not only total kWh.**  
    Monitor kWh per operating hour weekly. A sustained rise can indicate changing load conditions, throttling, leakage, wear or maintenance needs; verify with flow, pressure and maintenance data before concluding the cause.

    **3. Introduce routine monitoring and data-quality checks.**  
    Record meter units consistently, verify missing readings, document shutdowns and review IQR flags. This makes energy comparisons reliable and helps maintenance staff spot unusual operation early.
    """)
    st.markdown("#### Data preparation log")
    log = pd.DataFrame([
        ["Original records",len(raw),"CSV rows before cleaning"],
        ["Duplicate rows removed",duplicate_count,"Exact duplicate records"],
        ["Records after duplicate removal",len(data),"Rows retained"],
        ["Missing operating hours",int(data.operating_hours.isna().sum()),"Not imputed"],
        ["Missing energy readings",int(data.energy_kWh.isna().sum()),"Not imputed"],
        ["Wh readings converted",int(raw.energy_unit.astype(str).str.lower().eq("wh").sum()),"Divided by 1,000"],
        ["Documented hour correction",correction_count,"73.0 h changed to 7.3 h per operator note"],
    ],columns=["Check","Count","Action / explanation"])
    st.dataframe(log,use_container_width=True,hide_index=True)
    st.caption("No missing operating-hour or energy values are invented. Totals and averages use available values.")

st.markdown("---")
st.caption("PUMP INTELLIGENCE · Academic data analytics project · Pump A · Python / Pandas / Plotly / Streamlit")

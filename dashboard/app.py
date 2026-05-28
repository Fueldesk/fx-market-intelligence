"""
FX Market Intelligence System — Streamlit Dashboard
====================================================
Author : Shelby Bearden
Purpose: Professional-grade FX market analysis platform combining
         technical indicators, risk metrics, ML directional signals,
         and macroeconomic overlays into a single interactive interface.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

from src.data_fetcher import fetch_all
from src.analysis import (
    compute_all_indicators, compute_risk_scorecard, compute_returns,
    momentum_score, detect_volatility_regime, rolling_correlation
)
from src.models import run_all_models, monte_carlo_simulation

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FX Intelligence System | Shelby Bearden",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS — Professional Dark Theme ──────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stMetric { background-color: #1c2333; border-radius: 8px; padding: 12px; }
    .stMetric label { color: #8b9bbf !important; font-size: 0.78rem !important; }
    .stMetric .metric-value { color: #e8eaf6 !important; }
    div[data-testid="metric-container"] {
        background-color: #1c2333;
        border: 1px solid #2d3748;
        border-radius: 8px;
        padding: 14px 18px;
    }
    .section-header {
        color: #7c9eff;
        font-size: 1.1rem;
        font-weight: 600;
        border-bottom: 1px solid #2d3748;
        padding-bottom: 6px;
        margin-bottom: 16px;
        margin-top: 8px;
    }
    .signal-bullish  { color: #48bb78; font-weight: 700; }
    .signal-bearish  { color: #fc8181; font-weight: 700; }
    .signal-neutral  { color: #f6ad55; font-weight: 700; }
    .sidebar-label   { color: #8b9bbf; font-size: 0.85rem; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Colour palette ─────────────────────────────────────────────────────────────
COLORS = {
    "primary":   "#7c9eff",
    "green":     "#48bb78",
    "red":       "#fc8181",
    "amber":     "#f6ad55",
    "bg":        "#0e1117",
    "card":      "#1c2333",
    "border":    "#2d3748",
    "text":      "#e8eaf6",
    "muted":     "#8b9bbf",
}
PAIR_COLORS = px.colors.qualitative.Plotly

# ── Data Loading ───────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def load_data():
    return fetch_all(period="2y")

@st.cache_data(ttl=3600, show_spinner=False)
def load_models(close_prices_json):
    close_prices = pd.read_json(close_prices_json)
    return run_all_models(close_prices)

# ── Helper ─────────────────────────────────────────────────────────────────────
def plotly_layout(title="", height=420):
    return dict(
        title=dict(text=title, font=dict(color=COLORS["text"], size=14)),
        paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["card"],
        font=dict(color=COLORS["muted"], size=11),
        margin=dict(l=50, r=30, t=45, b=40),
        height=height,
        xaxis=dict(gridcolor=COLORS["border"], showgrid=True, zeroline=False),
        yaxis=dict(gridcolor=COLORS["border"], showgrid=True, zeroline=False),
        legend=dict(bgcolor=COLORS["card"], bordercolor=COLORS["border"],
                    borderwidth=1, font=dict(size=10)),
    )

def signal_badge(signal: str) -> str:
    cls = {"Bullish": "signal-bullish", "Bearish": "signal-bearish"}.get(signal, "signal-neutral")
    icon = {"Bullish": "▲", "Bearish": "▼"}.get(signal, "◆")
    return f'<span class="{cls}">{icon} {signal}</span>'

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📈 FX Intelligence")
    st.markdown(f"<span class='sidebar-label'>Last updated: {datetime.now().strftime('%b %d, %Y %H:%M')}</span>",
                unsafe_allow_html=True)
    st.divider()

    st.markdown("**Display Settings**")
    selected_pairs = st.multiselect(
        "FX Pairs",
        ["EUR/USD","GBP/USD","USD/JPY","AUD/USD","USD/CHF","USD/CAD","NZD/USD","USD/MXN"],
        default=["EUR/USD","GBP/USD","USD/JPY","AUD/USD"],
    )
    lookback_days = st.select_slider(
        "Chart Lookback",
        options=[30, 60, 90, 180, 365, 730],
        value=365,
    )
    st.divider()

    run_ml = st.toggle("Enable ML Signals", value=True,
                       help="Runs gradient boosting directional model. ~30s on first load.")
    run_mc_pair = st.selectbox(
        "Monte Carlo Pair",
        options=["EUR/USD","GBP/USD","USD/JPY","AUD/USD"],
    )
    mc_days = st.slider("MC Forecast Horizon (days)", 10, 90, 30)
    st.divider()

    st.markdown("""
    <span class='sidebar-label'>
    Built by <b>Shelby Bearden</b><br>
    FX trader · Data analyst · AI practitioner<br><br>
    Stack: Python · Streamlit · Plotly · scikit-learn · yfinance
    </span>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
with st.spinner("Fetching live market data..."):
    data = load_data()

close_all  = data["close"]
ohlc_all   = data["ohlc"]
macro      = data["macro"]

if not selected_pairs:
    st.warning("Select at least one FX pair in the sidebar.")
    st.stop()

close = close_all[[p for p in selected_pairs if p in close_all.columns]]
close = close.iloc[-lookback_days:]
returns = compute_returns(close)

# ══════════════════════════════════════════════════════════════════════════════
# HEADER KPI ROW
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("# FX Market Intelligence System")
st.markdown(f"<span style='color:{COLORS['muted']}'>Live market analysis · {len(selected_pairs)} pairs monitored · Data via Yahoo Finance & FRED</span>",
            unsafe_allow_html=True)
st.divider()

kpi_cols = st.columns(len(selected_pairs))
for i, pair in enumerate(selected_pairs):
    if pair not in close_all.columns:
        continue
    s = close_all[pair].dropna()
    price     = s.iloc[-1]
    chg_1d    = (s.iloc[-1] / s.iloc[-2] - 1) * 100 if len(s) > 1 else 0
    chg_5d    = (s.iloc[-1] / s.iloc[-6] - 1) * 100 if len(s) > 5 else 0
    arrow     = "↑" if chg_1d >= 0 else "↓"
    color_str = COLORS["green"] if chg_1d >= 0 else COLORS["red"]
    with kpi_cols[i]:
        st.metric(
            label=pair,
            value=f"{price:.5f}",
            delta=f"{chg_1d:+.3f}% (1D)  |  {chg_5d:+.3f}% (5D)",
        )

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# TAB LAYOUT
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Price & Technicals",
    "⚠️ Risk Metrics",
    "🔗 Correlation",
    "🤖 ML Signals",
    "🎲 Monte Carlo",
    "🌍 Macro Overlay",
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — PRICE & TECHNICALS
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    pair_sel = st.selectbox("Select Pair for Technical Analysis", selected_pairs, key="tech_pair")

    if pair_sel in close_all.columns and pair_sel in ohlc_all:
        ohlc = ohlc_all[pair_sel].iloc[-lookback_days:]
        s    = close_all[pair_sel].dropna().iloc[-lookback_days:]

        # ── OHLC Candlestick + Bollinger Bands ──
        from src.analysis import compute_bollinger_bands, compute_rsi, compute_macd

        bb   = compute_bollinger_bands(s)
        rsi  = compute_rsi(s)
        macd_df = compute_macd(s)

        fig = make_subplots(rows=3, cols=1,
                            row_heights=[0.55, 0.22, 0.23],
                            shared_xaxes=True,
                            vertical_spacing=0.03,
                            subplot_titles=("", "RSI (14)", "MACD (12,26,9)"))

        # Candlestick
        fig.add_trace(go.Candlestick(
            x=ohlc.index, open=ohlc["Open"], high=ohlc["High"],
            low=ohlc["Low"], close=ohlc["Close"],
            name=pair_sel,
            increasing=dict(fillcolor=COLORS["green"], line=dict(color=COLORS["green"])),
            decreasing=dict(fillcolor=COLORS["red"],   line=dict(color=COLORS["red"])),
        ), row=1, col=1)

        # Bollinger Bands
        for band, dash, alpha in [("upper","dash",0.3),("middle","solid",0.5),("lower","dash",0.3)]:
            fig.add_trace(go.Scatter(x=bb.index, y=bb[band], name=f"BB {band}",
                                     line=dict(color=COLORS["primary"], dash=dash, width=1),
                                     opacity=alpha), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=list(bb.index) + list(bb.index[::-1]),
            y=list(bb["upper"]) + list(bb["lower"][::-1]),
            fill="toself", fillcolor="rgba(124,158,255,0.07)",
            line=dict(width=0), name="BB Band", showlegend=False,
        ), row=1, col=1)

        # RSI
        fig.add_trace(go.Scatter(x=rsi.index, y=rsi, name="RSI",
                                  line=dict(color=COLORS["amber"], width=1.5)), row=2, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color=COLORS["red"],   row=2, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color=COLORS["green"], row=2, col=1)

        # MACD
        colors_hist = [COLORS["green"] if v >= 0 else COLORS["red"] for v in macd_df["histogram"]]
        fig.add_trace(go.Bar(x=macd_df.index, y=macd_df["histogram"],
                              marker_color=colors_hist, name="Histogram", opacity=0.7), row=3, col=1)
        fig.add_trace(go.Scatter(x=macd_df.index, y=macd_df["macd"], name="MACD",
                                  line=dict(color=COLORS["primary"], width=1.5)), row=3, col=1)
        fig.add_trace(go.Scatter(x=macd_df.index, y=macd_df["signal"], name="Signal",
                                  line=dict(color=COLORS["amber"], width=1.2, dash="dash")), row=3, col=1)

        layout = plotly_layout(f"{pair_sel} — Candlestick + Bollinger Bands + RSI + MACD", height=680)
        layout.update(xaxis_rangeslider_visible=False)
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True)

        # ── Momentum Table ──
        st.markdown("<div class='section-header'>Multi-Period Momentum</div>", unsafe_allow_html=True)
        mom = momentum_score(close_all[[p for p in selected_pairs if p in close_all.columns]])
        st.dataframe(
            mom.style
                .format("{:.4f}%")
                .background_gradient(cmap="RdYlGn", axis=None),
            use_container_width=True,
        )

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — RISK METRICS
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("<div class='section-header'>Risk Scorecard — All Selected Pairs</div>",
                unsafe_allow_html=True)

    risk_df = compute_risk_scorecard(
        close_all[[p for p in selected_pairs if p in close_all.columns]]
    )

    def color_sharpe(val):
        if val > 1:   return f"color: {COLORS['green']}"
        if val > 0:   return f"color: {COLORS['amber']}"
        return f"color: {COLORS['red']}"

    def color_drawdown(val):
        if val > -5:  return f"color: {COLORS['green']}"
        if val > -15: return f"color: {COLORS['amber']}"
        return f"color: {COLORS['red']}"

    styled = (risk_df.style
              .applymap(color_sharpe, subset=["Sharpe (1Y)", "Sortino (1Y)"])
              .applymap(color_drawdown, subset=["Max Drawdown %"])
              .format({
                  "Sharpe (1Y)":        "{:.3f}",
                  "Sortino (1Y)":       "{:.3f}",
                  "Ann. Volatility %":  "{:.2f}%",
                  "Max Drawdown %":     "{:.2f}%",
                  "VaR 95% (daily %)":  "{:.4f}%",
                  "CVaR 95% (daily %)": "{:.4f}%",
                  "Skewness":           "{:.4f}",
                  "Kurtosis":           "{:.4f}",
              }))
    st.dataframe(styled, use_container_width=True)

    # ── Drawdown Chart ──
    st.markdown("<div class='section-header'>Drawdown Series</div>", unsafe_allow_html=True)
    fig2 = go.Figure()
    for i, pair in enumerate(selected_pairs):
        if pair not in close_all.columns:
            continue
        from src.analysis import max_drawdown
        dd_data = max_drawdown(close_all[pair].dropna().iloc[-lookback_days:])
        dd_series = dd_data["drawdown_series"]
        fig2.add_trace(go.Scatter(
            x=dd_series.index, y=dd_series * 100,
            name=pair, fill="tozeroy",
            line=dict(color=PAIR_COLORS[i % len(PAIR_COLORS)], width=1.5),
            fillcolor=f"rgba({int(PAIR_COLORS[i % len(PAIR_COLORS)][1:3],16)},"
                      f"{int(PAIR_COLORS[i % len(PAIR_COLORS)][3:5],16)},"
                      f"{int(PAIR_COLORS[i % len(PAIR_COLORS)][5:7],16)},0.15)",
        ))
    fig2.update_layout(**plotly_layout("Drawdown from Peak (%)", height=380))
    st.plotly_chart(fig2, use_container_width=True)

    # ── Volatility Regime ──
    st.markdown("<div class='section-header'>Volatility Regime — EUR/USD</div>",
                unsafe_allow_html=True)
    base_pair = "EUR/USD" if "EUR/USD" in close_all.columns else selected_pairs[0]
    ret_s = compute_returns(close_all[[base_pair]])[base_pair].dropna().iloc[-lookback_days:]
    regime = detect_volatility_regime(ret_s)
    roll_vol = ret_s.rolling(20).std() * np.sqrt(252) * 100

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=roll_vol.index, y=roll_vol,
                               name="20D Rolling Vol (%)", line=dict(color=COLORS["primary"], width=2)))
    for reg, col in [("High Vol", COLORS["red"]), ("Med Vol", COLORS["amber"]), ("Low Vol", COLORS["green"])]:
        mask = regime == reg
        fig3.add_trace(go.Scatter(
            x=roll_vol.index[mask], y=roll_vol[mask],
            mode="markers", name=reg,
            marker=dict(color=col, size=4, opacity=0.6),
        ))
    fig3.update_layout(**plotly_layout(f"{base_pair} — Annualized Rolling Volatility with Regime Labels", height=380))
    st.plotly_chart(fig3, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — CORRELATION
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("<div class='section-header'>Full Correlation Matrix (Selected Pairs)</div>",
                unsafe_allow_html=True)
    corr_returns = compute_returns(close_all[[p for p in selected_pairs if p in close_all.columns]]).dropna()
    corr_matrix  = corr_returns.corr()

    fig4 = go.Figure(go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns.tolist(),
        y=corr_matrix.index.tolist(),
        colorscale="RdBu", zmid=0,
        text=[[f"{v:.3f}" for v in row] for row in corr_matrix.values],
        texttemplate="%{text}",
        colorbar=dict(tickfont=dict(color=COLORS["muted"])),
    ))
    fig4.update_layout(**plotly_layout("Return Correlation Matrix", height=480))
    st.plotly_chart(fig4, use_container_width=True)

    st.markdown("<div class='section-header'>Rolling 60-Day Correlation vs EUR/USD</div>",
                unsafe_allow_html=True)
    if "EUR/USD" in selected_pairs and len(selected_pairs) > 1:
        fig5 = go.Figure()
        for i, pair in enumerate(selected_pairs):
            if pair == "EUR/USD" or pair not in corr_returns.columns:
                continue
            roll_corr = corr_returns["EUR/USD"].rolling(60).corr(corr_returns[pair])
            fig5.add_trace(go.Scatter(
                x=roll_corr.index, y=roll_corr,
                name=f"EUR/USD vs {pair}",
                line=dict(color=PAIR_COLORS[i % len(PAIR_COLORS)], width=1.8),
            ))
        fig5.add_hline(y=0, line_dash="solid", line_color=COLORS["muted"], line_width=0.8)
        fig5.update_layout(**plotly_layout("Rolling 60D Correlation vs EUR/USD", height=380))
        st.plotly_chart(fig5, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — ML SIGNALS
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    if run_ml:
        with st.spinner("Running ML models (gradient boosting with time-series CV)..."):
            ml_results = load_models(close_all[[p for p in selected_pairs if p in close_all.columns]].to_json())

        st.markdown("<div class='section-header'>5-Day Directional Signals</div>",
                    unsafe_allow_html=True)
        sig_cols = st.columns(len(selected_pairs))
        for i, pair in enumerate(selected_pairs):
            if pair not in ml_results or "error" in ml_results[pair]:
                continue
            res = ml_results[pair]
            sig = res["signal"]["signal"]
            conf = res["signal"]["confidence"]
            cv_acc = res["model_stats"]["cv_accuracy_mean"]
            with sig_cols[i]:
                st.markdown(f"**{pair}**")
                st.markdown(signal_badge(sig), unsafe_allow_html=True)
                st.markdown(f"Confidence: **{conf*100:.1f}%**")
                st.markdown(f"CV Accuracy: **{cv_acc*100:.1f}%**")
                st.divider()
                probas = res["signal"]["probabilities"]
                for label, prob in probas.items():
                    bar_col = COLORS["green"] if label=="Bullish" else (COLORS["red"] if label=="Bearish" else COLORS["amber"])
                    st.markdown(
                        f"<div style='display:flex;justify-content:space-between;margin-bottom:4px'>"
                        f"<span style='color:{COLORS['muted']}'>{label}</span>"
                        f"<span style='color:{bar_col}'>{prob*100:.1f}%</span></div>"
                        f"<div style='background:{COLORS['border']};border-radius:4px;height:6px;margin-bottom:10px'>"
                        f"<div style='background:{bar_col};width:{prob*100:.1f}%;height:6px;border-radius:4px'></div></div>",
                        unsafe_allow_html=True
                    )

        # Feature importance
        st.markdown("<div class='section-header'>Top Predictive Features — EUR/USD</div>",
                    unsafe_allow_html=True)
        if "EUR/USD" in ml_results and "top_features" in ml_results["EUR/USD"]:
            feat_df = pd.Series(ml_results["EUR/USD"]["top_features"]).sort_values(ascending=True)
            fig6 = go.Figure(go.Bar(
                x=feat_df.values, y=feat_df.index,
                orientation="h",
                marker_color=COLORS["primary"],
            ))
            fig6.update_layout(**plotly_layout("Feature Importance (Gradient Boosting)", height=380))
            st.plotly_chart(fig6, use_container_width=True)
    else:
        st.info("Enable ML Signals in the sidebar to run the directional model.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 — MONTE CARLO
# ─────────────────────────────────────────────────────────────────────────────
with tab5:
    st.markdown(f"<div class='section-header'>Monte Carlo Price Simulation — {run_mc_pair} — {mc_days} Day Horizon</div>",
                unsafe_allow_html=True)
    if run_mc_pair in close_all.columns:
        mc_series = close_all[run_mc_pair].dropna()
        mc = monte_carlo_simulation(mc_series, n_simulations=1000, forecast_days=mc_days)

        path_df = mc["paths_df"]
        x_range = list(range(mc_days))

        fig7 = go.Figure()
        fig7.add_trace(go.Scatter(
            x=x_range, y=path_df["p95"],
            line=dict(width=0), name="95th Pct", showlegend=True,
        ))
        fig7.add_trace(go.Scatter(
            x=x_range, y=path_df["p5"],
            fill="tonexty", fillcolor="rgba(124,158,255,0.12)",
            line=dict(width=0), name="5th-95th Band",
        ))
        fig7.add_trace(go.Scatter(
            x=x_range, y=path_df["p75"],
            line=dict(width=0), name="75th Pct", showlegend=False,
        ))
        fig7.add_trace(go.Scatter(
            x=x_range, y=path_df["p25"],
            fill="tonexty", fillcolor="rgba(124,158,255,0.22)",
            line=dict(width=0), name="25th-75th Band",
        ))
        fig7.add_trace(go.Scatter(
            x=x_range, y=path_df["median"],
            name="Median Path", line=dict(color=COLORS["amber"], width=2.5),
        ))
        fig7.add_hline(y=mc["current_price"], line_dash="dot",
                        line_color=COLORS["muted"], line_width=1)
        fig7.update_layout(**plotly_layout(
            f"{run_mc_pair} Monte Carlo — 1,000 Simulations (GBM) — {mc_days} Days", height=460))
        st.plotly_chart(fig7, use_container_width=True)

        # Stats
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Current Price",      f"{mc['current_price']:.5f}")
        m2.metric("Median Forecast",    f"{mc['final_median']:.5f}")
        m3.metric("5th Percentile",     f"{mc['pct5']:.5f}")
        m4.metric("95th Percentile",    f"{mc['pct95']:.5f}")
        st.metric("Probability Above Spot", f"{mc['prob_above_spot']*100:.1f}%",
                  delta="Bullish bias" if mc["prob_above_spot"] > 0.5 else "Bearish bias")

        st.caption(f"Simulation method: Geometric Brownian Motion · {mc['n_simulations']:,} paths · "
                   f"Parameters estimated from trailing 2-year daily returns")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 6 — MACRO OVERLAY
# ─────────────────────────────────────────────────────────────────────────────
with tab6:
    st.markdown("<div class='section-header'>Macroeconomic Indicator Dashboard</div>",
                unsafe_allow_html=True)

    if not macro.empty:
        macro_sel = st.multiselect(
            "Select Indicators",
            macro.columns.tolist(),
            default=macro.columns[:4].tolist(),
        )
        if macro_sel:
            fig8 = make_subplots(rows=len(macro_sel), cols=1, shared_xaxes=True,
                                  vertical_spacing=0.05,
                                  subplot_titles=macro_sel)
            for i, col in enumerate(macro_sel):
                s = macro[col].dropna()
                fig8.add_trace(go.Scatter(
                    x=s.index, y=s, name=col,
                    line=dict(color=PAIR_COLORS[i % len(PAIR_COLORS)], width=1.8),
                ), row=i+1, col=1)
            layout8 = plotly_layout("Macro Indicators — FRED Data", height=160 * len(macro_sel) + 60)
            fig8.update_layout(**layout8)
            st.plotly_chart(fig8, use_container_width=True)

        # Yield Curve
        if "US_2Y_Yield" in macro.columns and "US_10Y_Yield" in macro.columns:
            st.markdown("<div class='section-header'>Yield Curve Spread (10Y − 2Y)</div>",
                        unsafe_allow_html=True)
            spread = macro["US_10Y_Yield"] - macro["US_2Y_Yield"]
            fig9 = go.Figure()
            colors_spread = [COLORS["green"] if v >= 0 else COLORS["red"] for v in spread]
            fig9.add_trace(go.Bar(x=spread.index, y=spread, marker_color=colors_spread, name="10Y-2Y Spread"))
            fig9.add_hline(y=0, line_color=COLORS["muted"], line_width=1)
            fig9.update_layout(**plotly_layout("US Yield Curve Spread — Recession Indicator", height=360))
            st.plotly_chart(fig9, use_container_width=True)
    else:
        st.info("Macro data unavailable. FRED API may be rate-limited on initial load. Refresh in a moment.")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    f"<div style='text-align:center;color:{COLORS['muted']};font-size:0.8rem'>"
    f"FX Market Intelligence System · Shelby Bearden · "
    f"Data: Yahoo Finance, Federal Reserve (FRED) · "
    f"Built with Python, Streamlit, Plotly, scikit-learn"
    f"</div>",
    unsafe_allow_html=True
)

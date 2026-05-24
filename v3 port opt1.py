# ============================================================
# Turkish Portfolio Simulator — v4
# BIST 100 en likit 15 hisse + Gram Altın ETF (GLDTR.IS)
# Ticker kodları Yahoo Finance'te doğrulanmıştır
# Markowitz Two-Fund Separation: Mevduat ↔ Tangency Portfolio
# CML + Tangency görseli, scipy optimizer
# ============================================================

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from scipy.optimize import minimize
import plotly.graph_objects as go
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIGURATION
# Tüm ticker kodları Yahoo Finance'te doğrulanmıştır
# ─────────────────────────────────────────────
RISKY_ASSETS = {
    "ASELS.IS": "Aselsan",
    "GARAN.IS": "Garanti BBVA",
    "ENKAI.IS": "Enka İnşaat",
    "THYAO.IS": "Türk Hava Yolları",
    "KCHOL.IS": "Koç Holding",
    "AKBNK.IS": "Akbank",
    "ISCTR.IS": "İş Bankası",
    "FROTO.IS": "Ford Otosan",
    "BIMAS.IS": "BİM Mağazalar",
    "TUPRS.IS": "Tüpraş",
    "SISE.IS":  "Şişecam",
    "EREGL.IS": "Ereğli Demir Çelik",
    "PGSUS.IS": "Pegasus",
    "TOASO.IS": "Tofaş",
    "GLDTR.IS": "İstanbul Altın ETF",   # GOLD.IS değil — GLDTR.IS doğru kod
}

TICKERS        = list(RISKY_ASSETS.keys())
BENCHMARK      = "XU100.IS"
RISK_FREE_RATE = 0.35   # Yıllık mevduat/hazine faizi
PERIOD         = "1y"
NUM_RANDOM     = 4000

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="BIST Portföy Simülatörü",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=DM+Sans:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #0d0f14; color: #e8e8ec; }
[data-testid="stSidebar"] { background: #13161f !important; border-right: 1px solid #1e2130; }
.metric-card {
    background: linear-gradient(135deg,#161924,#1a1e2e);
    border: 1px solid #252a3d; border-radius: 12px;
    padding: 18px 20px; text-align: center; height: 100%;
}
.metric-label {
    font-size: 10px; font-weight: 600; letter-spacing: 1.5px;
    text-transform: uppercase; color: #6b7299; margin-bottom: 6px;
    font-family: 'IBM Plex Mono', monospace;
}
.metric-value {
    font-size: 24px; font-weight: 700;
    font-family: 'IBM Plex Mono', monospace; color: #e8e8ec;
}
.metric-value.positive { color: #34d988; }
.metric-value.negative { color: #f05b5b; }
.metric-value.neutral  { color: #7b9cfc; }
.metric-value.gold     { color: #f5a623; }
.section-header {
    font-family: 'IBM Plex Mono', monospace; font-size: 11px;
    letter-spacing: 2px; text-transform: uppercase; color: #4a6cf7;
    border-left: 3px solid #4a6cf7; padding-left: 12px; margin: 28px 0 14px 0;
}
.warn-box {
    background: rgba(240,91,91,0.08); border: 1px solid rgba(240,91,91,0.3);
    border-radius: 8px; padding: 10px 14px; margin: 5px 0; font-size: 13px; color: #f7a0a0;
}
.info-box {
    background: rgba(52,217,136,0.06); border: 1px solid rgba(52,217,136,0.25);
    border-radius: 8px; padding: 10px 14px; margin: 5px 0; font-size: 13px; color: #80e8b8;
}
.neutral-box {
    background: rgba(74,108,247,0.07); border: 1px solid rgba(74,108,247,0.25);
    border-radius: 8px; padding: 10px 14px; margin: 5px 0; font-size: 13px; color: #9ab3fc;
}
.gold-box {
    background: rgba(245,166,35,0.07); border: 1px solid rgba(245,166,35,0.3);
    border-radius: 8px; padding: 10px 14px; margin: 5px 0; font-size: 13px; color: #f5d78e;
}
hr { border-color: #1e2130 !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def load_data():
    all_tickers = TICKERS + [BENCHMARK]
    raw = yf.download(all_tickers, period=PERIOD, auto_adjust=True, progress=False)["Close"]
    raw = raw.dropna(how="all")

    available = [t for t in TICKERS if t in raw.columns and raw[t].notna().sum() > 50]
    if BENCHMARK not in raw.columns:
        raise ValueError("XU100.IS (benchmark) verisi indirilemedi.")

    asset_prices = raw[available].dropna()
    bench_prices = raw[BENCHMARK].dropna()
    asset_ret    = asset_prices.pct_change().dropna()
    bench_ret    = bench_prices.pct_change().dropna()
    idx = asset_ret.index.intersection(bench_ret.index)
    return asset_ret.loc[idx], bench_ret.loc[idx], available


# ─────────────────────────────────────────────
# CAPM
# ─────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def compute_capm(asset_ret, bench_ret, available):
    var_m = float(bench_ret.var() * 252)
    E_Rm  = float(bench_ret.mean() * 252)
    betas, capm_ret = {}, {}
    for t in available:
        cov_im      = float(np.cov(asset_ret[t], bench_ret)[0, 1] * 252)
        beta        = cov_im / var_m
        betas[t]    = beta
        capm_ret[t] = RISK_FREE_RATE + beta * (E_Rm - RISK_FREE_RATE)
    cov_matrix = asset_ret[available].cov() * 252
    return betas, capm_ret, cov_matrix, E_Rm


# ─────────────────────────────────────────────
# PORTFOLIO METRICS
# ─────────────────────────────────────────────
def portfolio_metrics(weights, capm_ret, cov_matrix, available):
    w   = np.array(weights)
    ret = float(np.dot(w, [capm_ret[t] for t in available]))
    vol = float(np.sqrt(w @ cov_matrix.values @ w))
    sharpe = (ret - RISK_FREE_RATE) / vol if vol > 0 else 0.0
    return ret, vol, sharpe


# ─────────────────────────────────────────────
# TANGENCY — scipy SLSQP
# ─────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def compute_tangency(_capm_ret, _cov_matrix, _available):
    n = len(_available)

    def neg_sharpe(w):
        r, v, _ = portfolio_metrics(w, _capm_ret, _cov_matrix, _available)
        return -(r - RISK_FREE_RATE) / v if v > 0 else 0.0

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = [(0.0, 1.0)] * n
    best = None
    np.random.seed(42)
    for _ in range(50):
        w0  = np.random.dirichlet(np.ones(n))
        res = minimize(neg_sharpe, w0, method="SLSQP",
                       bounds=bounds, constraints=constraints,
                       options={"ftol": 1e-12, "maxiter": 2000})
        if res.success and (best is None or res.fun < best.fun):
            best = res

    if best is None:
        return None, None, None, None
    w_opt = np.clip(best.x, 0, 1)
    w_opt /= w_opt.sum()
    r, v, s = portfolio_metrics(w_opt.tolist(), _capm_ret, _cov_matrix, _available)
    return w_opt.tolist(), r, v, s


# ─────────────────────────────────────────────
# TWO-FUND SEPARATION
# ─────────────────────────────────────────────
def blended_metrics(alpha, tang_ret, tang_vol):
    blended_ret = (1 - alpha) * RISK_FREE_RATE + alpha * tang_ret
    blended_vol = alpha * tang_vol
    sharpe = (blended_ret - RISK_FREE_RATE) / blended_vol if blended_vol > 0 else 0.0
    return blended_ret, blended_vol, sharpe


# ─────────────────────────────────────────────
# RANDOM PORTFOLIOS
# ─────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def generate_random_portfolios(_capm_ret, _cov_matrix, _available):
    results = {"ret": [], "vol": [], "sharpe": []}
    np.random.seed(0)
    n = len(_available)
    for _ in range(NUM_RANDOM):
        w = np.random.dirichlet(np.ones(n))
        r, v, s = portfolio_metrics(w, _capm_ret, _cov_matrix, _available)
        results["ret"].append(r)
        results["vol"].append(v)
        results["sharpe"].append(s)
    return results


# ─────────────────────────────────────────────
# RISK
# ─────────────────────────────────────────────
def compute_hhi(weights):
    return float(np.sum(np.array(weights) ** 2))

def concentration_warnings(weights, available):
    warns = []
    top2 = sorted(weights, reverse=True)[:2]
    for i, t in enumerate(available):
        if weights[i] > 0.30:
            warns.append(f"⚠️  {t.replace('.IS','')} ağırlığı ({weights[i]:.0%}) — tek varlık eşiği aşıldı.")
    if sum(top2) > 0.60:
        warns.append(f"⚠️  İlk 2 varlık toplamı ({sum(top2):.0%}) — yüksek konsantrasyon.")
    return warns

def interpret(alpha, blended_ret, blended_vol, blended_sharpe, tang_sharpe, hhi, warns):
    lines = []
    eff_n = 1 / hhi if hhi > 0 else 1
    if alpha < 0.20:
        lines.append(f"💰 Portföyünüzün {(1-alpha):.0%}'i mevduatta — çok muhafazakâr profil.")
    elif alpha < 0.60:
        lines.append(f"⚖️  Dengeli karışım: {alpha:.0%} Tangency, {(1-alpha):.0%} mevduat.")
    elif alpha < 1.0:
        lines.append(f"📈 Tangency ağırlıklı karışım ({alpha:.0%}) — büyüme odaklı profil.")
    else:
        lines.append("🔥 %100 Tangency — maksimum riskli varlık pozisyonu.")

    if tang_sharpe and blended_sharpe >= tang_sharpe * 0.98:
        lines.append(f"✅ Sharpe oranınız ({blended_sharpe:.2f}) tangency ile neredeyse özdeş.")
    else:
        lines.append(f"📊 Sharpe: {blended_sharpe:.2f} — mevduat karışımı Sharpe'ı azaltır, bu normaldir (Tangency: {tang_sharpe:.2f if tang_sharpe else 'N/A'}).")

    if eff_n < 3:
        lines.append(f"🟡 Tangency içinde efektif varlık sayısı {eff_n:.1f} — optimizer birkaç hisseye yoğunlaşıyor.")
    else:
        lines.append(f"🟢 Tangency {eff_n:.1f} efektif varlığa yayılmış — iyi çeşitlenme.")
    return lines


# ─────────────────────────────────────────────
# CHART
# ─────────────────────────────────────────────
def build_chart(random_data, tang_ret, tang_vol, tang_sharpe,
                user_ret, user_vol, user_sharpe, alpha):
    fig = go.Figure()

    # Rastgele portföy bulutu
    fig.add_trace(go.Scatter(
        x=random_data["vol"], y=random_data["ret"], mode="markers",
        marker=dict(size=3.5, color=random_data["sharpe"], colorscale="Viridis",
                    opacity=0.45, showscale=True,
                    colorbar=dict(title="Sharpe", thickness=10, len=0.55,
                                  tickfont=dict(color="#8898b8", size=10))),
        name="Rastgele Portföyler",
        hovertemplate="Vol: %{x:.2%}<br>Ret: %{y:.2%}<extra></extra>",
    ))

    if tang_ret is not None:
        # CML çizgisi
        cml_alphas = np.linspace(0, 1.15, 80)
        cml_vols = [a * tang_vol for a in cml_alphas]
        cml_rets = [RISK_FREE_RATE + a * (tang_ret - RISK_FREE_RATE) for a in cml_alphas]
        fig.add_trace(go.Scatter(
            x=cml_vols, y=cml_rets, mode="lines",
            line=dict(color="#f5a623", width=2.5),
            name="Capital Market Line (CML)",
            hovertemplate="CML<br>Vol: %{x:.2%}<br>Ret: %{y:.2%}<extra></extra>",
        ))

        # Mevduat (risk-free) noktası
        fig.add_trace(go.Scatter(
            x=[0], y=[RISK_FREE_RATE], mode="markers+text",
            marker=dict(size=12, color="#ffffff", symbol="circle",
                        line=dict(color="#f5a623", width=2)),
            text=["Mevduat"], textposition="top right",
            textfont=dict(color="#aaaaaa", size=11, family="IBM Plex Mono"),
            name=f"Mevduat (R_f={RISK_FREE_RATE:.0%})",
            hovertemplate=f"Mevduat<br>Vol: 0%<br>Ret: {RISK_FREE_RATE:.0%}<extra></extra>",
        ))

        # Tangency portfolio
        fig.add_trace(go.Scatter(
            x=[tang_vol], y=[tang_ret], mode="markers+text",
            marker=dict(size=20, color="#f5a623", symbol="star",
                        line=dict(color="#fff", width=1.5)),
            text=["Tangency"], textposition="top right",
            textfont=dict(color="#f5a623", size=12, family="IBM Plex Mono"),
            name=f"Tangency Portfolio (Sharpe {tang_sharpe:.2f})",
            hovertemplate=f"Tangency<br>Vol:{tang_vol:.2%}<br>Ret:{tang_ret:.2%}<br>Sharpe:{tang_sharpe:.2f}<extra></extra>",
        ))

    # Kullanıcı noktası (CML üzerinde)
    fig.add_trace(go.Scatter(
        x=[user_vol], y=[user_ret], mode="markers+text",
        marker=dict(size=18, color="#4a6cf7", symbol="diamond",
                    line=dict(color="#fff", width=1.5)),
        text=[f"Portföyünüz ({alpha:.0%} T)"], textposition="top left",
        textfont=dict(color="#7b9cfc", size=11, family="IBM Plex Mono"),
        name=f"Portföyünüz (Sharpe {user_sharpe:.2f})",
        hovertemplate=f"Portföyünüz<br>Vol:{user_vol:.2%}<br>Ret:{user_ret:.2%}<br>Sharpe:{user_sharpe:.2f}<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text="Risk–Getiri Uzayı  ·  Capital Market Line",
                   font=dict(family="IBM Plex Mono", size=13, color="#8898b8"), x=0.01),
        xaxis=dict(title="Yıllık Volatilite", tickformat=".0%",
                   gridcolor="#1a1e2e", linecolor="#252a3d", color="#8898b8", rangemode="tozero"),
        yaxis=dict(title="Yıllık Beklenen Getiri (CAPM)", tickformat=".0%",
                   gridcolor="#1a1e2e", linecolor="#252a3d", color="#8898b8"),
        paper_bgcolor="#0d0f14", plot_bgcolor="#0d0f14",
        legend=dict(bgcolor="#13161f", bordercolor="#252a3d", borderwidth=1,
                    font=dict(color="#8898b8", size=10), x=0.01, y=0.99),
        height=540, margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


# ─────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────
def metric_html(label, value, cls="neutral"):
    return f"""<div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value {cls}">{value}</div>
    </div>"""


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():

    st.markdown("""
    <div style="padding:8px 0 24px 0;">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:10px;letter-spacing:3px;
                    text-transform:uppercase;color:#4a6cf7;margin-bottom:8px;">
            BIST 100 · MARKOWITZ · TWO-FUND SEPARATION
        </div>
        <h1 style="font-family:'DM Sans',sans-serif;font-size:34px;font-weight:700;
                   color:#e8e8ec;margin:0 0 8px 0;line-height:1.1;">Portföy Simülatörü</h1>
        <p style="color:#6b7299;font-size:14px;max-width:700px;margin:0;">
            Markowitz'in <b style="color:#c8cce8;">Two-Fund Separation Teoremi</b>:
            Her yatırımcı parayı <b style="color:#f5a623;">Tangency Portfolio</b>
            ile <b style="color:#ffffff;">mevduat</b> arasında böler.
            Slider ile risk profilinizi, ikinci aşamada ise Tangency içindeki hisse ağırlıklarını seçin.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Veri
    with st.spinner("Yahoo Finance'ten veri çekiliyor…"):
        try:
            asset_ret, bench_ret, available = load_data()
        except Exception as e:
            st.error(f"Veri hatası: {e}")
            st.stop()

    missing = [t for t in TICKERS if t not in available]
    if missing:
        st.warning(f"Şu varlıklar yüklenemedi (otomatik çıkarıldı): {', '.join(missing)}")

    betas, capm_ret, cov_matrix, E_Rm = compute_capm(asset_ret, bench_ret, available)

    with st.spinner("Tangency portfolio hesaplanıyor…"):
        tang_weights, tang_ret, tang_vol, tang_sharpe = compute_tangency(
            capm_ret, cov_matrix, available)

    # ── Sidebar ──────────────────────────────
    with st.sidebar:
        st.markdown("""<div style="font-family:'IBM Plex Mono',monospace;font-size:10px;
            letter-spacing:2px;color:#4a6cf7;text-transform:uppercase;
            margin-bottom:16px;padding-top:8px;">⚙ Portföy Kontrolü</div>""",
            unsafe_allow_html=True)

        st.markdown("""<div style="font-size:12px;color:#8898b8;margin-bottom:4px;">
            <b>Adım 1 — Risk Profili (CML)</b></div>
            <div style="font-size:11px;color:#6b7299;margin-bottom:10px;">
            Mevduat ile Tangency arasında nerede durmak istiyorsunuz?</div>""",
            unsafe_allow_html=True)

        alpha_pct = st.slider("Tangency Ağırlığı (%)", 0, 100, 60, step=5,
            help="0 = tam mevduat (risksiz) · 100 = tam Tangency")
        alpha = alpha_pct / 100.0

        st.markdown(f"""<div style="display:flex;justify-content:space-between;
            font-size:12px;font-family:'IBM Plex Mono',monospace;margin:8px 0 16px 0;">
            <span style="color:#fff;">Mevduat: <b>{(1-alpha):.0%}</b></span>
            <span style="color:#f5a623;">Tangency: <b>{alpha:.0%}</b></span></div>""",
            unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("""<div style="font-size:12px;color:#8898b8;margin-bottom:4px;">
            <b>Adım 2 — Tangency İçi Ağırlıklar</b></div>
            <div style="font-size:11px;color:#6b7299;margin-bottom:10px;">
            Optimizer çıktısını manuel ayarlayın (normalize edilir).</div>""",
            unsafe_allow_html=True)

        default_w = {}
        if tang_weights:
            for t, w in zip(available, tang_weights):
                default_w[t] = max(1, int(round(w * 100)))
        else:
            for t in available:
                default_w[t] = int(100 / len(available))

        raw_w = {}
        for t in available:
            lbl = f"{t.replace('.IS','')} · {RISKY_ASSETS.get(t, t)}"
            raw_w[t] = st.slider(lbl, 0, 100, default_w[t], step=1, key=f"w_{t}")

        total_raw = sum(raw_w.values())
        st.markdown("---")

        if total_raw == 0:
            st.warning("Tüm ağırlıklar sıfır — eşit ağırlık kullanılıyor.")
            tang_user_w = {t: 1/len(available) for t in available}
        else:
            tang_user_w = {t: raw_w[t] / total_raw for t in available}

        st.markdown("""<div style="font-family:'IBM Plex Mono',monospace;font-size:10px;
            letter-spacing:2px;color:#4a6cf7;text-transform:uppercase;
            margin-bottom:10px;">Normalize Ağırlıklar</div>""", unsafe_allow_html=True)

        for t in available:
            bw = int(tang_user_w[t] * 100)
            if bw < 1:
                continue
            is_gold = t == "GLDTR.IS"
            color   = "#f5a623" if is_gold else "#4a6cf7"
            st.markdown(f"""<div style="margin-bottom:7px;">
                <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                    <span style="color:#c8cce8;font-size:12px;">
                        {'🥇 ' if is_gold else ''}{t.replace('.IS','')}</span>
                    <span style="font-family:'IBM Plex Mono',monospace;
                        color:{color};font-size:12px;">{tang_user_w[t]:.1%}</span>
                </div>
                <div style="background:#1e2130;border-radius:3px;height:4px;">
                    <div style="background:{color};width:{bw}%;height:4px;border-radius:3px;"></div>
                </div></div>""", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown(f"""<div style="font-size:11px;color:#6b7299;line-height:1.8;">
            <b style="color:#8898b8;">Mevduat Faizi</b><br>{RISK_FREE_RATE:.0%} yıllık<br><br>
            <b style="color:#8898b8;">Benchmark</b><br>BIST 100 (XU100.IS)<br><br>
            <b style="color:#8898b8;">Veri</b><br>Son 1 yıl, günlük<br><br>
            <b style="color:#8898b8;">Beklenen Getiri</b><br>CAPM<br><br>
            <b style="color:#8898b8;">Altın</b><br>GLDTR.IS (İst. Altın ETF)
        </div>""", unsafe_allow_html=True)

    # ── Hesaplamalar ──────────────────────────
    user_tang_w_list = [tang_user_w[t] for t in available]
    ut_ret, ut_vol, ut_sharpe = portfolio_metrics(
        user_tang_w_list, capm_ret, cov_matrix, available)
    blended_ret, blended_vol, blended_sharpe = blended_metrics(alpha, ut_ret, ut_vol)
    hhi   = compute_hhi(user_tang_w_list)
    eff_n = 1 / hhi if hhi > 0 else len(available)

    # ── Ana Metrikler ─────────────────────────
    st.markdown('<div class="section-header">Portföy Metrikleri (CML Karışımı)</div>',
                unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        cls = "positive" if blended_ret > 0 else "negative"
        st.markdown(metric_html("Beklenen Getiri", f"{blended_ret:.2%}", cls), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_html("Volatilite", f"{blended_vol:.2%}", "neutral"), unsafe_allow_html=True)
    with c3:
        cls = "positive" if blended_sharpe > 1 else ("neutral" if blended_sharpe > 0.5 else "negative")
        st.markdown(metric_html("Sharpe Oranı", f"{blended_sharpe:.2f}", cls), unsafe_allow_html=True)
    with c4:
        st.markdown(metric_html("Mevduat Payı", f"{(1-alpha):.0%}", "neutral"), unsafe_allow_html=True)
    with c5:
        st.markdown(metric_html("Tangency Payı", f"{alpha:.0%}", "gold"), unsafe_allow_html=True)

    # ── Tangency Referans ─────────────────────
    st.markdown('<div class="section-header">Tangency Portfolio (Max-Sharpe Referansı)</div>',
                unsafe_allow_html=True)
    if tang_weights:
        tc1, tc2, tc3 = st.columns(3)
        with tc1:
            st.markdown(metric_html("Tang. Getiri", f"{ut_ret:.2%}", "positive"), unsafe_allow_html=True)
        with tc2:
            st.markdown(metric_html("Tang. Volatilite", f"{ut_vol:.2%}", "neutral"), unsafe_allow_html=True)
        with tc3:
            st.markdown(metric_html("Tang. Sharpe", f"{ut_sharpe:.2f}", "gold"), unsafe_allow_html=True)

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        opt_items = sorted(zip(available, tang_weights), key=lambda x: x[1], reverse=True)
        opt_html = " &nbsp;|&nbsp; ".join(
            f"<span style='color:#8898b8;'>{'🥇' if t=='GLDTR.IS' else ''}{t.replace('.IS','')}</span> "
            f"<span style='color:#f5a623;font-family:IBM Plex Mono,monospace;'>{w:.1%}</span>"
            for t, w in opt_items if w > 0.005
        )
        st.markdown(f'<div class="gold-box"><b>Optimizer Ağırlıkları →</b> {opt_html}</div>',
                    unsafe_allow_html=True)

        diff_html = " &nbsp;|&nbsp; ".join(
            f"<span style='color:#8898b8;'>{t.replace('.IS','')}</span> "
            f"<span style='color:#7b9cfc;font-family:IBM Plex Mono,monospace;'>{tang_user_w[t]:.1%}</span>"
            for t in available if tang_user_w[t] > 0.005
        )
        st.markdown(f'<div class="neutral-box"><b>Manuel Ağırlıklar →</b> {diff_html}</div>',
                    unsafe_allow_html=True)
    else:
        st.warning("Optimizer yakınsamadı. Sayfayı yenileyin.")

    # ── CAPM Tanıları ─────────────────────────
    st.markdown('<div class="section-header">CAPM Varlık Tanıları — Beta & Beklenen Getiri</div>',
                unsafe_allow_html=True)

    mkt_premium = E_Rm - RISK_FREE_RATE
    st.markdown(f"""
    <div class="neutral-box" style="margin-bottom:16px; font-family:'IBM Plex Mono',monospace; font-size:12px;">
        <b style="color:#c8cce8;">CAPM Formülü:</b>
        &nbsp; E(Rᵢ) = R_f &nbsp;+&nbsp; βᵢ &nbsp;×&nbsp; (E(Rₘ) − R_f)
        <br><br>
        <span style="color:#6b7299;">R_f (risk-free)</span> = <b style="color:#ffffff;">{RISK_FREE_RATE:.2%}</b>
        &nbsp;&nbsp;|&nbsp;&nbsp;
        <span style="color:#6b7299;">E(Rₘ) — XU100 yıllık</span> = <b style="color:#7b9cfc;">{E_Rm:.2%}</b>
        &nbsp;&nbsp;|&nbsp;&nbsp;
        <span style="color:#6b7299;">Piyasa Primi</span> = <b style="color:{'#34d988' if mkt_premium > 0 else '#f05b5b'};">{mkt_premium:.2%}</b>
        <br><br>
        <span style="color:#6b7299; font-size:11px;">
        β = Cov(Rᵢ, Rₘ) / Var(Rₘ) — hissenin piyasayla birlikte hareket etme duyarlılığı.<br>
        β &lt; 1 → piyasadan daha az oynak &nbsp;|&nbsp; β = 1 → piyasayla aynı &nbsp;|&nbsp; β &gt; 1 → piyasadan daha oynak
        </span>
    </div>
    """, unsafe_allow_html=True)

    cols = st.columns(4)
    for i, t in enumerate(available):
        with cols[i % 4]:
            bc       = "#34d988" if betas[t] < 1 else ("#f5a623" if betas[t] < 1.5 else "#f05b5b")
            beta_lbl = "Savunmacı (β<1)" if betas[t] < 1 else ("Agresif (β>1.5)" if betas[t] > 1.5 else "Orta (β≈1)")
            is_gold  = t == "GLDTR.IS"
            premium  = betas[t] * mkt_premium
            st.markdown(f"""
            <div class="metric-card" style="margin-bottom:10px; text-align:left;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <span style="font-family:'IBM Plex Mono',monospace; font-size:13px; font-weight:700; color:#e8e8ec;">
                        {'🥇 ' if is_gold else ''}{t.replace('.IS','')}
                    </span>
                    <span style="font-size:10px; color:#6b7299;">{RISKY_ASSETS.get(t,'')}</span>
                </div>

                <div style="display:flex; justify-content:space-between; align-items:center;
                            background:#0d0f14; border-radius:6px; padding:7px 10px; margin-bottom:5px;">
                    <div>
                        <div style="font-family:'IBM Plex Mono',monospace; font-size:10px;
                                    color:#6b7299; letter-spacing:1px;">BETA (β)</div>
                        <div style="font-size:10px; color:#6b7299; margin-top:2px;">{beta_lbl}</div>
                    </div>
                    <div style="font-family:'IBM Plex Mono',monospace; font-size:20px;
                                font-weight:700; color:{bc};">{betas[t]:.3f}</div>
                </div>

                <div style="display:flex; justify-content:space-between; align-items:center;
                            background:#0d0f14; border-radius:6px; padding:7px 10px; margin-bottom:5px;">
                    <div>
                        <div style="font-family:'IBM Plex Mono',monospace; font-size:10px;
                                    color:#6b7299; letter-spacing:1px;">BEKLENEN GETİRİ E(R)</div>
                        <div style="font-size:10px; color:#6b7299; margin-top:2px;">Yıllık CAPM</div>
                    </div>
                    <div style="font-family:'IBM Plex Mono',monospace; font-size:20px;
                                font-weight:700; color:#34d988;">{capm_ret[t]:.2%}</div>
                </div>

                <div style="background:rgba(74,108,247,0.07); border:1px solid rgba(74,108,247,0.2);
                            border-radius:6px; padding:8px 10px;">
                    <div style="font-size:10px; color:#6b7299; margin-bottom:4px; letter-spacing:0.5px;">HESAPLAMA</div>
                    <div style="font-family:'IBM Plex Mono',monospace; font-size:10px; color:#9ab3fc; line-height:1.8;">
                        R_f &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;= {RISK_FREE_RATE:.2%}<br>
                        β × Prim = {betas[t]:.3f} × {mkt_premium:.2%} = <span style="color:#c8cce8;">{premium:.2%}</span><br>
                        <b style="color:#34d988;">E(R) &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;= {capm_ret[t]:.2%}</b>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Grafik ────────────────────────────────
    st.markdown('<div class="section-header">Risk–Getiri Uzayı & Capital Market Line</div>',
                unsafe_allow_html=True)
    with st.spinner("Rastgele portföy bulutu oluşturuluyor…"):
        random_data = generate_random_portfolios(capm_ret, cov_matrix, available)

    st.plotly_chart(
        build_chart(random_data, ut_ret, ut_vol, ut_sharpe,
                    blended_ret, blended_vol, blended_sharpe, alpha),
        use_container_width=True
    )
    st.markdown(f"""<div class="neutral-box" style="font-size:12px;">
        <b>CML (Capital Market Line)</b> — Mevduat (vol=0, ret={RISK_FREE_RATE:.0%})
        ile Tangency Portfolio'yu birleştiren düz çizgi. Bu çizgi üzerindeki her nokta,
        aynı riskli varlık evreni için <b>mümkün olan en yüksek Sharpe oranını</b> sunar.
        Mavi elmas = CML üzerindeki konumunuz (Tangency payı: {alpha:.0%}).
    </div>""", unsafe_allow_html=True)

    # ── Risk & Çeşitlenme ─────────────────────
    st.markdown('<div class="section-header">Risk & Çeşitlenme Analizi</div>',
                unsafe_allow_html=True)
    warns = concentration_warnings(user_tang_w_list, available)
    has_conc = len(warns) > 0

    cl, cr = st.columns(2)
    with cl:
        st.markdown("**Konsantrasyon Uyarıları**")
        if warns:
            for w in warns:
                st.markdown(f'<div class="warn-box">{w}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="info-box">✅ Konsantrasyon uyarısı yok.</div>',
                        unsafe_allow_html=True)
    with cr:
        st.markdown("**Çeşitlenme Metrikleri**")
        if eff_n >= 4 and not has_conc:
            div_label, div_cls = "🟢 İyi", "info-box"
        elif eff_n >= 2.5 or has_conc:
            div_label, div_cls = "🟡 Orta", "warn-box"
        else:
            div_label, div_cls = "🔴 Zayıf", "warn-box"
        st.markdown(f"""<div class="{div_cls}">
            <div style="margin-bottom:6px;"><b>HHI</b><br>
            <span style="font-family:'IBM Plex Mono',monospace;">{hhi:.4f}</span>
            <span style="font-size:11px;margin-left:8px;">(eşit={1/len(available):.4f})</span></div>
            <div style="margin-bottom:6px;"><b>Efektif Varlık Sayısı</b><br>
            <span style="font-family:'IBM Plex Mono',monospace;">{eff_n:.2f}</span> / {len(available)}</div>
            <div><b>Çeşitlenme Kalitesi</b>: {div_label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("**Risk Boyutları**")
    vol_lbl  = "🟢 Düşük" if blended_vol < 0.15 else ("🟡 Orta" if blended_vol < 0.30 else "🔴 Yüksek")
    conc_lbl = "🔴 Yüksek" if len(warns) >= 2 else ("🟡 Orta" if len(warns) == 1 else "🟢 Düşük")
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown(f'<div class="neutral-box"><b>Volatilite Riski</b><br>{vol_lbl}<br>'
                    f'<span style="font-family:IBM Plex Mono,monospace;">{blended_vol:.2%} yıllık</span></div>',
                    unsafe_allow_html=True)
    with r2:
        st.markdown(f'<div class="neutral-box"><b>Konsantrasyon Riski</b><br>{conc_lbl}<br>'
                    f'<span style="font-size:12px;">{len(warns)} aktif uyarı</span></div>',
                    unsafe_allow_html=True)
    with r3:
        st.markdown(f'<div class="neutral-box"><b>Çeşitlenme Kalitesi</b><br>{div_label}<br>'
                    f'<span style="font-size:12px;">HHI = {hhi:.4f}</span></div>',
                    unsafe_allow_html=True)

    # ── Yorum ─────────────────────────────────
    st.markdown('<div class="section-header">Portföy Yorumu</div>', unsafe_allow_html=True)
    for line in interpret(alpha, blended_ret, blended_vol, blended_sharpe,
                          tang_sharpe, hhi, warns):
        cls = "info-box"    if line.startswith(("✅","🟢")) else \
              "warn-box"    if line.startswith(("🔴","📉")) else \
              "gold-box"    if line.startswith("🔥") else "neutral-box"
        st.markdown(f'<div class="{cls}">{line}</div>', unsafe_allow_html=True)

    # ── Footer ────────────────────────────────
    st.markdown("---")
    st.markdown("""<div style="text-align:center;font-size:10px;color:#3a3f5c;
        padding:10px 0 4px 0;font-family:'IBM Plex Mono',monospace;letter-spacing:1px;">
        BIST PORTFÖY SİMÜLATÖRÜ · CAPM + MARKOWITZ · YALNIZCA EĞİTİM AMAÇLIDIR<br>
        Veri: Yahoo Finance · Optimizer: scipy SLSQP · Yatırım tavsiyesi değildir.
    </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()

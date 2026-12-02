"""Araştırma: gösterge kütüphanesi, triple-barrier etiketi ve sentetik piyasa.

Bu modül production'dan (radar/) bağımsızdır. Sentetik sonuçlar gerçek edge kanıtı DEĞİLDİR.
Girdi DataFrame kolonları: o, h, l, c, v, tb (taker buy base volume).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ----------------------------------------------------------------- temel
def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rma(s, n):
    """Wilder yumuşatma (RMA)."""
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def true_range(h, l, c):
    pc = c.shift(1)
    return pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


def atr(h, l, c, n=14):
    return rma(true_range(h, l, c), n)


def rsi(c, n=14):
    d = c.diff()
    up, dn = rma(d.clip(lower=0), n), rma(-d.clip(upper=0), n)
    return 100 - 100 / (1 + up / (dn + 1e-12))


def stochastic(h, l, c, n=14, d=3):
    ll, hh = l.rolling(n).min(), h.rolling(n).max()
    k = 100 * (c - ll) / (hh - ll + 1e-12)
    return k, k.rolling(d).mean()


def stoch_rsi(c, n=14):
    r = rsi(c, n)
    lo, hi = r.rolling(n).min(), r.rolling(n).max()
    return (r - lo) / (hi - lo + 1e-12)


def kdj(h, l, c, n=9):
    ll, hh = l.rolling(n).min(), h.rolling(n).max()
    rsv = 100 * (c - ll) / (hh - ll + 1e-12)
    k = rsv.ewm(alpha=1 / 3, adjust=False).mean()
    d = k.ewm(alpha=1 / 3, adjust=False).mean()
    return k, d, 3 * k - 2 * d


def williams_r(h, l, c, n=14):
    hh, ll = h.rolling(n).max(), l.rolling(n).min()
    return -100 * (hh - c) / (hh - ll + 1e-12)


def cci(h, l, c, n=20):
    tp = (h + l + c) / 3
    ma = tp.rolling(n).mean()
    mad = tp.rolling(n).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - ma) / (0.015 * mad + 1e-12)


def macd(c, fast=12, slow=26, sig=9):
    line = c.ewm(span=fast, adjust=False).mean() - c.ewm(span=slow, adjust=False).mean()
    signal = line.ewm(span=sig, adjust=False).mean()
    return line, signal, line - signal


def bollinger(c, n=20, k=2.0):
    mid, sd = c.rolling(n).mean(), c.rolling(n).std()
    up, lo = mid + k * sd, mid - k * sd
    return mid, up, lo, (c - lo) / (up - lo + 1e-12), (up - lo) / mid


def parabolic_sar(h, l, af0=0.02, step=0.02, afmax=0.2):
    hv, lv = h.to_numpy(float), l.to_numpy(float)
    n = len(hv)
    sar = np.full(n, np.nan)
    if n < 3:
        return pd.Series(sar, index=h.index)
    up = True
    ep, af = hv[0], af0
    sar[0] = lv[0]
    for i in range(1, n):
        s = sar[i - 1] + af * (ep - sar[i - 1])
        if up:
            s = min(s, lv[i - 1], lv[i - 2] if i > 1 else lv[i - 1])
            if lv[i] < s:
                up, s, ep, af = False, ep, lv[i], af0
            elif hv[i] > ep:
                ep, af = hv[i], min(af + step, afmax)
        else:
            s = max(s, hv[i - 1], hv[i - 2] if i > 1 else hv[i - 1])
            if hv[i] > s:
                up, s, ep, af = True, ep, hv[i], af0
            elif lv[i] < ep:
                ep, af = lv[i], min(af + step, afmax)
        sar[i] = s
    return pd.Series(sar, index=h.index)


def supertrend(h, l, c, n=10, mult=3.0):
    a = atr(h, l, c, n).to_numpy(float)
    hl2 = ((h + l) / 2).to_numpy(float)
    cv = c.to_numpy(float)
    m = len(cv)
    ub, lb = hl2 + mult * a, hl2 - mult * a
    fu, fl = ub.copy(), lb.copy()
    line, trend = np.full(m, np.nan), np.zeros(m)
    for i in range(1, m):
        if np.isnan(a[i]):
            continue
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or cv[i - 1] > fu[i - 1] or np.isnan(fu[i - 1])) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or cv[i - 1] < fl[i - 1] or np.isnan(fl[i - 1])) else fl[i - 1]
        prev = trend[i - 1] or 1.0
        trend[i] = 1.0 if cv[i] > fu[i - 1] else -1.0 if cv[i] < fl[i - 1] else prev
        line[i] = fl[i] if trend[i] > 0 else fu[i]
    return pd.Series(line, index=c.index), pd.Series(trend, index=c.index)


def obv(c, v):
    return (np.sign(c.diff()).fillna(0) * v).cumsum()


def vwap(h, l, c, v, n=24):
    tp = (h + l + c) / 3
    return (tp * v).rolling(n).sum() / (v.rolling(n).sum() + 1e-12)


def mfi(h, l, c, v, n=14):
    tp = (h + l + c) / 3
    mf = tp * v
    d = tp.diff()
    pos = mf.where(d > 0, 0.0).rolling(n).sum()
    neg = mf.where(d < 0, 0.0).rolling(n).sum()
    return 100 - 100 / (1 + pos / (neg + 1e-12))


def adx(h, l, c, n=14):
    up, dn = h.diff(), -l.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=h.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=h.index)
    a = atr(h, l, c, n)
    pdi = 100 * rma(plus, n) / (a + 1e-12)
    mdi = 100 * rma(minus, n) / (a + 1e-12)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi + 1e-12)
    return rma(dx, n), pdi, mdi


def cmf(h, l, c, v, n=20):
    mfm = ((c - l) - (h - c)) / (h - l + 1e-12)
    return (mfm * v).rolling(n).sum() / (v.rolling(n).sum() + 1e-12)


# ------------------------------------------------------------ özellik seti
FAMILIES = {
    "trend": ["ema_gap", "macd_hist", "adx14", "supertrend_dir", "sar_gap", "ret24", "ret48"],
    "momentum": ["rsi14", "stoch_k", "stochrsi", "kdj_j", "willr", "cci20", "ret1", "ret3", "ret6"],
    "volatility": ["atr_pct", "atr_ratio", "vol24", "vol72", "bb_width", "range24"],
    "flow": ["obv_slope", "vwap_gap", "mfi14", "cmf20", "volx"],
    "orderflow": ["taker_ratio6", "taker_ratio24", "taker_imb_change", "cvd24"],
    "position": ["bb_pctb", "to_hi168", "to_lo168", "clv6"],
}


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, v, tb = (df[k].astype(float) for k in ("o", "h", "l", "c", "v", "tb"))
    r = c.pct_change()
    f = pd.DataFrame(index=df.index)
    line, sig, hist = macd(c)
    f["ema_gap"] = ema(c, 12) / ema(c, 48) - 1
    f["macd_hist"] = hist / c
    f["adx14"] = adx(h, l, c)[0]
    _, st_dir = supertrend(h, l, c)
    f["supertrend_dir"] = st_dir
    f["sar_gap"] = c / parabolic_sar(h, l) - 1
    for n in (1, 3, 6, 24, 48):
        f[f"ret{n}"] = c.pct_change(n)
    f["rsi14"] = rsi(c)
    k, _ = stochastic(h, l, c)
    f["stoch_k"] = k
    f["stochrsi"] = stoch_rsi(c)
    f["kdj_j"] = kdj(h, l, c)[2]
    f["willr"] = williams_r(h, l, c)
    f["cci20"] = cci(h, l, c)
    a = atr(h, l, c)
    f["atr_pct"] = a / c
    f["atr_ratio"] = a / (a.rolling(72).mean() + 1e-12)
    f["vol24"] = r.rolling(24).std()
    f["vol72"] = r.rolling(72).std()
    _, _, _, pctb, width = bollinger(c)
    f["bb_width"] = width
    f["bb_pctb"] = pctb
    f["range24"] = (h.rolling(24).max() - l.rolling(24).min()) / c
    ob = obv(c, v)
    f["obv_slope"] = (ob - ob.shift(24)) / (v.rolling(24).sum() + 1e-12)
    f["vwap_gap"] = c / vwap(h, l, c, v) - 1
    f["mfi14"] = mfi(h, l, c, v)
    f["cmf20"] = cmf(h, l, c, v)
    f["volx"] = v / v.rolling(24).mean()
    t6 = tb.rolling(6).sum() / v.rolling(6).sum()
    t24 = tb.rolling(24).sum() / v.rolling(24).sum()
    f["taker_ratio6"], f["taker_ratio24"], f["taker_imb_change"] = t6, t24, t6 - t24
    f["cvd24"] = (2 * tb - v).rolling(24).sum() / v.rolling(24).sum()
    f["to_hi168"] = c / h.rolling(168, min_periods=168).max() - 1
    f["to_lo168"] = c / l.rolling(168, min_periods=168).min() - 1
    f["clv6"] = (((c - l) - (h - c)) / (h - l + 1e-12)).rolling(6).mean()
    return f.replace([np.inf, -np.inf], np.nan)


# -------------------------------------------------------- triple barrier
def triple_barrier(df: pd.DataFrame, up_mult=3.0, dn_mult=1.0, horizon=24, atr_n=14) -> pd.Series:
    """y=1: yukarı bariyer (up_mult*ATR) önce; y=0: aşağı (dn_mult*ATR) önce veya hiçbiri;
    aynı barda iki temas, ATR yok veya son horizon satırı: NaN."""
    h, l, c = (df[k].astype(float) for k in ("h", "l", "c"))
    a = (atr(h, l, c, atr_n)).to_numpy(float)
    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    n = len(cv)
    y = np.full(n, np.nan)
    for i in range(max(0, n - horizon)):
        if not np.isfinite(a[i]):
            continue
        up_l, dn_l = cv[i] + up_mult * a[i], cv[i] - dn_mult * a[i]
        hu = np.flatnonzero(hv[i + 1:i + 1 + horizon] >= up_l)
        hd = np.flatnonzero(lv[i + 1:i + 1 + horizon] <= dn_l)
        fu = hu[0] if len(hu) else None
        fd = hd[0] if len(hd) else None
        if fu is None and fd is None:
            y[i] = 0.0
        elif fd is None:
            y[i] = 1.0
        elif fu is None:
            y[i] = 0.0
        elif fu < fd:
            y[i] = 1.0
        elif fd < fu:
            y[i] = 0.0
    return pd.Series(y, index=df.index, name="y_up")


# ------------------------------------------------------ sentetik piyasa
def synthetic_market(n_hours=4000, n_assets=30, seed=0, drift=0.0, drift_source="flow"):
    """Ortak piyasa faktörü + volatilite kümelenmesi + taker imbalance.

    drift != 0 ise gözlenebilir bir sinyal enjekte edilir: t anındaki getiriye,
    t-1 ANINDA BİLİNEN değer (taker imbalance veya son 6 saatlik getiri) etki eder.
    Mum t'nin fitil/hacim/taker değerleri yalnızca t ve geçmiş şoklardan türetilir (sızıntı yok).
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n_hours, freq="h")
    mkt = rng.normal(0, 0.004, n_hours)
    out = {}
    for a in range(n_assets):
        beta, base = rng.uniform(0.5, 1.5), rng.uniform(0.004, 0.012)
        vol = np.empty(n_hours)
        imb = np.zeros(n_hours)
        r = np.zeros(n_hours)
        vol[0] = base
        for t in range(n_hours):
            if t > 0:
                vol[t] = np.clip(base * np.exp(0.9 * np.log(vol[t - 1] / base) + 0.25 * rng.normal()), 0.001, 0.05)
            sig = 0.0
            if drift and t > 6:
                sig = imb[t - 1] if drift_source == "flow" else np.sign(r[t - 6:t].sum())
            r[t] = beta * mkt[t] + vol[t] * rng.normal() + drift * sig
            prev = imb[t - 1] if t > 0 else 0.0
            imb[t] = np.clip(0.8 * prev + 0.2 * rng.normal(0, 0.3) + 0.1 * r[t] / vol[t], -0.9, 0.9)
        c = 100 * np.exp(np.cumsum(r))
        o = np.r_[c[0], c[:-1]]
        up_w = np.abs(rng.normal(0, 1, n_hours)) * vol * 0.5
        lo_w = np.abs(rng.normal(0, 1, n_hours)) * vol * 0.5
        h = np.maximum(o, c) * (1 + up_w)
        l = np.minimum(o, c) * (1 - lo_w)
        v = 1000 * np.exp(0.3 * rng.normal(size=n_hours) + 20 * (vol - base))
        tb = np.clip(v * (0.5 + 0.5 * imb), 0, v)
        out[f"S{a:02d}"] = pd.DataFrame({"o": o, "h": h, "l": l, "c": c, "v": v, "tb": tb}, index=idx)
    return out


def real_market(symbols, pages=3, base="https://data-api.binance.vision"):
    """--real: Binance public klines (anahtarsız). Ağ erişimi gerektirir."""
    import requests

    out = {}
    for s in symbols:
        rows, end = [], None
        for _ in range(pages):
            p = {"symbol": s, "interval": "1h", "limit": 1000}
            if end:
                p["endTime"] = end
            page = requests.get(base + "/api/v3/klines", params=p, timeout=20).json()
            if not page:
                break
            rows = page + rows
            end = int(page[0][0]) - 1
        df = pd.DataFrame([[int(r[0])] + [float(x) for x in (r[1], r[2], r[3], r[4], r[5], r[9])] for r in rows],
                          columns=["t", "o", "h", "l", "c", "v", "tb"])
        df.index = pd.to_datetime(df.pop("t"), unit="ms")
        df = df[~df.index.duplicated()].sort_index().iloc[:-1]
        out[s.replace("USDT", "")] = df
    return out

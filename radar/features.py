"""Özellik (55) ve etiket üretimi. Özellikler yalnızca kapanmış mumların geçmişinden hesaplanır."""
from __future__ import annotations

import numpy as np
import pandas as pd

BASE_FEATURES = [
    "ret1", "ret3", "ret6", "ret12", "ret24", "ret48", "ret120",
    "vol24", "vol72", "vol_ratio", "vol_zscore", "range24", "atr14",
    "bb_width", "squeeze", "to_hi168", "to_lo168", "to_hi720", "to_lo720",
    "volx", "volx3", "rsi", "ema_gap",
    "btc_ret1", "btc_ret4", "btc_ret24", "btc_vol24", "btc_corr168", "btc_beta168",
    "utc_hour", "utc_weekday", "hours_to_funding",
    "funding_rate", "funding_mean24", "funding_change24",
    "open_interest", "oi_change1", "oi_change4", "oi_change24",
    "global_ls", "top_ls",
]
NEW_FEATURES = [
    "taker_ratio6", "taker_ratio24", "taker_imb_change", "cvd24", "clv6",
    "wick_skew6", "macd_hist", "adx14", "rel_btc24", "vwap_gap24",
    "semivol_ratio72", "rank_ret24", "rank_volx", "breadth24",
]
FEATURES = BASE_FEATURES + NEW_FEATURES
FUTURES_FEATURES = [
    "funding_rate", "funding_mean24", "funding_change24", "open_interest",
    "oi_change1", "oi_change4", "oi_change24", "global_ls", "top_ls",
]
CROSS_FEATURES = ["rank_ret24", "rank_volx", "breadth24"]
HOUR = pd.Timedelta(hours=1)


def _true_range(h, l, c):
    pc = c.shift(1)
    return pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


def features(df: pd.DataFrame, btc: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """55 kolonlu çıktı (sıra FEATURES). Futures ve cross-sectional kolonlar NaN başlar."""
    o, h, l, c, v, tb = (df[k].astype(float) for k in ["o", "h", "l", "c", "v", "tb"])
    out = pd.DataFrame(index=df.index)
    r = c.pct_change(fill_method=None)
    for n in (1, 3, 6, 12, 24, 48, 120):
        out[f"ret{n}"] = c.pct_change(n, fill_method=None)
    out["vol24"] = r.rolling(24).std()
    out["vol72"] = r.rolling(72).std()
    out["vol_ratio"] = out["vol24"] / out["vol72"]
    m = out["vol24"].rolling(168, min_periods=72)
    out["vol_zscore"] = (out["vol24"] - m.mean()) / m.std()
    out["range24"] = (h.rolling(24).max() - l.rolling(24).min()) / c
    tr = _true_range(h, l, c)
    out["atr14"] = tr.rolling(14).mean() / c
    out["bb_width"] = 4 * c.rolling(20).std() / c.rolling(20).mean()
    out["squeeze"] = out["bb_width"] / out["bb_width"].rolling(168, min_periods=72).mean()
    out["to_hi168"] = c / h.rolling(168, min_periods=168).max() - 1
    out["to_lo168"] = c / l.rolling(168, min_periods=168).min() - 1
    out["to_hi720"] = c / h.rolling(720, min_periods=168).max() - 1
    out["to_lo720"] = c / l.rolling(720, min_periods=168).min() - 1
    out["volx"] = v / v.rolling(24).mean()
    out["volx3"] = v.rolling(3).mean() / v.rolling(72).mean()
    d = c.diff()
    up = d.clip(lower=0).rolling(14).mean()
    dn = (-d.clip(upper=0)).rolling(14).mean()
    out["rsi"] = 100 - 100 / (1 + up / (dn + 1e-12))
    out["ema_gap"] = c.ewm(span=12, adjust=False).mean() / c.ewm(span=48, adjust=False).mean() - 1

    bc = btc["c"].astype(float).reindex(df.index)
    btc_r = bc.pct_change(fill_method=None)
    out["btc_ret1"] = bc.pct_change(1, fill_method=None)
    out["btc_ret4"] = bc.pct_change(4, fill_method=None)
    out["btc_ret24"] = bc.pct_change(24, fill_method=None)
    out["btc_vol24"] = btc_r.rolling(24).std()
    out["btc_corr168"] = r.rolling(168).corr(btc_r)
    out["btc_beta168"] = r.rolling(168).cov(btc_r) / btc_r.rolling(168).var()

    ct = df.index + HOUR  # mum kapanış zamanı
    out["utc_hour"] = np.asarray(ct.hour)
    out["utc_weekday"] = np.asarray(ct.dayofweek)
    fi = int(cfg["funding_interval_hours"])
    out["hours_to_funding"] = fi - np.asarray(ct.hour) % fi

    # --- yeni 14 özellik (42-55) ---
    t6 = tb.rolling(6).sum() / v.rolling(6).sum()
    t24 = tb.rolling(24).sum() / v.rolling(24).sum()
    out["taker_ratio6"] = t6
    out["taker_ratio24"] = t24
    out["taker_imb_change"] = t6 - t24
    out["cvd24"] = (2 * tb - v).rolling(24).sum() / v.rolling(24).sum()
    rng = h - l + 1e-12
    out["clv6"] = (((c - l) - (h - c)) / rng).rolling(6).mean()
    lower = np.minimum(o, c) - l
    upper = h - np.maximum(o, c)
    out["wick_skew6"] = ((lower - upper) / rng).rolling(6).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    out["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    out["adx14"] = _adx(h, l, c, 14)
    out["rel_btc24"] = out["ret24"] - out["btc_ret24"]
    out["vwap_gap24"] = c / ((c * v).rolling(24).sum() / v.rolling(24).sum()) - 1
    pos = r.where(r > 0)
    neg = r.where(r < 0)
    out["semivol_ratio72"] = pos.rolling(72, min_periods=3).std() / (
        neg.rolling(72, min_periods=3).std() + 1e-12
    )

    for col in FEATURES:
        if col not in out:
            out[col] = np.nan
    out = out[FEATURES]
    return out.replace([np.inf, -np.inf], np.nan)


def _adx(h, l, c, n=14):
    up = h.diff()
    dn = -l.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=h.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=h.index)
    a = 1.0 / n
    atr = _true_range(h, l, c).ewm(alpha=a, adjust=False, min_periods=n).mean()
    pdi = 100 * plus.ewm(alpha=a, adjust=False, min_periods=n).mean() / (atr + 1e-12)
    mdi = 100 * minus.ewm(alpha=a, adjust=False, min_periods=n).mean() / (atr + 1e-12)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi + 1e-12)
    return dx.ewm(alpha=a, adjust=False, min_periods=n).mean()


def add_cross_section(frame: pd.DataFrame) -> pd.DataFrame:
    """rank_ret24, rank_volx, breadth24: yalnızca AYNI zaman damgasındaki coinler kullanılır."""
    frame = frame.copy()
    g = frame.groupby("time")
    frame["rank_ret24"] = g["ret24"].rank(pct=True)
    frame["rank_volx"] = g["volx"].rank(pct=True)
    pos = (frame["ret24"] > 0).astype(float).where(frame["ret24"].notna())
    frame["breadth24"] = pos.groupby(frame["time"]).transform("mean")
    return frame


def _series(rows, tkey, vkey) -> pd.Series:
    if not rows:
        return pd.Series(dtype=float)
    d = pd.DataFrame(rows)
    if tkey not in d or vkey not in d:
        return pd.Series(dtype=float)
    t = pd.to_datetime(pd.to_numeric(d[tkey]), unit="ms")
    s = pd.Series(pd.to_numeric(d[vkey], errors="coerce").to_numpy(float), index=pd.DatetimeIndex(t))
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.dropna()


def _asof(close_times, s: pd.Series, tolerance, delay) -> np.ndarray:
    out = np.full(len(close_times), np.nan)
    if s.empty:
        return out
    left = pd.DataFrame({"t": pd.DatetimeIndex(close_times).astype("datetime64[ns]")})
    right = pd.DataFrame({"t": (s.index + delay).astype("datetime64[ns]"), "x": s.to_numpy(float)})
    m = pd.merge_asof(left, right, on="t", direction="backward", tolerance=tolerance)
    return m["x"].to_numpy(float)


def add_futures(f: pd.DataFrame, history: dict | None) -> pd.DataFrame:
    """Funding/OI/long-short özellikleri. Eksik veri gelecek veya snapshot ile doldurulmaz."""
    f = f.copy()
    history = history or {}
    ct = f.index + HOUR
    fr = pd.Series(
        _asof(ct, _series(history.get("funding"), "fundingTime", "fundingRate"), pd.Timedelta(hours=24), pd.Timedelta(0)),
        index=f.index,
    )
    f["funding_rate"] = fr
    f["funding_mean24"] = fr.rolling(24, min_periods=24).mean()
    f["funding_change24"] = fr - fr.shift(24)
    # Canlı API: +1 saat ihtiyatlı gecikme. Arşiv kaynağı: sabit (ör. 48 saat) gecikme; eğitim ve
    # canlı tahmin aynı gecikmeyi kullandığı için seriler tutarlıdır.
    tol = pd.Timedelta(hours=2)
    delay = HOUR * max(1, int(history.get("delay_hours") or 1))
    oi = pd.Series(_asof(ct, _series(history.get("oi"), "timestamp", "sumOpenInterest"), tol, delay), index=f.index)
    f["open_interest"] = oi
    for n in (1, 4, 24):
        f[f"oi_change{n}"] = oi.pct_change(n, fill_method=None)
    f["global_ls"] = _asof(ct, _series(history.get("global_ls"), "timestamp", "longShortRatio"), tol, delay)
    f["top_ls"] = _asof(ct, _series(history.get("top_ls"), "timestamp", "longShortRatio"), tol, delay)
    return f.replace([np.inf, -np.inf], np.nan)


def labels(df: pd.DataFrame, thresholds, horizon: int) -> pd.DataFrame:
    """İlk temas etiketi. Aynı mumda iki eşik: NaN. Hiçbiri: 0/0. Son horizon satır: NaN."""
    n = len(df)
    c = df["c"].to_numpy(float)
    h = df["h"].to_numpy(float)
    l = df["l"].to_numpy(float)
    th = np.broadcast_to(np.asarray(thresholds, dtype=float), (n,))
    up = np.full(n, np.nan)
    dn = np.full(n, np.nan)
    for i in range(max(0, n - horizon)):
        ref, thr = c[i], th[i]
        if not (np.isfinite(ref) and np.isfinite(thr)):
            continue
        hu = np.flatnonzero(h[i + 1 : i + 1 + horizon] >= ref * (1 + thr))
        hd = np.flatnonzero(l[i + 1 : i + 1 + horizon] <= ref * (1 - thr))
        fu = hu[0] if len(hu) else None
        fd = hd[0] if len(hd) else None
        if fu is None and fd is None:
            up[i], dn[i] = 0.0, 0.0
        elif fd is None:
            up[i], dn[i] = 1.0, 0.0
        elif fu is None:
            up[i], dn[i] = 0.0, 1.0
        elif fu < fd:
            up[i], dn[i] = 1.0, 0.0
        elif fd < fu:
            up[i], dn[i] = 0.0, 1.0
        # fu == fd: sıra bilinmiyor -> NaN
    return pd.DataFrame({"y_up": up, "y_dn": dn}, index=df.index)

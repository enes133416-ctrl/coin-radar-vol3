"""Kural tabanlı risk filtresi. Eğitimi ETKİLEMEZ; yalnızca çıktı/seçim aşamasında uygulanır.

Uyarı: Risk filtresi tasfiye olmayacağını garanti etmez; tarihsel likidasyon verisi yoktur.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def assess(last_features, df, book, monitoring, current_oi, cfg, quote_volume=None):
    """-> {score, level, reasons}. current_oi yalnızca arayüz bilgisidir; kurallarda oi_change24 kullanılır."""
    if not cfg.get("risk_filter_enabled", True):
        return {"score": 0, "level": "düşük", "reasons": [], "missing": []}
    lf = last_features or {}
    score = 0
    reasons: list[str] = []
    missing: list[str] = []  # eksik veri ihlal sayılmaz; arayüzde ayrı ve sönük gösterilir

    def check(val, field, cond, msg, pts=1):
        nonlocal score
        if val is None:
            missing.append(field)
        elif cond(val):
            score += pts
            reasons.append(msg)

    check(_num(lf.get("atr14")), "atr14", lambda v: v > cfg["risk_max_atr14"], "Aşırı saatlik oynaklık")
    ret24 = _num(lf.get("ret24"))
    check(None if ret24 is None else abs(ret24), "ret24",
          lambda v: v > cfg["risk_max_abs_ret24"], "24s'de aşırı pump/dump")

    rng72 = wick_freq = None
    if df is not None and len(df) > 0:
        t = df.tail(72)
        c = t["c"].astype(float)
        h, l, o = t["h"].astype(float), t["l"].astype(float), t["o"].astype(float)
        rng72 = _num(((h - l) / c).max())
        upper = h - np.maximum(o, c)
        lower = np.minimum(o, c) - l
        wick_freq = _num((((upper + lower) / c) > cfg["risk_wick_threshold"]).mean())
    check(rng72, "mum_araligi", lambda v: v > cfg["risk_max_candle_range72"], "Aşırı geniş mum")
    check(wick_freq, "fitil_sikligi", lambda v: v > cfg["risk_max_wick_freq72"], "Sık fitil/iğne")

    spread = _num((book or {}).get("spread"))
    bd, ad = _num((book or {}).get("bid_depth_usdt")), _num((book or {}).get("ask_depth_usdt"))
    if spread is None or bd is None or ad is None:
        missing.append("order book")
    elif spread > cfg["risk_max_spread_pct"] or min(bd, ad) < cfg["risk_min_depth_usdt_per_side"]:
        score += 1
        reasons.append("İnce emir defteri")

    fr = _num(lf.get("funding_rate"))
    check(None if fr is None else abs(fr), "funding_rate",
          lambda v: v > cfg["risk_max_abs_funding"], "Aşırı funding, kaldıraç kalabalığı")
    oi = _num(lf.get("oi_change24"))
    check(None if oi is None else abs(oi), "oi_change24",
          lambda v: v > cfg["risk_max_abs_oi_change24"], "OI ani sıçradı")

    if (monitoring or {}).get("status") == "warning":
        score += max(3, int(cfg["risk_high_score"]))
        reasons.append("Binance izleme uyarısı")

    qv = _num(quote_volume if quote_volume is not None else lf.get("quote_volume"))
    check(qv, "hacim", lambda v: v < cfg["risk_min_volume_usdt"], "Düşük hacim")
    hist = None if df is None else len(df)
    check(hist, "gecmis", lambda v: v < cfg["risk_min_history_hours"], "Yeni/kısa geçmişli coin")

    if score >= cfg["risk_high_score"]:
        level = "yüksek"
    elif score >= cfg["risk_medium_score"]:
        level = "orta"
    else:
        level = "düşük"
    return {"score": int(score), "level": level, "reasons": reasons, "missing": missing}


def pick(coins, side, cfg, k=None):
    """Takip ve price_history için ortak aday seçimi. Yeterli aday yoksa listeyi DOLDURMAZ."""
    k = int(cfg["top_k"] if k is None else k)
    key = "p_up" if side == "up" else "p_dn"
    pool = [c for c in coins if _num(c.get(key)) is not None]
    if cfg.get("risk_filter_enabled", True):
        pool = [c for c in pool if (c.get("risk") or {}).get("level") != "yüksek"]
    if cfg.get("direction_filter_enabled", False) and cfg.get("direction_mode") == "balance":
        # Yön modeli güvenilmez olduğunda: aday, kendi yönündeki hareket olasılığı ters yöndekinden
        # yüksek olan coinlerdir (p_up > p_dn ya da p_dn > p_up).
        other = "p_dn" if side == "up" else "p_up"
        pool = [c for c in pool if _num(c.get(other)) is None or float(c[key]) > float(c[other])]
    elif cfg.get("direction_filter_enabled", False):
        out = []
        for c in pool:
            d = _num(c.get("p_dir"))
            if d is None:
                continue
            if side == "up" and d >= cfg["direction_up_min"]:
                out.append(c)
            elif side != "up" and d <= cfg["direction_dn_max"]:
                out.append(c)
        pool = out
    pool.sort(key=lambda c: -float(c[key]))
    return pool[:k]


def summarize(coins):
    levels = Counter((c.get("risk") or {}).get("level", "düşük") for c in coins)
    reasons = Counter(r for c in coins for r in (c.get("risk") or {}).get("reasons", []))
    missing = Counter(m for c in coins for m in (c.get("risk") or {}).get("missing", []))
    return {
        "levels": {k: int(levels.get(k, 0)) for k in ("düşük", "orta", "yüksek")},
        "top_reasons": [{"reason": r, "count": int(n)} for r, n in reasons.most_common(8)],
        "missing": [{"field": m, "count": int(n)} for m, n in missing.most_common(8)],
        "eliminated_high": int(levels.get("yüksek", 0)),
    }

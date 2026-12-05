"""Ortak fiyat kayıtları: canlı quote + 24 saatlik 1 dakikalık mumlardan high/low."""
from __future__ import annotations

import math

import pandas as pd

from . import risk

MINUTE_MS = 60_000
DAY = pd.Timedelta(hours=24)


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _iso(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def update_record(rec: dict, api, now) -> dict:
    if rec.get("status") in ("complete", "unavailable"):
        return rec
    out = dict(rec)
    try:
        now = _ts(now)
        start = _ts(rec["recorded_at"])
        first = start.ceil("min")  # kayıt anını içeren kısmi dakika dışarıda
        end = min(now, start + DAY).floor("min")
        if end <= first:
            out["error"] = None
            return out
        first_ms, end_ms = int(first.timestamp() * 1000), int(end.timestamp() * 1000)
        cursor, high, low = first_ms, -math.inf, math.inf
        while cursor < end_ms:
            rows = api.spot("/api/v3/klines", {
                "symbol": rec["symbol"] + "USDT", "interval": "1m",
                "startTime": cursor, "endTime": end_ms - 1, "limit": 1000,
            })
            if not rows:
                raise ValueError("eksik 1 dakikalık mum")
            for k in rows:
                if int(k[0]) != cursor:
                    raise ValueError("1 dakikalık mum sürekliliği bozuk")
                h, l = float(k[2]), float(k[3])
                if not (math.isfinite(h) and math.isfinite(l) and l > 0 and h >= l):
                    raise ValueError("geçersiz high/low")
                high, low = max(high, h), min(low, l)
                cursor += MINUTE_MS
        out.update({
            "high": high, "low": low,
            "observed_from": _iso(first), "observed_until": _iso(end),
            "status": "complete" if now >= start + DAY else "pending",
            "error": None,
        })
    except Exception as exc:  # noqa: BLE001  önceki doğrulanmış değerler korunur
        out["error"] = f"Fiyat geçmişi doğrulanamadı: {exc}"
    return out


def update_history(history, coins, api, cfg, now, sides=("up", "dn")) -> list[dict]:
    now = _ts(now)
    records = [update_record(r, api, now) for r in (history or [])]
    new = []
    for side in sides:
        key = "p_up" if side == "up" else "p_dn"
        for c in risk.pick(coins, side, cfg, cfg["top_k"]):
            base = {"symbol": c["symbol"], "side": side, "recorded_at": _iso(now), "probability": c[key],
                    "threshold": cfg.get("threshold"), "high": None, "low": None}
            try:
                j = api.spot("/api/v3/ticker/price", {"symbol": c["symbol"] + "USDT"})
                price = float(j["price"])
                if not (math.isfinite(price) and price > 0):
                    raise ValueError("geçersiz fiyat")
                new.append({**base, "price": price, "status": "pending", "error": None})
            except Exception as exc:  # noqa: BLE001  eski model fiyatı kullanılmaz
                new.append({**base, "price": None, "status": "unavailable",
                            "error": f"Anlık fiyat alınamadı: {exc}"})
    cap = int(cfg.get("price_history_max", 400))
    return (records + new)[-cap:]

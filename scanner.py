"""Coin Radar ana tarama akışı. Yatırım tavsiyesi değildir."""
from __future__ import annotations

import json
import math
import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from radar import model, risk
from radar.data import Binance
from radar.features import FEATURES, add_cross_section, add_futures, features, labels
from radar.price_history import update_history

ROOT = Path(__file__).resolve().parent
LABEL_VERSION = "first_touch_v1"

LIMITATIONS = [
    "Order book yalnızca güncel snapshot'tır; eğitim özelliği olarak kullanılmaz.",
    "Tarihsel likidasyon verisi yoktur (historical liquidation unavailable).",
    "Monitoring 'unknown' güvenli anlamına gelmez; veri yoksa uyarı raporlanamamıştır.",
    "Güncel evren/likidite seçimi nedeniyle survivorship bias vardır.",
    "Cross-sectional özellikler (rank_ret24, rank_volx, breadth24) coin sayısı zamanla değişebildiği için tutarsız olabilir.",
    "Risk filtresi kural tabanlıdır, tasfiye olmayacağını garanti etmez; tarihsel likidasyon verisi yoktur.",
    "Güven etiketi yalnızca veri yeterliliğidir, istatistiksel güven aralığı değildir.",
    "Yatırım tavsiyesi değildir.",
]


class Skip(Exception):
    pass


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, 6) if math.isfinite(v) else None


def price_num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return float(f"{v:.10g}") if math.isfinite(v) else None


def sanitize(o):
    if isinstance(o, dict):
        return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return o


def load_config():
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def _path(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def _ts(x):
    t = pd.Timestamp(x)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


def _iso(t):
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%S")


def resolve(pending, dfs, now, cfg):
    """Süresi dolan kayıtları ilk temas kuralıyla sonuçlandırır. -> (done, keep)."""
    H = int(cfg["horizon_hours"])
    hour = pd.Timedelta(hours=1)
    now = _ts(now)
    done, keep = [], []
    for r in pending or []:
        t0 = _ts(r["t"])
        df = dfs.get(r["sym"])
        win = None
        if df is not None and len(df):
            w = df.reindex(pd.date_range(t0, periods=H, freq="h"))
            if not w[["o", "h", "l"]].isna().any().any():
                win = w
        if win is None:
            # Eksik mum veya coin verisi yok: sessizce sonuçlandırılmaz.
            if now - t0 < 3 * H * hour:
                keep.append(r)
            continue
        ref = r.get("price")
        ref = float(ref) if ref is not None else float(win["o"].iloc[0])
        thr = float(r.get("threshold", cfg["threshold"]))
        hh, ll = win["h"].to_numpy(float), win["l"].to_numpy(float)
        iu = np.flatnonzero(hh >= ref * (1 + thr))
        idn = np.flatnonzero(ll <= ref * (1 - thr))
        fu = int(iu[0]) if len(iu) else None
        fd = int(idn[0]) if len(idn) else None
        if fu is None and fd is None:
            result = "yok"
        elif fd is None:
            result = "yukari"
        elif fu is None:
            result = "asagi"
        elif fu < fd:
            result = "yukari"
        elif fd < fu:
            result = "asagi"
        else:
            result = "belirsiz"
        if result == "belirsiz":
            hit = None
        elif r["side"] == "up":
            hit = result == "yukari"
        else:
            hit = result == "asagi"
        done.append({
            "t": r["t"], "sym": r["sym"], "side": r["side"], "p": r.get("p"),
            "p_dir": r.get("p_dir"), "price": price_num(ref), "reference_price": price_num(ref),
            "threshold": thr, "result": result, "hit": hit,
            "max_up": num(hh.max() / ref - 1), "max_dn": num(ll.min() / ref - 1),
        })
    return done, keep


def results_summary(track, cfg=None):
    recs = list(track or [])

    def side(s):
        rs = [r for r in recs if r.get("side") == s and r.get("hit") is not None]
        hits = sum(1 for r in rs if r["hit"] is True)
        return {"n": len(rs), "hits": hits, "rate": (hits / len(rs)) if rs else None}

    def avg(key):
        v = [r[key] for r in recs if isinstance(r.get(key), (int, float)) and math.isfinite(r[key])]
        return (sum(v) / len(v)) if v else None

    by_day: dict = {}
    for r in recs:
        try:
            d = _ts(r["t"]).date()
        except Exception:  # noqa: BLE001
            continue
        by_day.setdefault(d, []).append(r)
    daily = []
    if by_day:
        last = max(by_day)
        for d in sorted(by_day):
            if d <= last - timedelta(days=14):
                continue
            rs = [r for r in by_day[d] if r.get("hit") is not None]
            hits = sum(1 for r in rs if r["hit"] is True)
            daily.append({"date": d.isoformat(), "n": len(rs), "hits": hits,
                          "rate": (hits / len(rs)) if rs else None})
    return {
        "total": len(recs), "up": side("up"), "dn": side("dn"),
        "ambiguous": sum(1 for r in recs if r.get("result") == "belirsiz"),
        "avg_max_up": avg("max_up"), "avg_max_dn": avg("max_dn"), "daily": daily,
    }


def _corr_json(corr):
    cols = list(corr.columns)
    return {"features": cols,
            "matrix": [[num(corr.iloc[i, j]) for j in range(len(cols))] for i in range(len(cols))]}


def _fs(bundle):
    if bundle is None:
        return None
    return {"selected": bundle["features"], "dropped": bundle["dropped"],
            "importance": bundle["importance"], "correlation": _corr_json(bundle["correlation"])}


def _brief(m):
    return {k: m.get(k) for k in ("auc", "brier", "base_rate", "precision_top10", "test_rows")}


def _atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main(cfg=None, now=None, api=None):
    cfg = cfg or load_config()
    H = int(cfg["horizon_hours"])
    if cfg["sample_stride_hours"] < H:
        raise ValueError("sample_stride_hours, horizon_hours değerinden küçük olamaz")
    api = api or Binance(cfg)
    now = _ts(now) if now is not None else pd.Timestamp.now("UTC").tz_localize(None)
    need = int(cfg["min_history_hours"])

    uni = api.universe()
    btc = api.klines("BTCUSDT")
    if len(btc) < need:
        raise RuntimeError("BTCUSDT geçmişi min_history_hours değerinden kısa")

    frames, dfs, ctx, skipped = [], {}, {}, []
    for t in uni:
        sym = t["symbol"]
        name = sym[:-4]
        try:
            df = btc if sym == "BTCUSDT" else api.klines(sym)
            if len(df) < need:
                raise Skip("geçmiş kısa")
            tail = df.index[-need:]
            if not (tail[-1] - tail[0] == pd.Timedelta(hours=need - 1) and (np.diff(tail.values) == np.timedelta64(1, "h")).all()):
                raise Skip("son saatlerde kesinti var")
            try:
                book = api.book(sym)
            except Exception as exc:  # noqa: BLE001
                raise Skip(f"order book alınamadı: {exc}")
            if book["spread"] > cfg["max_spread_pct"] or min(book["bid_depth_usdt"], book["ask_depth_usdt"]) < cfg["min_depth_usdt_per_side"]:
                raise Skip("spread/derinlik filtresi")
            gaps = np.flatnonzero(np.diff(df.index.values) > np.timedelta64(1, "h"))
            if len(gaps):
                df = df.iloc[gaps[-1] + 1:]
            fut = api.futures_history(sym)
            f = add_futures(features(df, btc, cfg), fut)
            lab = labels(df, cfg["threshold"], H)
            f["y_up_fixed"], f["y_dn_fixed"] = lab["y_up"], lab["y_dn"]
            if cfg.get("atr_target_enabled"):
                thr = (f["atr14"] * cfg["atr_multiplier"]).clip(cfg["atr_min_threshold"], cfg["atr_max_threshold"])
                lab2 = labels(df, thr, H)
                f["y_up_atr"], f["y_dn_atr"] = lab2["y_up"], lab2["y_dn"]
            f.insert(0, "sym", name)
            f.insert(0, "time", f.index.to_numpy())
            frames.append(f.reset_index(drop=True))
            dfs[name] = df
            ctx[name] = {
                "book": book, "monitoring": Binance.monitoring(t.get("info")),
                "oi": fut.get("current_oi"), "errors": fut.get("errors", []),
                "volume": num(t.get("quoteVolume")), "chg24": num(t.get("priceChangePercent")),
            }
            print(f"[ok]   {sym}: {len(df)} mum")
        except Exception as exc:  # noqa: BLE001
            skipped.append({"symbol": sym, "reason": str(exc)})
            print(f"[skip] {sym}: {exc}")
    if not frames:
        raise RuntimeError("Hiç coin işlenemedi; eski çıktılar güncellenmedi")

    full = pd.concat(frames, ignore_index=True).sort_values("time", kind="stable").reset_index(drop=True)
    full = add_cross_section(full)
    data = full.dropna(subset=["ret120", "vol_zscore", "btc_ret24"])

    res_up = model.evaluate(data, "y_up_fixed", cfg, with_direction=True)
    res_dn = model.evaluate(data, "y_dn_fixed", cfg)
    comparison = {"atr_enabled": bool(cfg.get("atr_target_enabled")),
                  "fixed": {"up": _brief(res_up["metrics"]), "dn": _brief(res_dn["metrics"])}, "atr": None}
    if cfg.get("atr_target_enabled"):
        try:
            a_up = model.evaluate(data, "y_up_atr", cfg, final=False)
            a_dn = model.evaluate(data, "y_dn_atr", cfg, final=False)
            comparison["atr"] = {"up": _brief(a_up["metrics"]), "dn": _brief(a_dn["metrics"])}
        except ValueError as exc:
            comparison["atr"] = {"error": str(exc)}

    bu, bd, bdir = res_up["bundle"], res_dn["bundle"], res_up["dir_bundle"]
    rows = full.groupby("sym", sort=False).tail(1).reset_index(drop=True)
    p_up, p_dn = model.predict(bu, rows), model.predict(bd, rows)
    p_dir = model.predict(bdir, rows) if bdir is not None else None
    why_up, why_dn = model.explain(bu, rows), model.explain(bd, rows)
    why_dir = model.explain(bdir, rows) if bdir is not None else None
    conf_up, conf_dn = model.confidences(bu, rows, cfg), model.confidences(bd, rows, cfg)

    coins = []
    for i in range(len(rows)):
        row = rows.iloc[i]
        name = row["sym"]
        c, df = ctx[name], dfs[name]
        closes = df["c"].tail(72).to_numpy(float)
        rk = risk.assess(row.to_dict(), df, c["book"], c["monitoring"], c["oi"], cfg, quote_volume=c["volume"])
        coins.append({
            "symbol": name, "price": price_num(df["c"].iloc[-1]), "chg24": c["chg24"], "volume": c["volume"],
            "p_up": num(p_up[i]), "p_dn": num(p_dn[i]),
            "p_dir": num(p_dir[i]) if p_dir is not None else None,
            "vol_zscore": num(row["vol_zscore"]), "book": sanitize(c["book"]),
            "monitoring": c["monitoring"], "current_oi": num(c["oi"]), "futures_errors": c["errors"],
            "risk": rk, "spark": [num(x / closes[0]) for x in closes],
            "ind": {f: num(row[f]) for f in FEATURES},
            "why_up": why_up[i], "why_dn": why_dn[i], "why_dir": why_dir[i] if why_dir is not None else [],
            "confidence_up": conf_up[i], "confidence_dn": conf_dn[i],
        })

    out_path, rep_path = _path(cfg["output"]), _path(cfg["report_output"])
    try:
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        if not isinstance(prev, dict):
            prev = {}
    except Exception:  # noqa: BLE001
        prev = {}

    ph = update_history(prev.get("price_history"), coins, api, cfg, now)
    if prev.get("label_version") != LABEL_VERSION:
        old_pending, old_track = [], []
    else:
        old_pending, old_track = prev.get("pending") or [], prev.get("track") or []

    done, keep = resolve(old_pending, dfs, now, cfg)
    track = (done + old_track)[:400]
    t0 = _iso(now.floor("h") + pd.Timedelta(hours=1))
    existing = {(r["t"], r["sym"], r["side"]) for r in keep + track}
    new = []
    for side, key in (("up", "p_up"), ("dn", "p_dn")):
        for c in risk.pick(coins, side, cfg, cfg["top_k"]):
            if (t0, c["symbol"], side) in existing:
                continue
            new.append({"t": t0, "sym": c["symbol"], "side": side, "p": c[key], "p_dir": c["p_dir"],
                        "price": None, "reference_price": None, "threshold": cfg["threshold"]})
    pending = (keep + new)[-200:]

    metrics_up = {k: v for k, v in res_up["metrics"].items() if k != "direction"}
    metrics_up["folds"] = res_up["folds"]
    metrics_dn = dict(res_dn["metrics"])
    metrics_dn["folds"] = res_dn["folds"]
    out = {
        "generated": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "label_version": LABEL_VERSION,
        "horizon": H, "threshold": cfg["threshold"],
        "metrics": {"up": metrics_up, "dn": metrics_dn, "direction": res_up["metrics"].get("direction")},
        "importance": {"up": bu["importance"], "dn": bd["importance"],
                       "dir": bdir["importance"] if bdir is not None else []},
        "coins": coins, "pending": pending, "track": track,
        "results_summary": results_summary(track, cfg), "price_history": ph,
        "meta": {
            "coins": len(coins), "candles": int(len(full)), "train_rows": bu["train_rows"],
            "features": len(FEATURES), "data_from": str(full["time"].min()), "data_to": str(full["time"].max()),
            "filters": {k: cfg.get(k) for k in ("risk_filter_enabled", "direction_filter_enabled",
                                                "direction_up_min", "direction_dn_max", "top_k")},
        },
    }
    report = {
        "generated": out["generated"], "config": cfg, "comparison": comparison,
        "feature_selection": {"up": _fs(bu), "dn": _fs(bd), "dir": _fs(bdir)},
        "skipped": skipped, "risk_summary": risk.summarize(coins), "limitations": LIMITATIONS,
    }
    # Önce her ikisini de serileştir; hata olursa hiçbir dosyaya yazma.
    kw = dict(ensure_ascii=False, allow_nan=False)
    rep_text = json.dumps(sanitize(report), **kw)
    out_text = json.dumps(sanitize(out), **kw)
    _atomic_write(rep_path, rep_text)
    _atomic_write(out_path, out_text)
    print(f"Tamam: {len(coins)} coin, {len(skipped)} atlandı, p_dir={'var' if bdir is not None else 'yok'}")
    return out


if __name__ == "__main__":
    main()

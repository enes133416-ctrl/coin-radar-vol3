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
    "Futures API'si bölge engeli verirse OI/long-short verileri data.binance.vision arşivinden sabit gecikmeyle (varsayılan 48 saat) alınır; funding bu durumda yoktur.",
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


def resolve(pending, dfs, now, cfg, fetch=None):
    """Süresi dolan kayıtları ilk temas kuralıyla sonuçlandırır. -> (done, keep).

    Coin bu taramada evrende yoksa `fetch(sym)` ile mumları ayrıca çekilir. 3×horizon sonra hâlâ
    veri yoksa kayıt sessizce silinmez; `result="veri_yok"` olarak deftere yazılır.
    """
    H = int(cfg["horizon_hours"])
    hour = pd.Timedelta(hours=1)
    now = _ts(now)
    done, keep = [], []
    for r in pending or []:
        t0 = _ts(r["t"])
        if now < t0 + H * hour:
            keep.append(r)  # pencere henüz kapanmadı
            continue
        df = dfs.get(r["sym"])
        if df is None and fetch is not None:
            try:
                df = fetch(r["sym"])
            except Exception:  # noqa: BLE001
                df = None
            dfs[r["sym"]] = df
        win = None
        if df is not None and len(df):
            w = df.reindex(pd.date_range(t0, periods=H, freq="h"))
            if not w[["o", "h", "l"]].isna().any().any():
                win = w
        if win is None:
            if now - t0 < 3 * H * hour:
                keep.append(r)
            else:
                done.append({**_base(r), "price": r.get("price"), "reference_price": r.get("price"),
                             "result": "veri_yok", "hit": None, "max_up": None, "max_dn": None,
                             "close_ret": None, "hit_hours": None})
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
        own = fu if r["side"] == "up" else fd
        last_c = win["c"].iloc[-1] if "c" in win else np.nan
        done.append({
            **_base(r), "price": price_num(ref), "reference_price": price_num(ref),
            "threshold": thr, "result": result, "hit": hit,
            "max_up": num(hh.max() / ref - 1), "max_dn": num(ll.min() / ref - 1),
            "close_ret": num(last_c / ref - 1) if pd.notna(last_c) else None,
            "hit_hours": (own + 1) if (hit and own is not None) else None,
        })
    return done, keep


def _base(r):
    keys = ("t", "sym", "side", "p", "p_dir", "p_other", "rank", "risk", "threshold")
    return {k: r.get(k) for k in keys if k in r}


P_BINS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0001]


def results_summary(track, cfg=None, days=30):
    recs = list(track or [])
    scored = [r for r in recs if r.get("hit") is not None]

    def stats(rs):
        rs = [r for r in rs if r.get("hit") is not None]
        hits = sum(1 for r in rs if r["hit"] is True)
        return {"n": len(rs), "hits": hits, "rate": (hits / len(rs)) if rs else None}

    def side(s):
        out = stats([r for r in scored if r.get("side") == s])
        ps = [r["p"] for r in scored if r.get("side") == s and isinstance(r.get("p"), (int, float))]
        out["avg_p"] = (sum(ps) / len(ps)) if ps else None
        hh = sorted(r["hit_hours"] for r in scored if r.get("side") == s and r.get("hit_hours"))
        out["median_hit_hours"] = hh[len(hh) // 2] if hh else None
        return out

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
            if d <= last - timedelta(days=days):
                continue
            rs = [r for r in by_day[d] if r.get("hit") is not None]
            hits = sum(1 for r in rs if r["hit"] is True)
            row = {"date": d.isoformat(), "n": len(rs), "hits": hits,
                   "rate": (hits / len(rs)) if rs else None}
            for s in ("up", "dn"):
                st = stats([r for r in rs if r.get("side") == s])
                row[s] = {"n": st["n"], "hits": st["hits"]}
            daily.append(row)

    buckets = {}
    for s in ("up", "dn"):
        rows = []
        for lo, hi in zip(P_BINS[:-1], P_BINS[1:]):
            rs = [r for r in scored if r.get("side") == s and isinstance(r.get("p"), (int, float))
                  and lo <= r["p"] < hi]
            if not rs:
                continue
            st = stats(rs)
            rows.append({"lo": lo, "hi": min(hi, 1.0), **st,
                         "avg_p": sum(r["p"] for r in rs) / len(rs)})
        buckets[s] = rows

    return {
        "total": len(recs), "scored": len(scored), "up": side("up"), "dn": side("dn"),
        "ambiguous": sum(1 for r in recs if r.get("result") == "belirsiz"),
        "no_data": sum(1 for r in recs if r.get("result") == "veri_yok"),
        "avg_max_up": avg("max_up"), "avg_max_dn": avg("max_dn"), "avg_close_ret": avg("close_ret"),
        "daily": daily, "buckets": buckets,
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


def _load_json(path):
    try:
        v = json.loads(Path(path).read_text(encoding="utf-8"))
        return v if isinstance(v, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def direction_mode(cfg, dir_metrics, p_dir):
    """Yön modeli walk-forward'da yeterince iyi değilse (veya tüm coinlere aynı değeri veriyorsa)
    p_dir filtresi listeyi anlamsızca boşaltır; bu durumda p_up/p_dn dengesine geçilir."""
    auc = (dir_metrics or {}).get("dir_auc")
    if p_dir is None or auc is None or not math.isfinite(auc):
        return "balance", "yön modeli kurulamadı"
    if auc < float(cfg.get("direction_min_auc", 0.55)):
        return "balance", f"yön modeli AUC {auc:.3f} < {cfg.get('direction_min_auc', 0.55)}"
    if float(np.nanstd(p_dir)) < 1e-4:
        return "balance", "yön skoru tüm coinlerde aynı"
    return "p_dir", f"yön modeli AUC {auc:.3f}"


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
    futures_errors = 0
    for t in uni:
        sym = t["symbol"]
        name = sym[:-4]
        try:
            # Önce ucuz kontrol: order book. Elenecek coin için mum geçmişi hiç indirilmez.
            try:
                book = api.book(sym)
            except Exception as exc:  # noqa: BLE001
                raise Skip(f"order book alınamadı: {exc}")
            if book["spread"] > cfg["max_spread_pct"] or min(book["bid_depth_usdt"], book["ask_depth_usdt"]) < cfg["min_depth_usdt_per_side"]:
                raise Skip("spread/derinlik filtresi")
            df = btc if sym == "BTCUSDT" else api.klines(sym)
            if len(df) < need:
                raise Skip("geçmiş kısa")
            tail = df.index[-need:]
            if not (tail[-1] - tail[0] == pd.Timedelta(hours=need - 1) and (np.diff(tail.values) == np.timedelta64(1, "h")).all()):
                raise Skip("son saatlerde kesinti var")
            gaps = np.flatnonzero(np.diff(df.index.values) > np.timedelta64(1, "h"))
            if len(gaps):
                df = df.iloc[gaps[-1] + 1:]
            fut = api.futures_history(sym)
            futures_errors += len(fut.get("errors", []))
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
                "oi": fut.get("current_oi"), "has_futures": bool(fut.get("oi") or fut.get("funding")),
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
    dmode, dnote = direction_mode(cfg, res_up["metrics"].get("direction"), p_dir)
    sel = dict(cfg, direction_mode=dmode)

    coins = []
    for i in range(len(rows)):
        row = rows.iloc[i]
        name = row["sym"]
        c, df = ctx[name], dfs[name]
        closes = df["c"].tail(72).to_numpy(float)
        rk = risk.assess(row.to_dict(), df, c["book"], c["monitoring"], c["oi"], cfg, quote_volume=c["volume"])
        pu, pd_ = num(p_up[i]), num(p_dn[i])
        coins.append({
            "symbol": name, "price": price_num(df["c"].iloc[-1]), "chg24": c["chg24"], "volume": c["volume"],
            "p_up": pu, "p_dn": pd_,
            "p_dir": num(p_dir[i]) if p_dir is not None else None,
            "lean": num(pu / (pu + pd_)) if pu is not None and pd_ is not None and pu + pd_ > 0 else None,
            "vol_zscore": num(row["vol_zscore"]), "book": sanitize(c["book"]),
            "monitoring": c["monitoring"], "current_oi": num(c["oi"]), "has_futures": c["has_futures"],
            "risk": rk, "spark": [num(x / closes[0]) for x in closes],
            "ind": {f: num(row[f]) for f in FEATURES},
            "why_up": why_up[i], "why_dn": why_dn[i], "why_dir": why_dir[i] if why_dir is not None else [],
            "confidence_up": conf_up[i], "confidence_dn": conf_dn[i],
        })

    out_path, rep_path = _path(cfg["output"]), _path(cfg["report_output"])
    # Kayıt defteri data.json'un yanında ayrı dosyada tutulur (data.json'u şişirmeden uzun geçmiş).
    led_path = _path(cfg["ledger_output"]) if cfg.get("ledger_output") else out_path.with_name("ledger.json")
    prev = _load_json(out_path)
    led = _load_json(led_path)
    if not led:  # ilk geçiş: eski data.json içindeki defteri devral
        led = {k: prev.get(k) for k in ("pending", "track", "price_history")}
        led["label_version"] = prev.get("label_version")

    ph = update_history(led.get("price_history"), coins, api, sel, now)
    if led.get("label_version") != LABEL_VERSION:
        old_pending, old_track = [], []
    else:
        old_pending, old_track = led.get("pending") or [], led.get("track") or []

    def fetch(name):
        return api.klines(name + "USDT", pages=1) if isinstance(api, Binance) else api.klines(name + "USDT")

    done, keep = resolve(old_pending, dfs, now, cfg, fetch=fetch)
    track = (done + old_track)[: int(cfg.get("ledger_max_track", 5000))]
    t0 = _iso(now.floor("h") + pd.Timedelta(hours=1))
    t0_ts = _ts(t0)
    existing = {(r["t"], r["sym"], r["side"]) for r in keep + track}
    # Aynı coin+yön için 24 saatlik penceresi hâlâ açık bir kayıt varsa yenisi eklenmez:
    # örtüşen pencereler aynı hareketi birden çok kez sayıp istatistiği şişirir.
    open_windows = {(r["sym"], r["side"]) for r in keep if t0_ts - _ts(r["t"]) < pd.Timedelta(hours=H)}
    new = []
    for side, key, other in (("up", "p_up", "p_dn"), ("dn", "p_dn", "p_up")):
        for rank, c in enumerate(risk.pick(coins, side, sel, cfg["top_k"]), 1):
            if (t0, c["symbol"], side) in existing or (c["symbol"], side) in open_windows:
                continue
            new.append({"t": t0, "sym": c["symbol"], "side": side, "p": c[key], "p_other": c[other],
                        "p_dir": c["p_dir"], "rank": rank, "risk": (c.get("risk") or {}).get("level"),
                        "price": None, "reference_price": None, "threshold": cfg["threshold"]})
    pending = (keep + new)[-int(cfg.get("ledger_max_pending", 500)):]
    summary = results_summary(track, cfg)

    metrics_up = {k: v for k, v in res_up["metrics"].items() if k != "direction"}
    metrics_up["folds"] = res_up["folds"]
    metrics_dn = dict(res_dn["metrics"])
    metrics_dn["folds"] = res_dn["folds"]
    fsrc = getattr(api, "futures_source", "live")
    generated = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    out = {
        "generated": generated, "label_version": LABEL_VERSION,
        "horizon": H, "threshold": cfg["threshold"],
        "metrics": {"up": metrics_up, "dn": metrics_dn, "direction": res_up["metrics"].get("direction")},
        "importance": {"up": bu["importance"], "dn": bd["importance"],
                       "dir": bdir["importance"] if bdir is not None else []},
        "coins": coins, "pending": pending, "track": track[:300],
        "results_summary": summary, "ledger": led_path.name,
        "meta": {
            "coins": len(coins), "candles": int(len(full)), "train_rows": bu["train_rows"],
            "features": len(FEATURES), "data_from": str(full["time"].min()), "data_to": str(full["time"].max()),
            "universe": {"considered": len(uni), "used": len(coins), "skipped": len(skipped)},
            "futures": {"source": fsrc, "reason": getattr(api, "futures_block_reason", None),
                        "lag_hours": int(cfg.get("futures_archive_lag_hours", 48)) if fsrc == "archive" else 1,
                        "coins_with_data": sum(1 for c in coins if c["has_futures"])},
            "direction": {"mode": dmode, "note": dnote, "min_auc": cfg.get("direction_min_auc", 0.55)},
            "filters": {**{k: cfg.get(k) for k in ("risk_filter_enabled", "direction_filter_enabled",
                                                   "direction_up_min", "direction_dn_max", "top_k")},
                        "direction_mode": dmode},
        },
    }
    ledger = {"generated": generated, "label_version": LABEL_VERSION, "pending": pending,
              "track": track, "price_history": ph}
    report = {
        "generated": out["generated"], "config": cfg, "comparison": comparison,
        "feature_selection": {"up": _fs(bu), "dn": _fs(bd), "dir": _fs(bdir)},
        "skipped": skipped, "risk_summary": risk.summarize(coins), "limitations": LIMITATIONS,
        "futures_errors": futures_errors,
    }
    # Önce hepsini serileştir; hata olursa hiçbir dosyaya yazma.
    kw = dict(ensure_ascii=False, allow_nan=False)
    rep_text = json.dumps(sanitize(report), **kw)
    out_text = json.dumps(sanitize(out), **kw)
    led_text = json.dumps(sanitize(ledger), **kw)
    _atomic_write(rep_path, rep_text)
    _atomic_write(led_path, led_text)
    _atomic_write(out_path, out_text)
    print(f"Tamam: {len(coins)} coin, {len(skipped)} atlandı, futures={fsrc}, yön={dmode} ({dnote}), "
          f"yeni kayıt={len(new)}, sonuçlanan={len(done)}")
    return out


if __name__ == "__main__":
    main()

"""Özellik seti ablasyonu: 11 set, zaman sıralı train/calibration/test, 24 saat purge.

Metrikler: AUC, Brier, BSS, top10 precision, EV (R). Hedef: triple-barrier (3 ATR yukarı / 1 ATR aşağı).
Varsayılan veri sentetik; --real Binance public klines. Kullanım:  python ablasyon.py [--real] [--cost 0.05]
Sonuçlar gerçek edge garantisi vermez.
"""
import argparse

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from gostergeler import FAMILIES, feature_frame, real_market, synthetic_market, triple_barrier

PURGE_H = 24
PARAMS = dict(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, verbose=-1, n_jobs=2, random_state=42)


def feature_sets():
    f = FAMILIES
    allc = [c for v in f.values() for c in v]
    return {
        "trend": f["trend"], "momentum": f["momentum"], "volatility": f["volatility"], "flow": f["flow"],
        "orderflow": f["orderflow"], "position": f["position"],
        "trend+momentum": f["trend"] + f["momentum"],
        "volatility+position": f["volatility"] + f["position"],
        "flow+orderflow": f["flow"] + f["orderflow"],
        "hepsi-orderflow": [c for c in allc if c not in f["orderflow"]],
        "hepsi": allc,
    }


def build(market):
    parts = []
    for sym, df in market.items():
        d = feature_frame(df)
        d["y"] = triple_barrier(df)
        d["t"] = d.index
        d["sym"] = sym
        parts.append(d.iloc[200:])
    return pd.concat(parts).sort_values("t").reset_index(drop=True)


def run_set(d, cols, cost, up=3.0, dn=1.0):
    times = np.sort(d["t"].unique())
    gap = np.timedelta64(PURGE_H, "h")
    t_cal, t_test = times[int(len(times) * 0.6)], times[int(len(times) * 0.8)]
    ok = d.dropna(subset=cols + ["y"])
    tr = ok[ok["t"] < t_cal - gap]
    ca = ok[(ok["t"] >= t_cal) & (ok["t"] < t_test - gap)]
    te = ok[ok["t"] >= t_test]
    # 24 saatlik örnekleme (örtüşen etiketleri azaltır)
    thin = lambda x: x[(x["t"].dt.hour == 0)]
    tr, ca = thin(tr), thin(ca)
    if tr["y"].nunique() < 2 or ca["y"].nunique() < 2 or te["y"].nunique() < 2:
        return None
    m = LGBMClassifier(**PARAMS).fit(tr[cols], tr["y"])
    iso = IsotonicRegression(out_of_bounds="clip").fit(m.predict_proba(ca[cols])[:, 1], ca["y"])
    p = iso.predict(m.predict_proba(te[cols])[:, 1])
    y = te["y"].to_numpy()
    brier = float(np.mean((p - y) ** 2))
    base = float(np.mean((y.mean() - y) ** 2))
    t10 = te.assign(p=p).sort_values(["t", "p"], ascending=[True, False]).groupby("t").head(10)
    prec = float(t10["y"].mean())
    ev = prec * (up - cost) - (1 - prec) * (dn + cost)  # R = 1 ATR
    return {"auc": roc_auc_score(y, p), "brier": brier, "bss": 1 - brier / base if base > 0 else np.nan,
            "top10": prec, "ev": ev, "n": len(te)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--cost", type=float, default=0.05, help="ATR cinsinden tur maliyeti")
    a = ap.parse_args()
    if a.real:
        mk = real_market(["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT"])
    else:
        mk = synthetic_market(4000, 20, seed=5, drift=0.002, drift_source="flow")
    d = build(mk)
    print(f"Veri: {'GERÇEK' if a.real else 'SENTETİK'}, {len(d)} satır, baz oran {d['y'].mean():.3f}")
    print(f"{'set':<22}{'AUC':>7}{'Brier':>8}{'BSS':>8}{'top10':>8}{'EV(R)':>8}{'n':>8}")
    for name, cols in feature_sets().items():
        r = run_set(d, [c for c in cols if c in d.columns], a.cost)
        if r is None:
            print(f"{name:<22} yetersiz sınıf örneği")
            continue
        print(f"{name:<22}{r['auc']:>7.3f}{r['brier']:>8.4f}{r['bss']:>8.3f}{r['top10']:>8.3f}{r['ev']:>8.2f}{r['n']:>8}")
    print("\nUyarı: sonuçlar gerçek edge garantisi vermez; yatırım tavsiyesi değildir.")


if __name__ == "__main__":
    main()

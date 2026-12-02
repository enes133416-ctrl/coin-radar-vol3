"""Sinyal enjeksiyon testi: boru hattı gerçek bir sinyali doğru aileden yakalıyor mu?

Senaryolar: control (sinyal yok), flow (taker imbalance), momentum (geçmiş getiri).
Kontrol AUC ~0.50 olmalı; enjekte edilen sinyal doğru ailede en yüksek AUC'yi vermeli.
Kullanım:  python sinyal_testi.py
Sentetik veri; gerçek piyasa edge'i hakkında bir şey söylemez.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

from gostergeler import FAMILIES, feature_frame, synthetic_market

PURGE = 6
PARAMS = dict(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=2, random_state=1)


def dataset(market):
    parts = []
    for sym, df in market.items():
        f = feature_frame(df)
        fut = df["c"].shift(-PURGE) / df["c"] - 1  # gelecek 6 saatlik getiri (yalnızca etiket)
        f["y"] = (fut > 0).astype(float).where(fut.notna())
        f["t"] = f.index
        parts.append(f.iloc[200:].dropna())
    return pd.concat(parts).sort_values("t")


def family_auc(d):
    times = np.sort(d["t"].unique())
    cut = times[int(len(times) * 0.7)]
    train = d[d["t"] < cut - np.timedelta64(PURGE, "h")]
    test = d[d["t"] >= cut]
    res = {}
    for fam, cols in FAMILIES.items():
        cols = [c for c in cols if c in d.columns]
        m = LGBMClassifier(**PARAMS).fit(train[cols], train["y"])
        res[fam] = roc_auc_score(test["y"], m.predict_proba(test[cols])[:, 1])
    return res


def main():
    scenarios = [("control", dict(drift=0.0), None), ("flow", dict(drift=0.003, drift_source="flow"), "orderflow"),
                 ("momentum", dict(drift=0.003, drift_source="momentum"), "momentum")]
    ok = True
    for name, kw, expect in scenarios:
        d = dataset(synthetic_market(3500, 15, seed=7, **kw))
        res = family_auc(d)
        best = max(res, key=res.get)
        print(f"\n[{name}]  " + "  ".join(f"{k}={v:.3f}" for k, v in res.items()))
        if expect is None:
            passed = all(abs(v - 0.5) < 0.03 for v in res.values())
            print("  kontrol AUC ~0.50:", "GEÇTİ" if passed else "KALDI")
        else:
            accept = {expect, "flow"} if expect == "orderflow" else {expect, "trend"}
            passed = best in accept and res[best] > 0.52
            print(f"  en iyi aile: {best} -> beklenen {sorted(accept)}:", "GEÇTİ" if passed else "KALDI")
        ok &= passed
    print("\nGenel:", "GEÇTİ" if ok else "KALDI", "(sentetik test; gerçek edge garantisi değildir)")


if __name__ == "__main__":
    main()

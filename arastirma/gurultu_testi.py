"""Gürültü testi: sinyalsiz piyasada özellik sayısı arttıkça train-test AUC ayrışması.

5/10/20/35/60 saf gürültü özelliğiyle eğitilir; train AUC yükselirken test AUC ~0.50 kalmalı
(aşırı uyum göstergesi). Kullanım:  python gurultu_testi.py
"""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

from gostergeler import synthetic_market, triple_barrier

PARAMS = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20,
              verbose=-1, n_jobs=2, random_state=3)


def main():
    rng = np.random.default_rng(0)
    rows = []
    for sym, df in synthetic_market(3000, 10, seed=11).items():
        y = triple_barrier(df)
        d = y.to_frame().iloc[200:].dropna()
        d["t"] = d.index
        rows.append(d)
    import pandas as pd

    d = pd.concat(rows).sort_values("t").reset_index(drop=True)
    cut = int(len(d) * 0.7)
    gap = 10 * 24  # purge (satır cinsinden kaba karşılık: 24 saat x 10 coin)
    tr, te = d.iloc[:cut - gap], d.iloc[cut:]
    print(f"train={len(tr)} test={len(te)}  baz oran={d['y_up'].mean():.3f}")
    print(f"{'özellik':>8} {'train AUC':>10} {'test AUC':>9} {'fark':>7}")
    for k in (5, 10, 20, 35, 60):
        Xtr = rng.normal(size=(len(tr), k))
        Xte = rng.normal(size=(len(te), k))
        m = LGBMClassifier(**PARAMS).fit(Xtr, tr["y_up"])
        a_tr = roc_auc_score(tr["y_up"], m.predict_proba(Xtr)[:, 1])
        a_te = roc_auc_score(te["y_up"], m.predict_proba(Xte)[:, 1])
        print(f"{k:>8} {a_tr:>10.3f} {a_te:>9.3f} {a_tr - a_te:>7.3f}")
    print("\nBeklenti: test AUC ~0.50; fark arttıkça aşırı uyum riski büyür (sentetik, gerçek edge değildir).")


if __name__ == "__main__":
    main()

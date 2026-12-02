"""Gösterge korelasyon kümeleri, PCA etkin boyut ve aile içi korelasyon.

Kullanım (arastirma/ klasöründen):  python gostergeler_analiz.py [--real]
Varsayılan: sentetik piyasa. Sonuçlar gerçek edge garantisi vermez.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA

from gostergeler import FAMILIES, feature_frame, real_market, synthetic_market


def pooled(markets):
    return pd.concat([feature_frame(df).iloc[200:] for df in markets.values()]).dropna()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="Binance public verisi kullan")
    ap.add_argument("--threshold", type=float, default=0.3, help="kümeleme mesafe eşiği (1-|rho|)")
    a = ap.parse_args()
    mk = real_market(["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"]) if a.real else synthetic_market(3000, 12)
    X = pooled(mk)
    print(f"Örnek: {len(X)} satır, {X.shape[1]} gösterge ({'gerçek' if a.real else 'SENTETİK'} veri)")
    rho = X.corr(method="spearman").abs()
    dist = 1 - rho.to_numpy()
    cl = AgglomerativeClustering(n_clusters=None, distance_threshold=a.threshold, metric="precomputed",
                                 linkage="average").fit(dist)
    groups = {}
    for name, lab in zip(X.columns, cl.labels_):
        groups.setdefault(lab, []).append(name)
    multi = [g for g in groups.values() if len(g) > 1]
    print(f"\nSpearman kümeleri (|rho| >= {1 - a.threshold:.2f}): {len(groups)} küme, {len(multi)} tanesi çok üyeli")
    for g in multi:
        print("  -", ", ".join(g))
    Z = (X - X.mean()) / (X.std() + 1e-12)
    ev = PCA().fit(Z).explained_variance_
    print(f"\nPCA etkin boyut (katılım oranı): {ev.sum() ** 2 / (ev ** 2).sum():.1f} / {X.shape[1]}")
    cum = np.cumsum(ev) / ev.sum()
    print(f"%90 varyans için bileşen sayısı: {int(np.searchsorted(cum, 0.9) + 1)}")
    print("\nAile içi ortalama |Spearman| korelasyon:")
    for fam, cols in FAMILIES.items():
        cols = [c for c in cols if c in rho.columns]
        if len(cols) < 2:
            continue
        sub = rho.loc[cols, cols].to_numpy()
        print(f"  {fam:<11} {(sub.sum() - len(cols)) / (len(cols) * (len(cols) - 1)):.2f}  ({len(cols)} gösterge)")


if __name__ == "__main__":
    main()

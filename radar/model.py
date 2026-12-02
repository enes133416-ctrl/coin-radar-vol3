"""Zaman sıralı eğitim, purge, kalibrasyon, özellik seçimi ve walk-forward değerlendirme."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from .features import FEATURES

TIME = "time"
EPOCH = pd.Timestamp("1970-01-01")


def _gap(cfg) -> pd.Timedelta:
    return pd.Timedelta(hours=int(cfg["horizon_hours"]))


def assert_no_leakage(train, cal, test, cfg) -> None:
    gap = _gap(cfg)
    if len(train) == 0:
        raise ValueError("Train kümesi boş")
    if len(cal) == 0:
        raise ValueError("Calibration kümesi boş")
    if test is not None and len(test) == 0:
        raise ValueError("Test kümesi boş")
    if not train[TIME].max() + gap < cal[TIME].min():
        raise AssertionError("Train/calibration arasında purge ihlali")
    if test is not None and not cal[TIME].max() + gap < test[TIME].min():
        raise AssertionError("Calibration/test arasında purge ihlali")


def _train_cal(data, start, cfg):
    gap = _gap(cfg)
    cal_end = start - gap
    times = pd.DatetimeIndex(data.loc[data[TIME] < cal_end, TIME].unique()).sort_values()
    if len(times) == 0:
        raise ValueError("Calibration için zaman bulunamadı")
    k = max(1, int(round(len(times) * cfg["calibration_fraction"])))
    cal_start = pd.Timestamp(times[-k])
    train = data[data[TIME] < cal_start - gap]
    cal = data[(data[TIME] >= cal_start) & (data[TIME] < cal_end)]
    return train, cal


def split_at(data, start, end, cfg):
    train, cal = _train_cal(data, start, cfg)
    test = data[(data[TIME] >= start) & (data[TIME] < end)]
    assert_no_leakage(train, cal, test, cfg)
    return train, cal, test


def thin(frame, stride):
    """Sabit UTC fazı: epoch'tan beri saat % stride == 0."""
    hours = (frame[TIME] - EPOCH) // pd.Timedelta(hours=1)
    return frame[(hours % int(stride)) == 0]


def select_features(train, cols, target, cfg):
    d = train.dropna(subset=[target])
    dropped: dict[str, str] = {}
    cand: list[str] = []
    thr = cfg["correlation_threshold"]
    for c in cols:
        s = d[c]
        if s.notna().sum() == 0 or s.nunique(dropna=True) < 2:
            dropped[c] = "sabit veya eksik"
            continue
        for p in cand:
            cc = s.corr(d[p])
            if pd.notna(cc) and abs(cc) > thr:
                dropped[c] = f"korelasyon: {p}"
                break
        else:
            cand.append(c)
    if not cand:
        raise ValueError("Kullanılabilir özellik yok")
    corr = d[list(cols)].corr()
    model = LGBMClassifier(**cfg["model_params"]).fit(d[cand], d[target].astype(int))
    gain = np.asarray(model.booster_.feature_importance("gain"), dtype=float)
    pct = gain / gain.sum() * 100 if gain.sum() > 0 else np.zeros(len(cand))
    order = sorted(range(len(cand)), key=lambda i: -pct[i])
    keep = set()
    for rank, i in enumerate(order):
        if rank < int(cfg["min_features"]) or pct[i] >= cfg["min_importance_pct"]:
            keep.add(cand[i])
    for c in cand:
        if c not in keep:
            dropped[c] = "düşük önem"
    selected = [c for c in cand if c in keep]
    return selected, dropped, corr


def _check_classes(frame, target, cfg, name):
    y = frame[target]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    m = int(cfg["min_class_samples"])
    if n1 < m or n0 < m:
        raise ValueError(f"{name}: sınıf örneği yetersiz (0={n0}, 1={n1})")


def train_model(train, cal, target, cfg, cols=None):
    cols = list(cols or FEATURES)
    stride = cfg["sample_stride_hours"]
    tr = thin(train, stride).dropna(subset=[target])
    ca = thin(cal, stride).dropna(subset=[target])
    _check_classes(tr, target, cfg, "train")
    _check_classes(ca, target, cfg, "calibration")
    selected, dropped, corr = select_features(tr, cols, target, cfg)
    model = LGBMClassifier(**cfg["model_params"]).fit(tr[selected], tr[target].astype(int))
    raw = model.predict_proba(ca[selected])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw, ca[target].astype(float))
    gain = np.asarray(model.booster_.feature_importance("gain"), dtype=float)
    pct = gain / gain.sum() * 100 if gain.sum() > 0 else np.zeros(len(selected))
    imp = sorted(
        [{"f": f, "w": round(float(w), 2)} for f, w in zip(selected, pct)], key=lambda x: -x["w"]
    )
    return {
        "model": model,
        "calibrator": iso,
        "features": selected,
        "dropped": dropped,
        "correlation": corr,
        "importance": imp,
        "train_rows": int(len(tr)),
        "cal_rows": int(len(ca)),
        "cal_events": int((ca[target] == 1).sum()),
    }


def dir_events(df):
    u, d = df["y_up_fixed"], df["y_dn_fixed"]
    ok = u.notna() & d.notna() & ((u + d) == 1)
    out = df[ok].copy()
    out["y_dir"] = out["y_up_fixed"].astype(float)
    return out


def train_direction(train, cal, cfg, cols=None):
    """P(ilk temas yukarı | bir hareket oldu). Yetersiz veri -> None."""
    try:
        return train_model(dir_events(train), dir_events(cal), "y_dir", cfg, cols)
    except ValueError:
        return None


def predict(bundle, X):
    raw = bundle["model"].predict_proba(X[bundle["features"]])[:, 1]
    return bundle["calibrator"].predict(raw)


def explain(bundle, X, top=5):
    """pred_contrib (kalibrasyon öncesi ham skor katkıları); expected value sütunu atılır."""
    feats = bundle["features"]
    Xs = X[feats]
    contrib = np.asarray(bundle["model"].predict(Xs, pred_contrib=True))[:, :-1]
    out = []
    for i in range(len(Xs)):
        idx = np.argsort(-np.abs(contrib[i]))[:top]
        items = []
        for j in idx:
            v = Xs.iloc[i, j]
            v = float(v) if pd.notna(v) and math.isfinite(float(v)) else None
            items.append({"f": feats[j], "v": v, "c": round(float(contrib[i, j]), 4)})
        out.append(items)
    return out


def confidences(bundle, X, cfg):
    """Yalnızca veri yeterliliği etiketi; güven aralığı değildir."""
    miss = X[bundle["features"]].isna().mean(axis=1).to_numpy()
    ev = bundle["cal_events"]
    res = []
    for m in miss:
        if m > cfg["confidence_max_missing_low"] or ev < cfg["confidence_min_events_low"]:
            res.append("düşük")
        elif m > cfg["confidence_max_missing_medium"] or ev < cfg["confidence_min_events_medium"]:
            res.append("orta")
        else:
            res.append("yüksek")
    return res


def _curve(y, p, bins):
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        out.append(
            {
                "lo": round(b / bins, 4),
                "hi": round((b + 1) / bins, 4),
                "mean_probability": float(p[m].mean()) if m.any() else None,
                "event_rate": float(y[m].mean()) if m.any() else None,
                "count": int(m.sum()),
            }
        )
    return out


def metrics(frame, cfg):
    """frame: time, y, p kolonları."""
    d = frame.dropna(subset=["y", "p"])
    if d.empty:
        return {"auc": None, "brier": None, "base_rate": None, "precision_top10": None,
                "hit_rate": None, "top10_rows": 0, "test_rows": 0, "calibration_curve": []}
    y = d["y"].to_numpy(float)
    p = d["p"].to_numpy(float)
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    top = d.sort_values(["time", "p"], ascending=[True, False]).groupby("time", sort=False).head(int(cfg["top_k"]))
    prec = float(top["y"].mean())
    return {
        "auc": auc,
        "brier": float(np.mean((p - y) ** 2)),
        "base_rate": float(y.mean()),
        "precision_top10": prec,
        "hit_rate": prec,
        "top10_rows": int(len(top)),
        "test_rows": int(len(d)),
        "calibration_curve": _curve(y, p, int(cfg["calibration_bins"])),
    }


def dir_metrics(frame, cfg):
    d = frame.dropna(subset=["y", "p"])
    empty = {"dir_auc": None, "dir_brier": None, "dir_base_rate": None,
             "dir_event_rows": int(len(d)), "dir_calibration_curve": None}
    if len(d) < 2 * int(cfg["min_class_samples"]) or d["y"].nunique() < 2:
        return empty
    y = d["y"].to_numpy(float)
    p = d["p"].to_numpy(float)
    return {
        "dir_auc": float(roc_auc_score(y, p)),
        "dir_brier": float(np.mean((p - y) ** 2)),
        "dir_base_rate": float(y.mean()),
        "dir_event_rows": int(len(d)),
        "dir_calibration_curve": _curve(y, p, int(cfg["calibration_bins"])),
    }


def evaluate(data, target, cfg, cols=None, with_direction=False, final=True):
    cols = list(cols or FEATURES)
    times = pd.DatetimeIndex(data[TIME].unique()).sort_values()
    n = len(times)
    F = int(cfg["walk_forward_folds"])
    step = max(1, int(round(n * cfg["test_fraction"])))
    folds, frames, dframes = [], [], []
    for k in range(F):
        ei = n - (F - 1 - k) * step
        si = ei - step
        if si <= 0:
            continue
        start = times[si]
        end = times[ei] if ei < n else times[-1] + pd.Timedelta(hours=1)
        entry = {"fold": k + 1, "test_start": str(start), "test_end": str(end)}
        try:
            train, cal, test = split_at(data, start, end, cfg)
            bundle = train_model(train, cal, target, cfg, cols)
        except ValueError as exc:
            folds.append({**entry, "skipped": str(exc)})
            continue
        p = predict(bundle, test)
        fr = pd.DataFrame({"time": test[TIME].to_numpy(), "y": test[target].to_numpy(float), "p": p})
        frames.append(fr)
        m = metrics(fr, cfg)
        entry.update({"train_rows": bundle["train_rows"], "cal_rows": bundle["cal_rows"]})
        entry.update({kk: vv for kk, vv in m.items() if kk != "calibration_curve"})
        if with_direction:
            db = train_direction(train, cal, cfg, cols)
            if db is not None:
                ev = dir_events(test)
                if len(ev):
                    dfr = pd.DataFrame({"time": ev[TIME].to_numpy(), "y": ev["y_dir"].to_numpy(float),
                                        "p": predict(db, ev)})
                    dframes.append(dfr)
                    entry["direction"] = {kk: vv for kk, vv in dir_metrics(dfr, cfg).items()
                                          if kk != "dir_calibration_curve"}
        folds.append(entry)
    if not frames:
        raise ValueError("Hiçbir walk-forward fold değerlendirilemedi")
    m = metrics(pd.concat(frames, ignore_index=True), cfg)
    if with_direction:
        m["direction"] = (dir_metrics(pd.concat(dframes, ignore_index=True), cfg) if dframes else
                          {"dir_auc": None, "dir_brier": None, "dir_base_rate": None,
                           "dir_event_rows": 0, "dir_calibration_curve": None})
    res = {"metrics": m, "folds": folds, "bundle": None, "dir_bundle": None}
    if final:
        # Sentinel: verinin son zamanından horizon+1 saat sonra; test verisi eğitime/kalibrasyona karışmaz.
        sentinel = data[TIME].max() + _gap(cfg) + pd.Timedelta(hours=1)
        train, cal = _train_cal(data, sentinel, cfg)
        assert_no_leakage(train, cal, None, cfg)
        res["bundle"] = train_model(train, cal, target, cfg, cols)
        if with_direction:
            res["dir_bundle"] = train_direction(train, cal, cfg, cols)
    return res

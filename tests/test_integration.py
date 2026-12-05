import hashlib
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import scanner  # noqa: E402
from radar import risk  # noqa: E402
from radar.features import FEATURES  # noqa: E402

with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as fh:
    CFG = json.load(fh)

H1 = pd.Timedelta(hours=1)


def ms(t):
    return int((pd.Timestamp(t) - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1))


def gen(n, seed, end, wick=False, vol=0.012):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(end=end, periods=n, freq="h")
    v = np.empty(n)
    v[0] = vol
    for i in range(1, n):
        v[i] = vol * np.exp(0.9 * np.log(v[i - 1] / vol) + 0.3 * rng.normal())
    v = np.clip(v, 0.003, 0.05)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 1, n) * v))
    o = np.r_[c[0], c[:-1]]
    if wick:
        h, l = np.maximum(o, c) * 1.3, np.minimum(o, c) * 0.7
    else:
        h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.002, n)))
        l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.002, n)))
    vv = rng.uniform(1e3, 5e3, n)
    tb = vv * rng.uniform(0.3, 0.7, n)
    return pd.DataFrame({"o": o, "h": h, "l": l, "c": c, "v": vv, "tb": tb}, index=idx)


class FakeBinance:
    def __init__(self, now):
        end = now.floor("h") - H1
        self.names = ["BTC", "WICKY"] + [f"C{i:02d}" for i in range(1, 12)]
        self.data = {}
        for i, n in enumerate(self.names):
            self.data[n + "USDT"] = gen(1500, i, end, wick=(n == "WICKY"))

    def universe(self):
        return [{"symbol": n + "USDT", "quoteVolume": "5000000", "priceChangePercent": "1.5",
                 "info": {"symbol": n + "USDT", "baseAsset": n, "quoteAsset": "USDT"}} for n in self.names]

    def klines(self, symbol):
        return self.data[symbol].copy()

    def book(self, symbol):
        return {"mid": 100.0, "spread": 0.0005, "bid_depth_usdt": 2e5, "ask_depth_usdt": 2e5, "depth_truncated": False}

    def futures_history(self, symbol):
        df = self.data[symbol]
        ct = df.index[-500:]
        funding = [{"fundingTime": ms(t), "fundingRate": "0.0001"} for t in df.index[::8]]
        oi = [{"timestamp": ms(t), "sumOpenInterest": str(1000 + i)} for i, t in enumerate(ct)]
        ls = [{"timestamp": ms(t), "longShortRatio": "1.1"} for t in ct]
        return {"funding": funding, "oi": oi, "global_ls": ls, "top_ls": ls, "current_oi": 1500.0, "errors": []}

    def spot(self, path, params=None):
        if path.endswith("/ticker/price"):
            return {"price": str(self.data[params["symbol"]]["c"].iloc[-1])}
        raise RuntimeError("beklenmeyen istek: " + path)


def digest(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


class IntegrationTests(unittest.TestCase):
    def test_scanner_main(self):
        repo_files = [os.path.join(ROOT, "docs", "data.json"), os.path.join(ROOT, "docs", "report.json")]
        before = [digest(p) for p in repo_files]
        now = pd.Timestamp.now("UTC").tz_localize(None)
        cfg = json.loads(json.dumps(CFG))
        cfg["model_params"].update(n_estimators=30, num_leaves=7, min_child_samples=10, n_jobs=1)
        cfg.update(threshold=0.05, min_class_samples=3, walk_forward_folds=2,
                   atr_target_enabled=True, direction_filter_enabled=False, request_delay_seconds=0)
        with tempfile.TemporaryDirectory() as tmp:
            cfg["output"] = os.path.join(tmp, "data.json")
            cfg["report_output"] = os.path.join(tmp, "report.json")
            out = scanner.main(cfg, now=now, api=FakeBinance(now))
            with open(cfg["output"], encoding="utf-8") as fh:
                data = json.load(fh)
            with open(cfg["report_output"], encoding="utf-8") as fh:
                report = json.load(fh)
            with open(os.path.join(tmp, "ledger.json"), encoding="utf-8") as fh:
                ledger = json.load(fh)
            # ikinci tarama 1 saat sonra: açık penceresi olan coin+yön tekrar kaydedilmez
            scanner.main(cfg, now=now + H1, api=FakeBinance(now))
            with open(os.path.join(tmp, "ledger.json"), encoding="utf-8") as fh:
                ledger2 = json.load(fh)

        self.assertEqual(data["label_version"], "first_touch_v1")
        self.assertEqual(len(data["coins"]), 13)
        self.assertEqual(data["meta"]["features"], 55)
        self.assertEqual(len(data["metrics"]["up"]["folds"]), 2)
        self.assertIn("direction", data["metrics"])
        for c in data["coins"]:
            for k in ("risk", "p_dir", "why_dir", "why_up", "why_dn", "spark", "ind", "confidence_up"):
                self.assertIn(k, c)
            self.assertEqual(list(c["ind"].keys()), FEATURES)
            self.assertEqual(len(c["spark"]), 72)
        self.assertTrue(any(c["p_dir"] is not None for c in data["coins"]))
        self.assertIn("results_summary", data)
        self.assertIn("risk_summary", report)
        self.assertIn("fixed", report["comparison"])
        self.assertIn("up", report["comparison"]["atr"])
        for k in ("up", "dn", "dir"):
            self.assertIn(k, report["feature_selection"])

        # riskli (aşırı fitilli) coin takip ve price_history'ye girmemeli
        wicky = next(c for c in data["coins"] if c["symbol"] == "WICKY")
        self.assertEqual(wicky["risk"]["level"], "yüksek")
        self.assertNotIn("WICKY", [r["sym"] for r in data["pending"]])
        self.assertNotIn("WICKY", [r["symbol"] for r in ledger["price_history"]])
        self.assertEqual(data["ledger"], "ledger.json")
        self.assertNotIn("price_history", data)
        self.assertIn(data["meta"]["direction"]["mode"], ("p_dir", "balance"))
        self.assertEqual(data["meta"]["futures"]["source"], "live")

        # price_history: filtre sonrası top_k, doldurma yok (her iki yön)
        expected = risk.pick(data["coins"], "up", cfg, cfg["top_k"])
        ph_up = [r for r in ledger["price_history"] if r["side"] == "up"]
        self.assertEqual([r["symbol"] for r in ph_up], [c["symbol"] for c in expected])
        self.assertEqual(len(ph_up), min(cfg["top_k"], 12))
        self.assertTrue(all(r["status"] == "pending" for r in ledger["price_history"]))

        # defter birikimi: ikinci taramada yinelenen (örtüşen) kayıt yok
        self.assertEqual(ledger["pending"], data["pending"])
        keys = [(r["sym"], r["side"]) for r in ledger2["pending"]]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(ledger2["pending"]), len(ledger["pending"]))

        # pending: price null, reference_price null
        self.assertGreater(len(data["pending"]), 0)
        self.assertTrue(all(r["price"] is None and r["reference_price"] is None for r in data["pending"]))
        self.assertEqual(out["generated"], data["generated"])

        # repository dosyaları değişmemeli
        self.assertEqual(before, [digest(p) for p in repo_files])


if __name__ == "__main__":
    unittest.main()

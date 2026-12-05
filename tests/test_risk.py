import json
import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from radar import risk  # noqa: E402
from radar.price_history import update_history  # noqa: E402

with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as fh:
    CFG = json.load(fh)


def clean_df(n=1500):
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    return pd.DataFrame({"o": 100.0, "h": 100.1, "l": 99.9, "c": 100.0, "v": 1.0, "tb": 0.5}, index=idx)


def base():
    return dict(
        last_features={"atr14": 0.01, "ret24": 0.02, "funding_rate": 0.0001, "oi_change24": 0.05},
        df=clean_df(),
        book={"spread": 0.0005, "bid_depth_usdt": 2e5, "ask_depth_usdt": 2e5},
        monitoring={"status": "no_warning_reported", "tags": []},
        current_oi=1000.0,
        quote_volume=5e6,
    )


def run(a, cfg=CFG):
    return risk.assess(a["last_features"], a["df"], a["book"], a["monitoring"], a["current_oi"], cfg,
                       quote_volume=a["quote_volume"])


class RuleTests(unittest.TestCase):
    def test_clean_is_low(self):
        r = run(base())
        self.assertEqual((r["score"], r["level"], r["reasons"]), (0, "düşük", []))

    def single(self, mutate, reason):
        a = base()
        mutate(a)
        r = run(a)
        self.assertEqual(r["score"], 1, r)
        self.assertEqual(r["reasons"], [reason])
        self.assertEqual(r["level"], "orta")

    def test_atr(self):
        self.single(lambda a: a["last_features"].update(atr14=0.06), "Aşırı saatlik oynaklık")

    def test_ret24(self):
        self.single(lambda a: a["last_features"].update(ret24=-0.5), "24s'de aşırı pump/dump")

    def test_candle_range(self):
        def m(a):
            a["df"].iloc[-10, a["df"].columns.get_loc("h")] = 125.0
        self.single(m, "Aşırı geniş mum")

    def test_wick_freq(self):
        def m(a):
            col = a["df"].columns.get_loc("h")
            for i in range(1, 73, 4):  # 18/72 = %25
                a["df"].iloc[-i, col] = 105.0
        self.single(m, "Sık fitil/iğne")

    def test_thin_book(self):
        self.single(lambda a: a["book"].update(spread=0.004), "İnce emir defteri")
        self.single(lambda a: a["book"].update(bid_depth_usdt=5e4), "İnce emir defteri")

    def test_funding(self):
        self.single(lambda a: a["last_features"].update(funding_rate=0.002), "Aşırı funding, kaldıraç kalabalığı")

    def test_oi(self):
        self.single(lambda a: a["last_features"].update(oi_change24=0.8), "OI ani sıçradı")

    def test_volume(self):
        self.single(lambda a: a.update(quote_volume=5e5), "Düşük hacim")

    def test_history(self):
        self.single(lambda a: a.update(df=clean_df(1000)), "Yeni/kısa geçmişli coin")

    def test_monitoring_warning_is_high(self):
        a = base()
        a["monitoring"] = {"status": "warning", "tags": ["monitor"]}
        r = run(a)
        self.assertEqual(r["level"], "yüksek")
        self.assertEqual(r["score"], 3)
        self.assertIn("Binance izleme uyarısı", r["reasons"])

    def test_nan_not_violation_but_reported(self):
        a = base()
        a["last_features"]["atr14"] = float("nan")
        r = run(a)
        self.assertEqual(r["score"], 0)
        self.assertIn("atr14", r["missing"])
        self.assertNotIn("atr14", r["reasons"])

    def test_disabled(self):
        cfg = dict(CFG, risk_filter_enabled=False)
        a = base()
        a["last_features"].update(atr14=0.5, ret24=2.0)
        a["monitoring"] = {"status": "warning"}
        r = run(a, cfg)
        self.assertEqual(r, {"score": 0, "level": "düşük", "reasons": [], "missing": []})


def coin(sym, p_up, p_dn=0.1, p_dir=0.6, level="düşük"):
    return {"symbol": sym, "p_up": p_up, "p_dn": p_dn, "p_dir": p_dir,
            "risk": {"score": 0, "level": level, "reasons": []}}


class FakeAPI:
    def spot(self, path, params=None):
        return {"price": "10.0"}


class SelectionTests(unittest.TestCase):
    def test_high_risk_excluded_from_tracking_and_price_history(self):
        coins = [coin("RISKY", 0.9, level="yüksek"), coin("A", 0.5), coin("B", 0.4)]
        for side in ("up", "dn"):
            self.assertNotIn("RISKY", [c["symbol"] for c in risk.pick(coins, side, CFG)])
        recs = update_history([], coins, FakeAPI(), CFG, "2025-01-01T00:00:00Z")
        self.assertEqual([r["symbol"] for r in recs], ["A", "B"])

    def test_direction_thresholds(self):
        coins = [coin("EQ", 0.5, p_dir=0.55), coin("LOW", 0.6, p_dir=0.5499), coin("NONE", 0.9, p_dir=None),
                 coin("DN_EQ", 0.1, p_dn=0.5, p_dir=0.45), coin("DN_HI", 0.1, p_dn=0.6, p_dir=0.4501)]
        up = [c["symbol"] for c in risk.pick(coins, "up", CFG)]
        self.assertEqual(up, ["EQ"])  # >= sınırı dahil; LOW ve None dışarıda; liste doldurulmaz
        dn = [c["symbol"] for c in risk.pick(coins, "dn", CFG)]
        self.assertEqual(dn, ["DN_EQ"])  # <= sınırı dahil

    def test_direction_balance_mode(self):
        cfg = dict(CFG, direction_mode="balance")
        coins = [coin("UPPY", 0.5, p_dn=0.2, p_dir=0.5), coin("DNNY", 0.3, p_dn=0.6, p_dir=0.5),
                 coin("EVEN", 0.4, p_dn=0.4, p_dir=0.5)]
        self.assertEqual([c["symbol"] for c in risk.pick(coins, "up", cfg)], ["UPPY"])
        self.assertEqual([c["symbol"] for c in risk.pick(coins, "dn", cfg)], ["DNNY"])

    def test_direction_filter_off(self):
        cfg = dict(CFG, direction_filter_enabled=False)
        coins = [coin("NONE", 0.9, p_dir=None), coin("LOW", 0.6, p_dir=0.1)]
        self.assertEqual([c["symbol"] for c in risk.pick(coins, "up", cfg)], ["NONE", "LOW"])

    def test_top_k_and_order(self):
        coins = [coin(f"C{i}", i / 100) for i in range(30)]
        out = risk.pick(coins, "up", CFG)
        self.assertEqual(len(out), CFG["top_k"])
        self.assertEqual(out[0]["symbol"], "C29")


if __name__ == "__main__":
    unittest.main()

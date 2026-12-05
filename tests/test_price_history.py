import json
import os
import sys
import unittest

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from radar.price_history import update_history, update_record  # noqa: E402

with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as fh:
    CFG = json.load(fh)

BASE = pd.Timestamp("2025-01-01T00:00:00Z")


def ms(t):
    return int(pd.Timestamp(t).timestamp() * 1000)


class FakeAPI:
    """1 dakikalık mumlar: high artan, low azalan (deterministik)."""

    def __init__(self, prices=None, missing=(), fail=()):
        self.calls, self.prices, self.missing, self.fail = [], prices or {}, set(missing), set(fail)

    def spot(self, path, params=None):
        self.calls.append((path, dict(params or {})))
        if path.endswith("/ticker/price"):
            sym = params["symbol"]
            if sym in self.fail:
                raise RuntimeError("fiyat yok")
            return {"symbol": sym, "price": str(self.prices[sym])}
        rows, t = [], params["startTime"]
        while t <= params["endTime"] and len(rows) < params["limit"]:
            if t not in self.missing:
                i = (t - ms(BASE)) // 60000
                rows.append([t, "100", str(100 + i * 0.001), str(99 - i * 0.0001), "100", "1"])
            t += 60000
        return rows


def rec(at="2025-01-01T00:00:30Z"):
    return {"symbol": "AAA", "recorded_at": at, "price": 100.0, "probability": 0.5,
            "status": "pending", "high": None, "low": None, "error": None}


class RecordTests(unittest.TestCase):
    def test_partial_minute_excluded(self):
        api = FakeAPI()
        out = update_record(rec(), api, "2025-01-01T00:05:45Z")
        self.assertEqual(pd.Timestamp(out["observed_from"]), pd.Timestamp("2025-01-01T00:01:00Z"))
        self.assertEqual(pd.Timestamp(out["observed_until"]), pd.Timestamp("2025-01-01T00:05:00Z"))
        self.assertEqual(out["status"], "pending")
        self.assertAlmostEqual(out["high"], 100 + 4 * 0.001)  # 00:04 mumu son tam dakika
        self.assertAlmostEqual(out["low"], 99 - 4 * 0.0001)
        self.assertEqual(api.calls[0][1]["startTime"], ms("2025-01-01T00:01:00Z"))

    def test_nothing_to_observe_yet(self):
        api = FakeAPI()
        out = update_record(rec(), api, "2025-01-01T00:00:50Z")
        self.assertEqual(api.calls, [])
        self.assertIsNone(out["high"])
        self.assertEqual(out["status"], "pending")

    def test_complete_after_24h_with_pagination_and_no_refetch(self):
        api = FakeAPI()
        out = update_record(rec(), api, "2025-01-02T01:00:00Z")
        self.assertEqual(out["status"], "complete")
        self.assertEqual(len(api.calls), 2)  # 1439 mum -> 2 sayfa
        self.assertEqual(pd.Timestamp(out["observed_until"]), pd.Timestamp("2025-01-02T00:00:00Z"))
        again = update_record(out, api, "2025-01-03T00:00:00Z")
        self.assertEqual(len(api.calls), 2)
        self.assertEqual(again, out)

    def test_missing_candle_keeps_previous_values(self):
        good = update_record(rec(), FakeAPI(), "2025-01-01T00:05:45Z")
        bad_api = FakeAPI(missing=[ms("2025-01-01T00:07:00Z")])
        out = update_record(good, bad_api, "2025-01-01T00:10:30Z")
        self.assertEqual(out["high"], good["high"])
        self.assertEqual(out["low"], good["low"])
        self.assertEqual(out["observed_until"], good["observed_until"])
        self.assertTrue(out["error"])
        self.assertNotEqual(out["status"], "complete")


def coin(sym, p_up, p_dir=0.6, level="düşük"):
    return {"symbol": sym, "p_up": p_up, "p_dn": 0.1, "p_dir": p_dir, "price": 1.0,
            "risk": {"score": 0, "level": level, "reasons": []}}


class HistoryTests(unittest.TestCase):
    def test_new_records_use_live_quote_and_p_up_order(self):
        coins = [coin("LOW", 0.2), coin("TOP", 0.9), coin("RISKY", 0.95, level="yüksek"),
                 coin("NODIR", 0.8, p_dir=0.3), coin("MID", 0.5)]
        api = FakeAPI(prices={"TOPUSDT": 12.5, "MIDUSDT": 7.0, "LOWUSDT": 1.5})
        allr = update_history([], coins, api, CFG, "2025-01-01T00:00:00Z")
        out = [r for r in allr if r["side"] == "up"]
        self.assertEqual([r["symbol"] for r in out], ["TOP", "MID", "LOW"])
        self.assertEqual([r["symbol"] for r in allr if r["side"] == "dn"], ["NODIR"])
        self.assertEqual([r["price"] for r in out], [12.5, 7.0, 1.5])
        self.assertTrue(all(r["status"] == "pending" and r["high"] is None and r["error"] is None for r in out))
        self.assertEqual(out[0]["probability"], 0.9)

    def test_quote_failure_does_not_use_model_price(self):
        api = FakeAPI(prices={"TOPUSDT": 1.0}, fail=["TOPUSDT"])
        out = update_history([], [coin("TOP", 0.9)], api, CFG, "2025-01-01T00:00:00Z")
        self.assertEqual(out[0]["status"], "unavailable")
        self.assertIsNone(out[0]["price"])
        self.assertTrue(out[0]["error"])

    def test_keeps_last_cap(self):
        cfg = dict(CFG, price_history_max=400)
        old = [dict(rec(), status="complete", n=i) for i in range(450)]
        out = update_history(old, [], FakeAPI(), cfg, "2025-01-01T00:00:00Z")
        self.assertEqual(len(out), 400)
        self.assertEqual(out[-1]["n"], 449)  # en yeniler korunur
        self.assertEqual(CFG["price_history_max"], 1000)


if __name__ == "__main__":
    unittest.main()

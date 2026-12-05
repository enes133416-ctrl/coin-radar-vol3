import json
import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import scanner  # noqa: E402
from radar import model  # noqa: E402
from radar.data import Binance  # noqa: E402
from radar.features import (  # noqa: E402
    BASE_FEATURES, FEATURES, add_cross_section, add_futures, features, labels,
)

with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as fh:
    CFG = json.load(fh)

ORIGINAL_41 = [
    "ret1", "ret3", "ret6", "ret12", "ret24", "ret48", "ret120", "vol24", "vol72", "vol_ratio",
    "vol_zscore", "range24", "atr14", "bb_width", "squeeze", "to_hi168", "to_lo168", "to_hi720",
    "to_lo720", "volx", "volx3", "rsi", "ema_gap", "btc_ret1", "btc_ret4", "btc_ret24", "btc_vol24",
    "btc_corr168", "btc_beta168", "utc_hour", "utc_weekday", "hours_to_funding", "funding_rate",
    "funding_mean24", "funding_change24", "open_interest", "oi_change1", "oi_change4",
    "oi_change24", "global_ls", "top_ls",
]
COLS = ["f1", "f2", "f3", "f4", "f5"]
H1 = pd.Timedelta(hours=1)


def test_cfg(**kw):
    c = json.loads(json.dumps(CFG))
    c["model_params"].update(n_estimators=25, num_leaves=7, min_child_samples=5, n_jobs=1)
    c.update(min_class_samples=5, walk_forward_folds=2, min_features=2)
    c.update(kw)
    return c


def ms(ts):
    return int((pd.Timestamp(ts) - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1))


def make_df(n=800, seed=0, start="2024-01-01"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="h")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + rng.uniform(0, 0.005, n))
    l = np.minimum(o, c) * (1 - rng.uniform(0, 0.005, n))
    v = rng.uniform(100, 1000, n)
    tb = v * rng.uniform(0.2, 0.8, n)
    return pd.DataFrame({"o": o, "h": h, "l": l, "c": c, "v": v, "tb": tb}, index=idx)


def model_data(n_times=2400, n_sym=6, seed=0):
    rng = np.random.default_rng(seed)
    times = pd.date_range("2024-01-01", periods=n_times, freq="h")
    parts = []
    for s in range(n_sym):
        f1 = rng.normal(size=n_times)
        ev = rng.random(n_times) < 0.6
        updir = (f1 + rng.normal(0, 1, n_times)) > 0
        d = pd.DataFrame({
            "time": times, "sym": f"S{s}", "f1": f1, "f2": rng.normal(size=n_times),
            "f3": f1 + rng.normal(0, 0.01, n_times), "f4": np.ones(n_times), "f5": rng.normal(size=n_times),
            "y_up_fixed": (ev & updir).astype(float), "y_dn_fixed": (ev & ~updir).astype(float),
        })
        d.loc[d.index[-24:], ["y_up_fixed", "y_dn_fixed"]] = np.nan
        amb = rng.random(n_times) < 0.02
        d.loc[amb, ["y_up_fixed", "y_dn_fixed"]] = np.nan
        parts.append(d)
    return pd.concat(parts, ignore_index=True).sort_values("time", kind="stable").reset_index(drop=True)


class FakeUniverse(Binance):
    def __init__(self, cfg, ex, tk):
        super().__init__(cfg)
        self.ex, self.tk = ex, tk

    def spot(self, path, params=None):
        return self.ex if "exchangeInfo" in path else self.tk


class _Resp:
    def __init__(self, status, body=None, content=b""):
        self.status_code, self._body, self.content = status, body, content
        self.text = str(body)

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _GeoSession:
    """fapi -> 451; arşiv -> her gün için 5 dakikalık metrics zip'i."""

    def __init__(self):
        self.fapi_calls = 0

    def get(self, url, params=None, timeout=None):
        import io as _io
        import zipfile as _zf
        if "fapi" in url or "/futures/data" in url:
            self.fapi_calls += 1
            return _Resp(451, {"msg": "restricted"})
        if "NOPE" in url:
            return _Resp(404)
        day = url.rsplit("-metrics-", 1)[1][:10]
        rows = ["create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
                "sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio"]
        for t in pd.date_range(day, periods=288, freq="5min"):
            rows.append(f"{t:%Y-%m-%d %H:%M:%S},X,{100 + t.hour},1,2.0,1,1.5,1")
        buf = _io.BytesIO()
        with _zf.ZipFile(buf, "w") as z:
            z.writestr("x.csv", "\n".join(rows))
        return _Resp(200, content=buf.getvalue())


class FuturesFallbackTests(unittest.TestCase):
    def test_geo_block_switches_to_archive_once(self):
        cfg = test_cfg(futures_archive_days=3, futures_archive_cache=None, request_delay_seconds=0)
        sess = _GeoSession()
        b = Binance(cfg, session=sess)
        h = b.futures_history("AAAUSDT")
        self.assertEqual(b.futures_source, "archive")
        self.assertEqual(h["source"], "archive")
        self.assertEqual(h["delay_hours"], 48)
        self.assertEqual(len(h["oi"]), 3 * 24)  # yalnızca saat başı satırlar
        self.assertEqual(h["global_ls"][0]["longShortRatio"], 1.5)
        self.assertEqual(h["top_ls"][0]["longShortRatio"], 2.0)
        calls = sess.fapi_calls
        b.futures_history("BBBUSDT")
        self.assertEqual(sess.fapi_calls, calls)  # engel bir kez görülünce canlı API tekrar denenmez
        none = b.futures_history("NOPEUSDT")
        self.assertEqual(none["oi"], [])

    def test_archive_delay_applied(self):
        df = make_df(200, start="2025-01-01")
        oi = [{"timestamp": ms(t), "sumOpenInterest": str(i)} for i, t in enumerate(df.index)]
        f = add_futures(features(df, df, CFG), {"oi": oi, "delay_hours": 48})
        # kapanış zamanı t+1; 48 saat gecikmeyle t+1-48 anındaki değer -> indeks i-47
        self.assertTrue(np.isnan(f["open_interest"].iloc[40]))
        self.assertEqual(f["open_interest"].iloc[100], 53)


class UniverseTests(unittest.TestCase):
    def setUp(self):
        syms, tick = [], []

        def add(base, quote="USDT", status="TRADING", vol=1e6):
            s = base + quote
            syms.append({"symbol": s, "status": status, "baseAsset": base, "quoteAsset": quote})
            tick.append({"symbol": s, "quoteVolume": str(vol), "priceChangePercent": "1.0"})

        for i in range(195):
            add(f"A{i:03d}", vol=250000 + i * 10)
        add("USDC", vol=9e9)
        add("XYZ", quote="BTC", vol=9e9)
        add("BRK", status="BREAK", vol=9e9)
        add("LOW", vol=249999.99)
        add("ZZZ", vol=100)
        self.ex, self.tk = {"symbols": syms}, tick
        self.assertEqual(len(syms), 200)

    def test_universe_filters_and_order(self):
        out = FakeUniverse(test_cfg(top_n=None), self.ex, self.tk).universe()
        names = [r["symbol"] for r in out]
        self.assertEqual(len(out), 195)
        self.assertIn("A000USDT", names)  # 250000 dahil
        self.assertEqual(names[0], "A194USDT")
        for bad in ("USDCUSDT", "XYZBTC", "BRKUSDT", "LOWUSDT", "ZZZUSDT"):
            self.assertNotIn(bad, names)
        vols = [float(r["quoteVolume"]) for r in out]
        self.assertEqual(vols, sorted(vols, reverse=True))
        self.assertIn("info", out[0])

    def test_top_n(self):
        out = FakeUniverse(test_cfg(top_n=10), self.ex, self.tk).universe()
        self.assertEqual(len(out), 10)


class LabelTests(unittest.TestCase):
    def flat(self, n=40):
        return pd.DataFrame({"o": 100.0, "h": 100.0, "l": 100.0, "c": 100.0, "v": 1.0, "tb": 0.5},
                            index=pd.date_range("2024-01-01", periods=n, freq="h"))

    def test_first_touch(self):
        df = self.flat()
        df.iloc[5, df.columns.get_loc("h")] = 111
        df.iloc[8, df.columns.get_loc("l")] = 89
        lab = labels(df, 0.1, 24)
        self.assertEqual((lab.iloc[0]["y_up"], lab.iloc[0]["y_dn"]), (1, 0))
        self.assertEqual((lab.iloc[6]["y_up"], lab.iloc[6]["y_dn"]), (0, 1))
        self.assertEqual((lab.iloc[10]["y_up"], lab.iloc[10]["y_dn"]), (0, 0))
        self.assertTrue(lab.iloc[-24:].isna().all().all())

    def test_same_candle_is_nan(self):
        df = self.flat()
        df.iloc[12, df.columns.get_loc("h")] = 111
        df.iloc[12, df.columns.get_loc("l")] = 89
        lab = labels(df, 0.1, 24)
        self.assertTrue(np.isnan(lab.iloc[0]["y_up"]) and np.isnan(lab.iloc[0]["y_dn"]))

    def test_series_threshold(self):
        df = self.flat()
        df.iloc[3, df.columns.get_loc("h")] = 103
        thr = pd.Series(0.02, index=df.index)
        lab = labels(df, thr, 24)
        self.assertEqual(lab.iloc[0]["y_up"], 1)


class FeatureTests(unittest.TestCase):
    def test_order_and_count(self):
        self.assertEqual(len(FEATURES), 55)
        self.assertEqual(FEATURES[:41], ORIGINAL_41)
        self.assertEqual(BASE_FEATURES, ORIGINAL_41)
        f = features(make_df(), make_df(seed=1), CFG)
        self.assertEqual(list(f.columns), FEATURES)

    def test_no_future_leak(self):
        df, btc = make_df(800), make_df(800, seed=1)
        a = features(df, btc, CFG)
        df2, btc2 = df.copy(), btc.copy()
        df2.iloc[701:] = df2.iloc[701:] * 1.7
        btc2.iloc[701:] = btc2.iloc[701:] * 0.6
        b = features(df2, btc2, CFG)
        pd.testing.assert_frame_equal(a.iloc[:701], b.iloc[:701])

    def test_taker_ratio_manual(self):
        df = make_df(100)
        f = features(df, make_df(100, seed=1), CFG)
        i = 60
        e6 = df["tb"].iloc[i - 5:i + 1].sum() / df["v"].iloc[i - 5:i + 1].sum()
        e24 = df["tb"].iloc[i - 23:i + 1].sum() / df["v"].iloc[i - 23:i + 1].sum()
        self.assertAlmostEqual(f["taker_ratio6"].iloc[i], e6)
        self.assertAlmostEqual(f["taker_ratio24"].iloc[i], e24)
        self.assertAlmostEqual(f["taker_imb_change"].iloc[i], e6 - e24)

    def test_cross_section_same_timestamp_only(self):
        times = pd.date_range("2024-01-01", periods=3, freq="h")
        rows = []
        for t in times:
            for s, (r, vx) in zip("ABC", [(0.1, 1.0), (-0.2, 3.0), (0.3, 2.0)]):
                rows.append({"time": t, "sym": s, "ret24": r, "volx": vx})
        fr = pd.DataFrame(rows)
        a = add_cross_section(fr)
        t0 = a[a.time == times[0]].set_index("sym")
        self.assertAlmostEqual(t0.loc["C", "rank_ret24"], 1.0)
        self.assertAlmostEqual(t0.loc["B", "rank_ret24"], 1 / 3)
        self.assertAlmostEqual(t0.loc["A", "breadth24"], 2 / 3)
        fr2 = fr.copy()
        fr2.loc[fr2.time == times[2], "ret24"] = -1.0
        fr2.loc[fr2.time == times[2], "volx"] = 9.0
        b = add_cross_section(fr2)
        cols = ["rank_ret24", "rank_volx", "breadth24"]
        pd.testing.assert_frame_equal(a[a.time < times[2]][cols], b[b.time < times[2]][cols])

    def test_futures_oi_delay_and_nan_forward(self):
        idx = pd.date_range("2024-01-01", periods=100, freq="h")
        f = pd.DataFrame({"x": 0.0}, index=idx)
        oi = [{"timestamp": ms(idx[0] + k * H1), "sumOpenInterest": str(1000 + k)} for k in range(50)]
        out = add_futures(f, {"oi": oi, "current_oi": 5555.0})
        self.assertEqual(out["open_interest"].iloc[0], 1000)
        self.assertEqual(out["open_interest"].iloc[10], 1010)
        self.assertEqual(out["open_interest"].iloc[51], 1049)
        self.assertTrue(np.isnan(out["open_interest"].iloc[52]))
        self.assertTrue(np.isnan(out["open_interest"].iloc[80]))
        self.assertFalse((out["open_interest"] == 5555.0).any())
        self.assertTrue(np.isnan(out["global_ls"].iloc[10]))

    def test_funding_alignment(self):
        idx = pd.date_range("2024-01-01", periods=60, freq="h")
        f = pd.DataFrame({"x": 0.0}, index=idx)
        fund = [{"fundingTime": ms(idx[0] + 8 * k * H1), "fundingRate": str(0.0001 * (k + 1))} for k in range(6)]
        out = add_futures(f, {"funding": fund})
        self.assertAlmostEqual(out["funding_rate"].iloc[9], 0.0002)  # close 10:00 >= 08:00
        self.assertTrue(np.isnan(out["funding_mean24"].iloc[10]))


class SplitTests(unittest.TestCase):
    def test_split_purge_and_thin(self):
        data = model_data(2400, 3)
        times = pd.DatetimeIndex(data.time.unique()).sort_values()
        gap = pd.Timedelta(hours=24)
        train, cal, test = model.split_at(data, times[2000], times[2200], CFG)
        self.assertLess(train.time.max() + gap, cal.time.min())
        self.assertLess(cal.time.max() + gap, test.time.min())
        self.assertGreaterEqual(test.time.min(), times[2000])
        th = model.thin(train, 24)
        self.assertTrue(((th.time - model.EPOCH) // H1 % 24 == 0).all())
        self.assertTrue((th.time.dt.hour == 0).all())

    def test_leakage_assertion(self):
        t = pd.Timestamp("2024-01-01")
        tr = pd.DataFrame({"time": [t]})
        ca = pd.DataFrame({"time": [t + pd.Timedelta(hours=10)]})
        te = pd.DataFrame({"time": [t + pd.Timedelta(hours=100)]})
        with self.assertRaises(AssertionError):
            model.assert_no_leakage(tr, ca, te, CFG)
        with self.assertRaises(ValueError):
            model.assert_no_leakage(tr.iloc[:0], ca, te, CFG)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = test_cfg()
        cls.data = model_data(2400, 6)
        cls.times = pd.DatetimeIndex(cls.data.time.unique()).sort_values()

    def test_select_features_correlation_and_constant(self):
        train, _, _ = model.split_at(self.data, self.times[2000], self.times[2200], self.cfg)
        tr = model.thin(train, 24).dropna(subset=["y_up_fixed"])
        sel, dropped, corr = model.select_features(tr, COLS, "y_up_fixed", self.cfg)
        self.assertEqual(dropped["f3"], "korelasyon: f1")
        self.assertEqual(dropped["f4"], "sabit veya eksik")
        self.assertIn("f1", sel)
        self.assertEqual(corr.shape, (5, 5))

    def test_train_direction_uses_only_single_direction_rows(self):
        train, cal, test = model.split_at(self.data, self.times[2000], self.times[2200], self.cfg)
        b = model.train_direction(train, cal, self.cfg, COLS)
        self.assertIsNotNone(b)
        ev = model.dir_events(train)
        self.assertTrue(ev[["y_up_fixed", "y_dn_fixed"]].notna().all().all())
        self.assertTrue(((ev.y_up_fixed + ev.y_dn_fixed) == 1).all())
        self.assertEqual(b["train_rows"], len(model.thin(ev, 24)))
        self.assertLess(b["train_rows"], len(model.thin(train.dropna(subset=["y_up_fixed"]), 24)))
        self.assertLess(train.time.max() + pd.Timedelta(hours=24), cal.time.min())
        p = model.predict(b, test)
        self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_train_direction_none_when_insufficient(self):
        d = self.data.copy()
        d["y_up_fixed"] = 0.0
        d["y_dn_fixed"] = 0.0
        train, cal, _ = model.split_at(d, self.times[2000], self.times[2200], self.cfg)
        self.assertIsNone(model.train_direction(train, cal, self.cfg, COLS))

    def test_evaluate_two_folds_with_direction(self):
        res = model.evaluate(self.data, "y_up_fixed", self.cfg, cols=COLS, with_direction=True)
        self.assertEqual(len(res["folds"]), 2)
        self.assertFalse(any("skipped" in f for f in res["folds"]))
        self.assertLessEqual(res["folds"][0]["test_end"], res["folds"][1]["test_start"])
        m = res["metrics"]
        for k in ("auc", "brier", "base_rate", "precision_top10", "top10_rows", "test_rows", "calibration_curve"):
            self.assertIn(k, m)
        self.assertEqual(len(m["calibration_curve"]), self.cfg["calibration_bins"])
        self.assertGreater(m["direction"]["dir_event_rows"], 0)
        self.assertIn("dir_auc", m["direction"])
        self.assertGreater(res["bundle"]["train_rows"], 0)
        self.assertIsNotNone(res["dir_bundle"])
        self.assertTrue(all(0 <= w["w"] <= 100 for w in res["bundle"]["importance"]))

    def test_brier_and_metrics(self):
        fr = pd.DataFrame({"time": [pd.Timestamp("2024-01-01")] * 2, "y": [1.0, 0.0], "p": [0.9, 0.2]})
        m = model.metrics(fr, self.cfg)
        self.assertAlmostEqual(m["brier"], 0.025)
        self.assertAlmostEqual(m["base_rate"], 0.5)
        self.assertEqual(m["test_rows"], 2)
        self.assertEqual(m["auc"], 1.0)
        one = model.metrics(fr.assign(y=1.0), self.cfg)
        self.assertIsNone(one["auc"])


class MonitoringTests(unittest.TestCase):
    def test_monitoring(self):
        self.assertEqual(Binance.monitoring({})["status"], "unknown")
        self.assertEqual(Binance.monitoring({"tags": []})["tags"], [])
        self.assertEqual(Binance.monitoring({"tags": ["Monitoring"]})["status"], "warning")
        self.assertEqual(Binance.monitoring({"tags": ["delisting"]})["status"], "warning")
        self.assertEqual(Binance.monitoring({"tags": ["layer1"]})["status"], "no_warning_reported")


class ResolveTests(unittest.TestCase):
    T0 = pd.Timestamp("2025-01-01 00:00")

    def df(self, n=30):
        return pd.DataFrame({"o": 100.0, "h": 101.0, "l": 99.0, "c": 100.0, "v": 1.0, "tb": 0.5},
                            index=pd.date_range(self.T0, periods=n, freq="h"))

    def rec(self, side="up"):
        return {"t": "2025-01-01T00:00:00", "sym": "AAA", "side": side, "p": 0.4, "p_dir": 0.6,
                "price": None, "reference_price": None, "threshold": 0.1}

    def test_hit(self):
        df = self.df()
        df.iloc[5, df.columns.get_loc("h")] = 111
        df.iloc[10, df.columns.get_loc("l")] = 89
        done, keep = scanner.resolve([self.rec()], {"AAA": df}, self.T0 + 30 * H1, CFG)
        self.assertEqual(keep, [])
        d = done[0]
        self.assertEqual(d["result"], "yukari")
        self.assertIs(d["hit"], True)
        self.assertAlmostEqual(d["max_up"], 0.11)
        self.assertAlmostEqual(d["max_dn"], -0.11)
        self.assertEqual(d["p_dir"], 0.6)
        self.assertEqual(d["reference_price"], 100.0)
        for k in ("t", "sym", "side", "p", "p_dir", "reference_price", "threshold", "result", "hit", "max_up", "max_dn"):
            self.assertIn(k, d)

    def test_ambiguous_and_wrong_side(self):
        df = self.df()
        df.iloc[5, df.columns.get_loc("h")] = 111
        df.iloc[5, df.columns.get_loc("l")] = 89
        done, _ = scanner.resolve([self.rec()], {"AAA": df}, self.T0 + 30 * H1, CFG)
        self.assertEqual(done[0]["result"], "belirsiz")
        self.assertIsNone(done[0]["hit"])
        df2 = self.df()
        df2.iloc[4, df2.columns.get_loc("l")] = 89
        done, _ = scanner.resolve([self.rec("up")], {"AAA": df2}, self.T0 + 30 * H1, CFG)
        self.assertEqual(done[0]["result"], "asagi")
        self.assertIs(done[0]["hit"], False)

    def test_incomplete_kept_and_stale_marked_no_data(self):
        short = self.df(10)
        done, keep = scanner.resolve([self.rec()], {"AAA": short}, self.T0 + 10 * H1, CFG)
        self.assertEqual((done, len(keep)), ([], 1))
        # Eskiden sessizce siliniyordu; artık deftere "veri_yok" olarak yazılır.
        done, keep = scanner.resolve([self.rec()], {"AAA": short}, self.T0 + 100 * H1, CFG)
        self.assertEqual(keep, [])
        self.assertEqual((done[0]["result"], done[0]["hit"]), ("veri_yok", None))
        done, keep = scanner.resolve([self.rec()], {}, self.T0 + 30 * H1, CFG)
        self.assertEqual((done, len(keep)), ([], 1))

    def test_missing_coin_fetched(self):
        df = self.df()
        df.iloc[3, df.columns.get_loc("l")] = 89
        calls = []

        def fetch(sym):
            calls.append(sym)
            return df

        done, keep = scanner.resolve([self.rec("dn")], {}, self.T0 + 30 * H1, CFG, fetch=fetch)
        self.assertEqual(calls, ["AAA"])
        self.assertEqual((done[0]["result"], done[0]["hit"], done[0]["hit_hours"]), ("asagi", True, 4))
        self.assertAlmostEqual(done[0]["close_ret"], 0.0)


class SummaryTests(unittest.TestCase):
    def test_zero_records(self):
        s = scanner.results_summary([])
        self.assertEqual(s["total"], 0)
        self.assertEqual((s["up"]["n"], s["up"]["hits"], s["up"]["rate"]), (0, 0, None))
        self.assertIsNone(s["dn"]["rate"])
        self.assertIsNone(s["avg_max_up"])
        self.assertEqual(s["daily"], [])

    def test_known_track(self):
        track = [
            {"t": "2025-01-01T00:00:00", "side": "up", "hit": True, "result": "yukari", "max_up": 0.12, "max_dn": -0.02},
            {"t": "2025-01-01T01:00:00", "side": "up", "hit": False, "result": "yok", "max_up": 0.03, "max_dn": -0.04},
            {"t": "2025-01-01T02:00:00", "side": "dn", "hit": None, "result": "belirsiz", "max_up": 0.11, "max_dn": -0.11},
            {"t": "2025-01-02T00:00:00", "side": "dn", "hit": True, "result": "asagi", "max_up": 0.01, "max_dn": -0.12},
            {"t": "2025-01-02T01:00:00", "side": "dn", "hit": False, "result": "yukari", "max_up": 0.10, "max_dn": -0.01},
        ]
        s = scanner.results_summary(track)
        self.assertEqual(s["total"], 5)
        self.assertEqual((s["up"]["n"], s["up"]["hits"], s["up"]["rate"]), (2, 1, 0.5))
        self.assertEqual((s["dn"]["n"], s["dn"]["hits"], s["dn"]["rate"]), (2, 1, 0.5))
        self.assertEqual(s["ambiguous"], 1)
        self.assertAlmostEqual(s["avg_max_up"], 0.074)
        self.assertAlmostEqual(s["avg_max_dn"], -0.06)
        self.assertEqual([(d["date"], d["n"], d["hits"]) for d in s["daily"]],
                         [("2025-01-01", 2, 1), ("2025-01-02", 2, 1)])

    def test_num(self):
        self.assertIsNone(scanner.num(float("nan")))
        self.assertIsNone(scanner.num("abc"))
        self.assertEqual(scanner.num(1.23456789), 1.234568)


if __name__ == "__main__":
    unittest.main()

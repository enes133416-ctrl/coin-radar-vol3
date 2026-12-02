"""Binance public veri erişimi. API anahtarı veya secret kullanılmaz."""
from __future__ import annotations

import time

import pandas as pd
import requests

KLINE_COLS = ["o", "h", "l", "c", "v", "tb"]


def empty_klines() -> pd.DataFrame:
    return pd.DataFrame(
        {k: pd.Series(dtype=float) for k in KLINE_COLS},
        index=pd.DatetimeIndex([], name="open_time"),
    )


class ClientError(RuntimeError):
    """429 dışındaki 4xx hataları: tekrar denenmez."""


class Binance:
    def __init__(self, cfg: dict, session: requests.Session | None = None):
        self.cfg = cfg
        self.session = session or requests.Session()

    # ------------------------------------------------------------------ HTTP
    def _request(self, base: str, path: str, params: dict | None = None):
        retries = max(1, int(self.cfg["request_retries"]))
        last: Exception | None = None
        for attempt in range(retries):
            try:
                r = self.session.get(
                    base + path, params=params, timeout=self.cfg["request_timeout_seconds"]
                )
                if 400 <= r.status_code < 500 and r.status_code != 429:
                    raise ClientError(f"HTTP {r.status_code}: {r.text[:200]}")
                r.raise_for_status()
                data = r.json()
                delay = self.cfg.get("request_delay_seconds", 0)
                if delay:
                    time.sleep(delay)
                return data
            except ClientError:
                raise
            except Exception as exc:  # noqa: BLE001
                last = exc
                if attempt < retries - 1:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"{path}: {last}")

    def spot(self, path: str, params: dict | None = None):
        return self._request(self.cfg["spot_base"], path, params)

    def futures(self, path: str, params: dict | None = None):
        return self._request(self.cfg["futures_base"], path, params)

    # -------------------------------------------------------------- Evren
    def universe(self) -> list[dict]:
        info = self.spot("/api/v3/exchangeInfo")
        skip = set(self.cfg["skip_assets"])
        symbols = {
            s["symbol"]: s
            for s in info.get("symbols", [])
            if s.get("status") == "TRADING"
            and s.get("quoteAsset") == "USDT"
            and s.get("baseAsset") not in skip
        }
        tickers = self.spot("/api/v3/ticker/24hr")
        out = []
        for t in tickers:
            sym = t.get("symbol")
            if sym not in symbols:
                continue
            try:
                qv = float(t.get("quoteVolume"))
            except (TypeError, ValueError):
                continue
            if qv < self.cfg["min_volume_usdt"]:
                continue
            rec = dict(t)
            rec["info"] = symbols[sym]
            out.append((qv, rec))
        out.sort(key=lambda x: -x[0])
        recs = [r for _, r in out]
        top_n = self.cfg.get("top_n")
        return recs if top_n is None else recs[: int(top_n)]

    # ------------------------------------------------------------- Mumlar
    def klines(self, symbol: str) -> pd.DataFrame:
        rows: list = []
        end = None
        for _ in range(int(self.cfg["kline_pages"])):
            params = {"symbol": symbol, "interval": "1h", "limit": 1000}
            if end is not None:
                params["endTime"] = end
            page = self.spot("/api/v3/klines", params)
            if not page:
                break
            rows = list(page) + rows
            end = int(page[0][0]) - 1
            if len(page) < 1000:
                break
        if not rows:
            return empty_klines()
        df = pd.DataFrame(
            [[int(r[0]), r[1], r[2], r[3], r[4], r[5], r[9]] for r in rows],
            columns=["t"] + KLINE_COLS,
        )
        df[KLINE_COLS] = df[KLINE_COLS].astype(float)
        df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("t"), unit="ms"), name="open_time")
        df = df[~df.index.duplicated(keep="last")].sort_index()
        now = pd.Timestamp.now("UTC").tz_localize(None)
        df = df[df.index + pd.Timedelta(hours=1) <= now]
        return df

    # ---------------------------------------------------------- Order book
    def book(self, symbol: str) -> dict:
        limit = int(self.cfg["order_book_limit"])
        d = self.spot("/api/v3/depth", {"symbol": symbol, "limit": limit})
        bids = [(float(p), float(q)) for p, q in d.get("bids", [])]
        asks = [(float(p), float(q)) for p, q in d.get("asks", [])]
        if not bids or not asks:
            raise ValueError("Emir defteri boş")
        bb, ba = bids[0][0], asks[0][0]
        mid = (bb + ba) / 2
        spread = (ba - bb) / mid
        band = float(self.cfg["depth_band_pct"])
        bid_depth = sum(p * q for p, q in bids if p >= mid * (1 - band))
        ask_depth = sum(p * q for p, q in asks if p <= mid * (1 + band))
        truncated = (len(bids) >= limit and bids[-1][0] >= mid * (1 - band)) or (
            len(asks) >= limit and asks[-1][0] <= mid * (1 + band)
        )
        return {
            "mid": mid,
            "spread": spread,
            "bid_depth_usdt": bid_depth,
            "ask_depth_usdt": ask_depth,
            "depth_truncated": bool(truncated),
        }

    # ------------------------------------------------------------- Futures
    def futures_history(self, symbol: str) -> dict:
        out = {"funding": [], "oi": [], "global_ls": [], "top_ls": [], "current_oi": None, "errors": []}
        specs = [
            ("funding", "/fapi/v1/fundingRate", {"symbol": symbol, "limit": 1000}),
            ("oi", "/futures/data/openInterestHist", {"symbol": symbol, "period": "1h", "limit": 500}),
            ("global_ls", "/futures/data/globalLongShortAccountRatio", {"symbol": symbol, "period": "1h", "limit": 500}),
            ("top_ls", "/futures/data/topLongShortAccountRatio", {"symbol": symbol, "period": "1h", "limit": 500}),
        ]
        for key, path, params in specs:
            try:
                data = self.futures(path, params)
                out[key] = data if isinstance(data, list) else []
            except Exception as exc:  # noqa: BLE001
                out["errors"].append(f"{path}: {exc}")
        try:
            j = self.futures("/fapi/v1/openInterest", {"symbol": symbol})
            out["current_oi"] = float(j["openInterest"])  # yalnızca snapshot; geçmişe yazılmaz
        except Exception as exc:  # noqa: BLE001
            out["errors"].append(f"/fapi/v1/openInterest: {exc}")
        return out

    # ----------------------------------------------------------- Monitoring
    @staticmethod
    def monitoring(info: dict | None) -> dict:
        tags = (info or {}).get("tags")
        if not tags:
            return {"status": "unknown", "tags": []}  # unknown = güvenli DEĞİL
        tags = [str(t) for t in tags]
        if any("monitor" in t.lower() or "delist" in t.lower() for t in tags):
            return {"status": "warning", "tags": tags}
        return {"status": "no_warning_reported", "tags": tags}

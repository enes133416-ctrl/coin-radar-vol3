"""Binance public veri erişimi. API anahtarı veya secret kullanılmaz."""
from __future__ import annotations

import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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

    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


GEO_BLOCK = (403, 451)  # Binance futures API'si bazı bölgelerden (ör. GitHub Actions/ABD) erişilemez


class Binance:
    def __init__(self, cfg: dict, session: requests.Session | None = None):
        self.cfg = cfg
        self.session = session or requests.Session()
        # "live" | "archive" | "none": futures verisinin bu taramada nereden geldiği.
        self.futures_source = "live"
        self.futures_block_reason: str | None = None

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
                    raise ClientError(f"HTTP {r.status_code}: {r.text[:120]}", r.status_code)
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
    def klines(self, symbol: str, pages: int | None = None) -> pd.DataFrame:
        rows: list = []
        end = None
        for _ in range(int(pages or self.cfg["kline_pages"])):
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
        """Canlı futures API'si; bölge engeli (HTTP 451/403) görülürse bir kez işaretlenir ve
        o taramanın geri kalanında data.binance.vision günlük arşivine geçilir."""
        if self.futures_source == "live":
            try:
                return self._futures_live(symbol)
            except ClientError as exc:
                if exc.status not in GEO_BLOCK:
                    raise
                self.futures_block_reason = f"Futures API erişilemedi (HTTP {exc.status})"
                self.futures_source = "archive" if self.cfg.get("futures_archive_enabled", True) else "none"
        if self.futures_source == "archive":
            return self.futures_archive(symbol)
        return {"funding": [], "oi": [], "global_ls": [], "top_ls": [], "current_oi": None,
                "errors": [], "source": "none"}

    def _futures_live(self, symbol: str) -> dict:
        out = {"funding": [], "oi": [], "global_ls": [], "top_ls": [], "current_oi": None,
               "errors": [], "source": "live", "delay_hours": 1}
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
            except ClientError as exc:
                if exc.status in GEO_BLOCK:
                    raise
                out["errors"].append(f"{path}: {str(exc)[:80]}")
            except Exception as exc:  # noqa: BLE001
                out["errors"].append(f"{path}: {str(exc)[:80]}")
        try:
            j = self.futures("/fapi/v1/openInterest", {"symbol": symbol})
            out["current_oi"] = float(j["openInterest"])  # yalnızca snapshot; geçmişe yazılmaz
        except ClientError as exc:
            if exc.status in GEO_BLOCK:
                raise
            out["errors"].append(f"/fapi/v1/openInterest: {str(exc)[:80]}")
        except Exception as exc:  # noqa: BLE001
            out["errors"].append(f"/fapi/v1/openInterest: {str(exc)[:80]}")
        return out

    # ------------------------------------------------- Futures arşivi (yedek)
    def _archive_day(self, symbol: str, day: pd.Timestamp):
        """Bir günün 5 dakikalık metrics dosyasından saat başı satırları. Dosya yoksa None."""
        name = f"{symbol}-metrics-{day:%Y-%m-%d}"
        cache_dir = self.cfg.get("futures_archive_cache")
        cache = Path(cache_dir) / symbol / f"{name}.csv" if cache_dir else None
        if cache is not None and cache.exists():
            txt = cache.read_text(encoding="utf-8")
            return None if txt == "missing\n" else pd.read_csv(io.StringIO(txt))
        url = f"{self.cfg.get('futures_archive_base', 'https://data.binance.vision')}/data/futures/um/daily/metrics/{symbol}/{name}.zip"
        r = self.session.get(url, timeout=self.cfg["request_timeout_seconds"])
        if r.status_code == 404:
            return None
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            raw = pd.read_csv(z.open(z.namelist()[0]))
        t = pd.to_datetime(raw["create_time"])
        df = pd.DataFrame({
            "t": t,
            "oi": pd.to_numeric(raw["sum_open_interest"], errors="coerce"),
            "global_ls": pd.to_numeric(raw["count_long_short_ratio"], errors="coerce"),
            "top_ls": pd.to_numeric(raw["count_toptrader_long_short_ratio"], errors="coerce"),
        })
        df = df[(t.dt.minute == 0)].sort_values("t").drop_duplicates("t", keep="last")
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache, index=False)
        return df

    def futures_archive(self, symbol: str) -> dict:
        """data.binance.vision günlük metrics arşivi (OI, global ve top trader long/short).
        Arşiv ~1 gün gecikmeyle yayınlandığından seriler eğitimde ve canlıda AYNI sabit
        gecikmeyle (futures_archive_lag_hours) hizalanır. Funding arşivde günlük yoktur."""
        lag = int(self.cfg.get("futures_archive_lag_hours", 48))
        out = {"funding": [], "oi": [], "global_ls": [], "top_ls": [], "current_oi": None,
               "errors": [], "source": "archive", "delay_hours": lag}
        today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
        days = int(self.cfg.get("futures_archive_days", 21))
        probe = today - pd.Timedelta(days=2)  # her zaman yayınlanmış olması beklenen en yeni gün
        try:
            first = self._archive_day(symbol, probe)
        except Exception as exc:  # noqa: BLE001
            out["errors"].append(f"arşiv: {str(exc)[:80]}")
            return out
        if first is None:
            out["errors"].append("futures arşivi yok (yalnızca spot olabilir)")
            return out
        rest = [today - pd.Timedelta(days=k) for k in range(1, days + 1) if k != 2]
        frames = [first]
        with ThreadPoolExecutor(max_workers=int(self.cfg.get("futures_archive_workers", 8))) as ex:
            for res in ex.map(lambda d: self._safe_day(symbol, d), rest):
                if res is not None:
                    frames.append(res)
        df = pd.concat(frames, ignore_index=True).sort_values("t").drop_duplicates("t", keep="last")
        ts = (pd.to_datetime(df["t"]) - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)
        for key, src, col in (("oi", "oi", "sumOpenInterest"), ("global_ls", "global_ls", "longShortRatio"),
                              ("top_ls", "top_ls", "longShortRatio")):
            out[key] = [{"timestamp": int(t), col: float(v)} for t, v in zip(ts, df[src]) if pd.notna(v)]
        return out

    def _safe_day(self, symbol, day):
        try:
            return self._archive_day(symbol, day)
        except Exception:  # noqa: BLE001  tek günlük eksik dosya tüm coini düşürmez
            return None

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

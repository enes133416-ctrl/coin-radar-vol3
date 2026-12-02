(function (root) {
  "use strict";
  const BASE = "https://data-api.binance.vision";
  const MINUTE = 60000;
  const DAY = 24 * 60 * MINUTE;

  async function getJson(path, params) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 15000);
    try {
      const url = BASE + path + "?" + new URLSearchParams(params).toString();
      const res = await fetch(url, { signal: ctrl.signal });
      if (!res.ok) throw new Error("HTTP " + res.status);
      return await res.json();
    } finally {
      clearTimeout(timer);
    }
  }

  async function quote(symbol) {
    const j = await getJson("/api/v3/ticker/price", { symbol: symbol + "USDT" });
    const p = Number(j && j.price);
    if (!Number.isFinite(p) || p <= 0) throw new Error("Geçersiz fiyat");
    return p;
  }

  async function refresh(record, now = Date.now()) {
    if (record.status === "complete" || record.status === "unavailable") return record;
    const start = Date.parse(record.recorded_at);
    if (!Number.isFinite(start)) throw new Error("Geçersiz kayıt zamanı");
    const first = Math.ceil(start / MINUTE) * MINUTE; // kısmi dakika dışarıda
    const end = Math.floor(Math.min(now, start + DAY) / MINUTE) * MINUTE;
    if (end <= first) return { ...record, error: null };
    let cursor = first;
    let high = -Infinity;
    let low = Infinity;
    while (cursor < end) {
      const rows = await getJson("/api/v3/klines", {
        symbol: record.symbol + "USDT",
        interval: "1m",
        startTime: cursor,
        endTime: end - 1,
        limit: 1000,
      });
      if (!Array.isArray(rows) || rows.length === 0) throw new Error("Eksik 1 dakikalık mum");
      for (const k of rows) {
        if (Number(k[0]) !== cursor) throw new Error("1 dakikalık mum sürekliliği bozuk");
        const h = Number(k[2]);
        const l = Number(k[3]);
        if (!Number.isFinite(h) || !Number.isFinite(l) || l <= 0 || h < l) throw new Error("Geçersiz high/low");
        if (h > high) high = h;
        if (l < low) low = l;
        cursor += MINUTE;
      }
    }
    return {
      ...record,
      high,
      low,
      observed_from: new Date(first).toISOString(),
      observed_until: new Date(end).toISOString(),
      status: now >= start + DAY ? "complete" : "pending",
      error: null,
    };
  }

  const api = { quote, refresh };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.PriceHistory = api;
})(typeof window !== "undefined" ? window : globalThis);

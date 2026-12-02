"use strict";
const test = require("node:test");
const assert = require("node:assert");
const PH = require("../docs/price-history.js");

const MIN = 60000;
const START = Date.parse("2025-01-01T00:00:30Z");
const T0 = Date.parse("2025-01-01T00:00:00Z");

function rec() {
  return { symbol: "AAA", recorded_at: "2025-01-01T00:00:30Z", price: 100, probability: 0.5, status: "pending", high: null, low: null, error: null };
}

function mock({ missing = [], calls = [] } = {}) {
  global.fetch = async (url) => {
    const u = new URL(url);
    calls.push(u);
    let body;
    if (u.pathname === "/api/v3/ticker/price") {
      body = { symbol: u.searchParams.get("symbol"), price: "12.5" };
    } else if (u.pathname === "/api/v3/klines") {
      const start = Number(u.searchParams.get("startTime"));
      const end = Number(u.searchParams.get("endTime"));
      const limit = Number(u.searchParams.get("limit"));
      body = [];
      for (let t = start; t <= end && body.length < limit; t += MIN) {
        if (missing.includes(t)) continue;
        const i = (t - T0) / MIN;
        body.push([t, "100", String(100 + i * 0.001), String(99 - i * 0.0001), "100", "1"]);
      }
    }
    return { ok: true, status: 200, json: async () => body };
  };
}

test("quote returns positive price", async () => {
  mock();
  assert.strictEqual(await PH.quote("AAA"), 12.5);
});

test("partial minute excluded and pending status", async () => {
  const calls = [];
  mock({ calls });
  const out = await PH.refresh(rec(), Date.parse("2025-01-01T00:05:45Z"));
  assert.strictEqual(out.status, "pending");
  assert.strictEqual(out.observed_from, "2025-01-01T00:01:00.000Z");
  assert.strictEqual(out.observed_until, "2025-01-01T00:05:00.000Z");
  assert.ok(Math.abs(out.high - (100 + 4 * 0.001)) < 1e-9);
  assert.ok(Math.abs(out.low - (99 - 4 * 0.0001)) < 1e-9);
  assert.strictEqual(out.error, null);
  assert.strictEqual(calls.length, 1);
});

test("nothing to observe yet returns record with null error", async () => {
  const calls = [];
  mock({ calls });
  const out = await PH.refresh(rec(), Date.parse("2025-01-01T00:00:50Z"));
  assert.strictEqual(out.high, null);
  assert.strictEqual(calls.length, 0);
});

test("complete after 24h with pagination", async () => {
  const calls = [];
  mock({ calls });
  const out = await PH.refresh(rec(), START + 25 * 60 * MIN);
  assert.strictEqual(out.status, "complete");
  assert.strictEqual(calls.length, 2);
  const again = await PH.refresh(out, START + 30 * 60 * MIN);
  assert.strictEqual(again, out);
  assert.strictEqual(calls.length, 2);
});

test("missing candle rejects and does not mutate record", async () => {
  mock({ missing: [Date.parse("2025-01-01T00:03:00Z")] });
  const r = Object.freeze(rec());
  const snap = JSON.stringify(r);
  await assert.rejects(PH.refresh(r, Date.parse("2025-01-01T00:10:30Z")));
  assert.strictEqual(JSON.stringify(r), snap);
});

test("complete and unavailable records are returned unchanged", async () => {
  const c = { ...rec(), status: "complete" };
  const u = { ...rec(), status: "unavailable" };
  assert.strictEqual(await PH.refresh(c), c);
  assert.strictEqual(await PH.refresh(u), u);
});

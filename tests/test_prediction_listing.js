"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "..", "docs", "index.html"), "utf8");
const m = html.match(/<script>([\s\S]*?)<\/script>/);
assert.ok(m, "inline script bulunamadı");
const SCRIPT = m[1];

function makeEl(id) {
  const listeners = {};
  return {
    id, innerHTML: "", textContent: "", value: "", checked: false, hidden: false, dataset: {}, style: {},
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    addEventListener(t, f) { (listeners[t] = listeners[t] || []).push(f); },
    fire(t, ev) { (listeners[t] || []).forEach((f) => f(ev || { target: this })); },
    setAttribute() {}, removeAttribute() {}, showModal() { this.open = true; }, close() { this.open = false; },
    querySelectorAll() { return []; }, querySelector() { return null; }, closest() { return null; },
  };
}

function coin(i, level = "düşük") {
  return {
    symbol: "COIN" + i, price: 1 + i, chg24: (i % 7) - 3, volume: 250000,
    p_up: 0.02 + i / 2000, p_dn: 0.25 - i / 2000, p_dir: 0.5, vol_zscore: i / 100,
    book: { spread: 0.001, bid_depth_usdt: 2e5, ask_depth_usdt: 2e5, depth_truncated: false },
    monitoring: { status: "unknown", tags: [] }, current_oi: null, futures_errors: [],
    risk: { score: level === "yüksek" ? 3 : 0, level, reasons: level === "yüksek" ? ["Sık fitil/iğne"] : [] },
    spark: [1, 1.01, 1.02, 1.0], ind: {}, why_up: [], why_dn: [], why_dir: [],
    confidence_up: "orta", confidence_dn: "orta",
  };
}

function baseData(coins, extra = {}) {
  return Object.assign({
    generated: "2025-01-01T00:00:00Z", label_version: "first_touch_v1", horizon: 24, threshold: 0.1,
    metrics: { up: { base_rate: 0.1, auc: 0.6, brier: 0.1, precision_top10: 0.2, test_rows: 100 }, dn: { base_rate: 0.1 }, direction: {} },
    importance: { up: [], dn: [], dir: [] },
    coins, pending: [], track: [],
    results_summary: { total: 0, up: { n: 0, hits: 0, rate: null }, dn: { n: 0, hits: 0, rate: null }, ambiguous: 0, avg_max_up: null, avg_max_dn: null, daily: [] },
    price_history: [], meta: { coins: coins.length, candles: 1000, train_rows: 500, features: 55, data_from: "2024-01-01T00:00:00", data_to: "2025-01-01T00:00:00" },
  }, extra);
}

async function loadPage(data, files = {}) {
  const els = {};
  const document = {
    getElementById: (id) => els[id] || (els[id] = makeEl(id)),
    querySelectorAll: () => [], querySelector: () => null, addEventListener() {}, hidden: false, body: makeEl("body"),
  };
  const store = {};
  const ctx = {
    document, console, setInterval: () => 0, clearInterval() {},
    localStorage: { getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); } },
    fetch: async (url) => {
      const name = String(url).split("?")[0];
      if (name in files) return files[name] === null ? { ok: false, status: 404, json: async () => ({}) } : { ok: true, status: 200, json: async () => files[name] };
      return { ok: true, status: 200, json: async () => data };
    },
  };
  ctx.window = ctx;
  ctx.PriceHistory = { quote: async () => 1, refresh: async (r) => r };
  vm.createContext(ctx);
  vm.runInContext(SCRIPT, ctx);
  await new Promise((r) => setTimeout(r, 30));
  return { els, ctx };
}

const rows = (el) => (el.innerHTML.match(/class="row[ "]/g) || []).length;
const all200 = () => Array.from({ length: 200 }, (_, i) => coin(i));

test("200 düşük riskli coin iki listede de 200 satır, 150 sınırı yok", async () => {
  const { els } = await loadPage(baseData(all200()));
  assert.strictEqual(rows(els["list-up"]), 200);
  assert.strictEqual(rows(els["list-dn"]), 200);
});

test("hacim '250 Bin $' biçiminde", async () => {
  const { els } = await loadPage(baseData(all200()));
  assert.ok(els["list-up"].innerHTML.includes("250 Bin $"));
});

test("yüksek riskli coin varsayılan olarak gizlenir, checkbox kapatılınca görünür", async () => {
  const coins = all200();
  coins[7] = coin(7, "yüksek");
  const { els } = await loadPage(baseData(coins));
  assert.strictEqual(rows(els["list-up"]), 199);
  assert.strictEqual(rows(els["list-dn"]), 199);
  assert.ok(els["hidden-count"].textContent.includes("1"));
  els["hide-risk"].checked = false;
  els["hide-risk"].fire("change");
  assert.strictEqual(rows(els["list-up"]), 200);
  assert.strictEqual(rows(els["list-dn"]), 200);
});

test("arama sonrası COIN199 görünür", async () => {
  const { els } = await loadPage(baseData(all200()));
  els["q"].value = "COIN199";
  els["q"].fire("input");
  assert.ok(els["list-up"].innerHTML.includes("COIN199"));
  assert.ok(rows(els["list-up"]) >= 1);
});

test("Sonuçlar sekmesi max_up/max_dn ve hedef rozetlerini gösterir", async () => {
  const mk = (t, sym, side, result, hit, mu, md) => ({ t, sym, side, p: 0.3, p_dir: 0.6, price: 100, reference_price: 100, threshold: 0.1, result, hit, max_up: mu, max_dn: md });
  const track = [
    mk("2025-01-03T00:00:00", "AAA", "up", "yukari", true, 0.123, -0.02),
    mk("2025-01-03T01:00:00", "BBB", "up", "yok", false, 0.03, -0.05),
    mk("2025-01-03T02:00:00", "CCC", "dn", "belirsiz", null, 0.11, -0.11),
    mk("2025-01-03T03:00:00", "DDD", "up", "asagi", false, 0.01, -0.12),
  ];
  const pending = [{ t: "2025-01-04T00:00:00", sym: "EEE", side: "up", p: 0.3, p_dir: 0.6, price: null, reference_price: null, threshold: 0.1 }];
  const rs = { total: 4, up: { n: 3, hits: 1, rate: 1 / 3 }, dn: { n: 0, hits: 0, rate: null }, ambiguous: 1, avg_max_up: 0.07, avg_max_dn: -0.07, daily: [{ date: "2025-01-03", n: 3, hits: 1, rate: 1 / 3 }] };
  const { els } = await loadPage(baseData([coin(1)], { track, pending, results_summary: rs }));
  const h = els["res-table"].innerHTML;
  assert.ok(h.includes("+12,30%"), "max_up yüzdesi");
  assert.ok(h.includes("-12,00%"), "max_dn yüzdesi");
  for (const t of ["Tuttu", "Tutmadı", "Sıra belirsiz", "Ters yön önce geldi", "24 saat dolmadı"]) {
    assert.ok(h.includes(t), t);
  }
  assert.ok(els["res-daily"].innerHTML.includes("2025-01-03"));
});

test("kayıt defteri ayrı ledger.json'dan okunur; veri_yok rozeti ve takip etiketi", async () => {
  const done = { t: "2025-01-02T00:00:00", sym: "LEDG", side: "dn", p: 0.4, result: "veri_yok", hit: null, max_up: null, max_dn: null };
  const hit = { t: "2025-01-02T01:00:00", sym: "HITT", side: "up", p: 0.4, price: 1, reference_price: 1, result: "yukari", hit: true, hit_hours: 5, max_up: 0.15, max_dn: -0.01, close_ret: 0.08 };
  const coins = [coin(1), coin(2)];
  const data = baseData(coins, { meta: { coins: 2, filters: { risk_filter_enabled: true, direction_filter_enabled: true, direction_mode: "balance", top_k: 10 } } });
  const { els } = await loadPage(data, { "ledger.json": { pending: [], track: [done, hit], price_history: [] } });
  const h = els["res-table"].innerHTML;
  assert.ok(h.includes("LEDG") && h.includes("Veri yok"), "veri_yok kaydı");
  assert.ok(h.includes("Tuttu ✓ · 5 sa"), "hedefe ulaşma süresi");
  // balance modunda p_dn > p_up olan coinler düşüş adayıdır ve "Takipte" etiketi alır
  assert.ok(els["list-dn"].innerHTML.includes("Takipte #1"));
  assert.ok(!els["list-up"].innerHTML.includes("Takipte"));
});

test("ledger.json yoksa data.json içindeki defter kullanılır", async () => {
  const track = [{ t: "2025-01-03T00:00:00", sym: "OLDD", side: "up", p: 0.3, price: 1, reference_price: 1, result: "yok", hit: false, max_up: 0.02, max_dn: -0.03 }];
  const { els } = await loadPage(baseData([coin(1)], { track }), { "ledger.json": null });
  assert.ok(els["res-table"].innerHTML.includes("OLDD"));
});

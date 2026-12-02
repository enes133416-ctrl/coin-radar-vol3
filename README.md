# Coin Radar

> **Bu bir yatırım tavsiyesi ürünü değildir.** Model oynaklığı tahmin etmede yönden daha iyidir; hiçbir çıktı al/sat önerisi, otomatik işlem veya emir özelliği değildir. Geçmiş performans gelecek sonuçları garanti etmez.

Coin Radar, Binance USDT spot paritelerinde önümüzdeki 24 saatte **+%10 veya −%10** eşiğine, ters eşiğe ulaşmadan önce ulaşma olasılığını iki ayrı LightGBM modeliyle (`p_up`, `p_dn`) tahmin eder. Üçüncü bir **yön modeli** (`p_dir`) "hareket olursa hangi yöne?" sorusunu yanıtlar. Riskli (fitil atan, aşırı oynak, ince defterli) coinler öneri/takip listelerinden uzak tutulur. Sistem walk-forward doğrulama yapar, sonuçları ve 24 saat sonra gerçekleşen en yüksek/en düşük yüzdeleri statik bir web sitesinde gösterir ve GitHub Actions ile periyodik güncellenir.

- Backend yoktur; site GitHub Pages üzerinde statik çalışır (framework, bundler, npm yok).
- API anahtarı/secret kullanılmaz; yalnızca Binance public endpointleri.
- Model diske kaydedilmez; her başarılı taramada yeniden eğitilir.

## Kurulum (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
node --test tests/test_price_history_browser.js tests/test_prediction_listing.js
python scanner.py
cd docs
python -m http.server 8000
```

Ardından `http://localhost:8000` adresini açın. `scanner.py` **Binance'e ağ erişimi** gerektirir (varsayılan `data-api.binance.vision` ve `fapi.binance.com`). Testler gerçek Binance isteği yapmaz. Ağ yoksa tarama çalışmaz ve eski `docs/data.json` / `docs/report.json` değiştirilmez.

## Dosya yapısı ve modüller

| Yol | Görev |
| --- | --- |
| `scanner.py` | Ana iş akışı: evren, özellikler, walk-forward, tahmin, risk, canlı takip, çıktı yazımı |
| `radar/data.py` | Binance istemcisi (universe, klines, book, futures_history, monitoring) |
| `radar/features.py` | 55 özellik, futures hizalama, cross-sectional özellikler, ilk temas etiketleri |
| `radar/model.py` | split/purge, thin, özellik seçimi, p_up/p_dn/p_dir eğitimi, kalibrasyon, metrikler, evaluate |
| `radar/risk.py` | Kural tabanlı risk filtresi ve ortak aday seçimi (`pick`) |
| `radar/price_history.py` | Ortak fiyat kayıtları (1 dakikalık mumlarla 24 saatlik high/low) |
| `docs/index.html`, `docs/price-history.js` | Statik arayüz ve tarayıcı tarafı fiyat kayıtları |
| `docs/oneri/index.html` | Taslak "Analist Önerisi" sayfası (production'ın yerine geçmez) |
| `arastirma/` | Production'dan bağımsız araştırma betikleri |
| `ANALIZ.md`, `TASARIM.md` | Bir sonraki sürüm için öneriler. **Production koduna uygulanmamıştır.** |

## Özellikler (55)

İlk 41 özellik orijinal production listesidir (getiriler, oynaklık, ATR, Bollinger, RSI, EMA, BTC ilişkisi, zaman, funding, OI, long/short). Sonuna 14 özellik eklenmiştir: `taker_ratio6`, `taker_ratio24`, `taker_imb_change`, `cvd24`, `clv6`, `wick_skew6`, `macd_hist`, `adx14`, `rel_btc24`, `vwap_gap24`, `semivol_ratio72`, `rank_ret24`, `rank_volx`, `breadth24`.

- **Taker verisi** yalnızca mevcut `/api/v3/klines` yanıtındaki `taker buy base asset volume` alanından (index 9) okunur; başka kaynak yoktur.
- Tüm özellikler kapanmış mumlardan ve yalnızca geçmişten hesaplanır (testle doğrulanır).
- `rank_ret24`, `rank_volx`, `breadth24` tüm coinler birleştirildikten sonra **yalnızca aynı zaman damgasındaki** coinlerle hesaplanır. Coin sayısı zamanla değişebildiği için bu özellikler tarihsel olarak tutarsız olabilir (sınırlılık).

## Modeller: `p_up/p_dn` ile `p_dir` farkı

- **`p_up`, `p_dn` (hareket olasılığı):** 24 saat içinde ilgili eşiğe, ters eşikten önce ulaşılma olasılığı. "Hareket olacak mı?" sorusunu yanıtlar.
- **`p_dir` (yön skoru):** Yalnızca tam bir yönün gerçekleştiği örneklerle eğitilir; P(ilk temas yukarı | bir hareket oldu). >0,5 yukarı, <0,5 aşağı eğilim. Sınıf örneği yetersizse model kurulmaz ve `p_dir` null olur.
- Üç olasılık da **isotonic calibration** ile kalibre edilir. Arayüz ham olasılık göstermez; katkı (`why_*`) çubukları ise kalibrasyon öncesi ham skora aittir.

## Etiketleme ve doğrulama

- **İlk temas etiketi:** Referans, i anındaki kapanıştır; i+1…i+24 mumlarına bakılır. Önce hangi eşiğe dokunulursa o yön 1, diğeri 0. Hiçbiri görülmezse ikisi de 0.
- **Aynı mum belirsizliği:** Aynı mumda iki eşik de görülürse sıra bilinemez; iki etiket de NaN olur ve eğitime/değerlendirmeye girmez.
- **Purge:** Train, calibration ve test arasında en az 24 saat boşluk vardır (p_dir modeli dahil). Örnekleme `sample_stride_hours` ile sabit UTC fazında seyreltilir.
- **Walk-forward:** Benzersiz zamanların son ~%30'u, her biri `test_fraction` büyüklüğünde üç ardışık test bloğuna ayrılır. Son production modeli, en güncel ayrı calibration dönemiyle yeniden eğitilir; test/calibration verisi eğitime karışmaz.
- **Futures gecikmesi:** OI ve long/short serileri +1 saat ihtiyatlı gecikmeyle hizalanır (tolerans 2 saat); funding as-of hizalanır (tolerans 24 saat). Güncel OI snapshot'ı geçmişe yazılmaz; eksik veri gelecekle doldurulmaz.
- **Order book snapshot:** Spread/derinlik yalnızca anlık görüntüdür; eğitim özelliği değildir.

## Risk filtresi (`radar/risk.py`)

Her kural ihlali 1 puandır (Binance izleme uyarısı doğrudan 3 puan). Puan ≥ `risk_high_score` → **yüksek**, ≥ `risk_medium_score` → **orta**, aksi **düşük**. Eksik veri ihlal sayılmaz ama nedenlere "veri eksik: …" yazılır.

| Kural | Eşik (config) |
| --- | --- |
| Aşırı saatlik oynaklık | `atr14 > risk_max_atr14` (0,05) |
| 24s aşırı pump/dump | `abs(ret24) > risk_max_abs_ret24` (0,40) |
| Aşırı geniş mum | son 72s tek mum aralığı > `risk_max_candle_range72` (0,20) |
| Sık fitil/iğne | fitil/close > `risk_wick_threshold` (0,04) olan mumların oranı > `risk_max_wick_freq72` (0,15) |
| İnce emir defteri | spread > `risk_max_spread_pct` veya min derinlik < `risk_min_depth_usdt_per_side` |
| Aşırı funding | `abs(funding_rate) > risk_max_abs_funding` |
| OI sıçraması | `abs(oi_change24) > risk_max_abs_oi_change24` |
| İzleme uyarısı | monitoring status = warning |
| Düşük hacim | quoteVolume < `risk_min_volume_usdt` |
| Kısa geçmiş | geçmiş saat < `risk_min_history_hours` |

> **Risk filtresi tasfiye olmayacağını garanti etmez.** Kural tabanlıdır ve tarihsel likidasyon verisi yoktur. Risk değerlendirmesi model eğitimini etkilemez; yalnızca çıktı/seçim aşamasında uygulanır. "Yüksek" riskli coinler takip ve price_history listelerine girmez, tahmin listesinde varsayılan olarak gizlenir.

**Yön filtresi** (`direction_filter_enabled`): yükseliş adayları `p_dir >= direction_up_min`, düşüş adayları `p_dir <= direction_dn_max` koşulunu sağlamalıdır; `p_dir` null olan coin aday olamaz. Yeterli aday yoksa liste **doldurulmaz**.

## Config parametreleri

| Parametre | Açıklama |
| --- | --- |
| `spot_base`, `futures_base` | Binance public taban adresleri |
| `top_n` | `null` ise coin sayısı sınırsız, sayı ise ilk N |
| `min_volume_usdt`, `min_history_hours`, `kline_pages` | Evren hacim eşiği, gerekli geçmiş, 1000'lik kline sayfa sayısı |
| `horizon_hours`, `threshold` | Etiket ufku (24) ve eşik (0,10) |
| `atr_target_enabled`, `atr_*` | ATR tabanlı ikinci etiket; **varsayılan kapalı**, açılırsa yalnızca `comparison` raporuna yazılır |
| `max_spread_pct`, `min_depth_usdt_per_side`, `order_book_limit`, `depth_band_pct` | Order book eleme filtresi |
| `correlation_threshold`, `min_importance_pct`, `min_features` | Özellik seçimi |
| `walk_forward_folds`, `test_fraction`, `calibration_fraction` | Doğrulama düzeni |
| `sample_stride_hours` | Örnekleme sıklığı (≥ horizon olmalı) |
| `min_class_samples`, `calibration_bins`, `top_k` | Sınıf alt sınırı, kalibrasyon aralığı, top-k |
| `funding_interval_hours` | `hours_to_funding` için |
| `request_*` | Timeout, tekrar sayısı, istekler arası bekleme |
| `risk_*` | Risk kuralı eşikleri. **En etkili ayar: `risk_max_atr14`** |
| `direction_filter_enabled`, `direction_up_min`, `direction_dn_max` | Yön filtresi. **Liste çok boş kalırsa `risk_max_atr14`'ü yükseltin, `direction_up_min`'i düşürün, `direction_dn_max`'ı yükseltin (gevşetin).** |
| `skip_assets` | Elenen stable/wrapped varlıklar |
| `model_params` | LightGBM parametreleri |
| `confidence_*` | Güven etiketi eşikleri (yalnızca veri yeterliliği) |

## Arayüz sekmeleri

1. **Tahminler** — iki sütun (yükseliş/düşüş adayları), arama, sıralama, favoriler, "Riskli coinleri gizle", detay penceresi (55 gösterge, risk, order book, katkılar).
2. **Sonuçlar** — 24 saat sonra referans fiyata göre **en yüksek/en düşük %** ve **±%10 hedef isabeti** (Tuttu / Tutmadı / Sıra belirsiz / Ters yön önce geldi). Yüzdeler 24 saatlik mumların high/low değerlerinden hesaplanır, komisyon/kayma içermez.
3. **Fiyat kayıtları** — ortak (otomatik) ve tarayıcıya özel kayıtlar.
4. **Takip** — canlı kayıt defteri (bekliyor / tuttu / tutmadı / sıra belirsiz).
5. **Model** — açıklama, walk-forward metrikleri (AUC, Brier, precision@10, base rate), yön modeli metrikleri, gain importance, kalibrasyon.

Kayıt defterinde `result` yalnızca `yukari`, `asagi`, `yok`, `belirsiz` değerlerini alır.

## Ortak fiyat kayıtları ve tarayıcıya özel kayıtlar

- **Ortak (Otomatik):** Her başarılı taramada `p_up` en yüksek `top_k` coin (risk ve yön filtresinden geçenler) için Binance anlık USDT fiyatı kaydedilir; `data.json` içindeki `price_history` alanında tutulur ve herkes için aynıdır.
- **Bu tarayıcı:** "Yükseliş adaylarını şimdi kaydet" ile ziyaretçinin tarayıcısı Binance'ten quote alır ve `localStorage` (`coin-radar-personal-prices-v1`) içine yazar. Yalnızca o cihazda görünür.
- Sonraki 24 saatin high/low değeri **tamamlanmış 1 dakikalık mumlardan** hesaplanır. Kayıt anını içeren kısmi dakika dışlanır; ilk tam dakikadan başlanır. Mum sürekliliği doğrulanmadan değer yayınlanmaz; eksik mumda önceki doğrulanmış değerler korunur ve hata gösterilir. Fiyat alınamazsa kayıt `unavailable` olur, model fiyatı kullanılmaz.
- En fazla **400 kayıt** tutulur. Yüzdeler teoriktir; komisyon ve kayma içermez.

## GitHub Pages ve otomatik güncelleme

1. Repo ayarlarında **Settings → Pages → Branch: `main`, klasör `/docs`** seçin.
2. `.github/workflows/update.yml` (`update-data`) her 6 saatte bir (`0 */6 * * *`) ve elle (**Actions → update-data → Run workflow**) çalışır. Testleri çalıştırır, `scanner.py`'yi koşar ve değişiklik varsa `docs/data.json` ile `docs/report.json` dosyalarını `veri güncellendi` mesajıyla commit eder. `dry_run` işaretliyse commit atılmaz.
3. Çıktılar yalnızca başarılı taramada güncellenir; hata olursa eski çıktı korunur.

## Bilinen sınırlılıklar

- **Survivorship / seçim yanlılığı:** Evren güncel hacim ve likiditeye göre seçilir; delist edilmiş coinler yoktur.
- **Order book** yalnızca güncel snapshot'tır; tarihsel defter ve **tarihsel likidasyon verisi yoktur**.
- **Monitoring `unknown` güvenli demek değildir.**
- **Güven etiketi** yalnızca veri yeterliliğidir (eksik oran, calibration olay sayısı); istatistiksel güven aralığı değildir.
- Cross-sectional özellikler coin sayısına duyarlıdır.
- Model eğitimi tüm coinlerle yapılır; risk filtresi çıktıyı etkiler, eğitimi etkilemez.

## Başarı iddiası

"Yön tahmini iyileşti" gibi bir iddia yalnızca walk-forward `dir_auc` ve `precision@10` eski duruma göre ölçülüp raporlandığında yapılabilir. Bu depo böyle bir iddiada bulunmaz.

**Yatırım tavsiyesi değildir.**

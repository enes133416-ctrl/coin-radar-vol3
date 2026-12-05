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

Ardından `http://localhost:8000` adresini açın. `scanner.py` **Binance'e ağ erişimi** gerektirir (`data-api.binance.vision`, `fapi.binance.com`; futures API'si bölge engeli verirse `data.binance.vision` arşivi). Testler gerçek Binance isteği yapmaz. Ağ yoksa tarama çalışmaz ve eski `docs/data.json` / `docs/report.json` değiştirilmez.

## Dosya yapısı ve modüller

| Yol | Görev |
| --- | --- |
| `scanner.py` | Ana iş akışı: evren, özellikler, walk-forward, tahmin, risk, canlı takip, çıktı yazımı |
| `radar/data.py` | Binance istemcisi (universe, klines, book, futures_history + arşiv yedeği, monitoring) |
| `radar/features.py` | 55 özellik, futures hizalama, cross-sectional özellikler, ilk temas etiketleri |
| `radar/model.py` | split/purge, thin, özellik seçimi, p_up/p_dn/p_dir eğitimi, kalibrasyon, metrikler, evaluate |
| `radar/risk.py` | Kural tabanlı risk filtresi ve ortak aday seçimi (`pick`) |
| `radar/price_history.py` | Ortak fiyat kayıtları (1 dakikalık mumlarla 24 saatlik high/low) |
| `docs/index.html`, `docs/price-history.js` | Statik arayüz ve tarayıcı tarafı fiyat kayıtları |
| `docs/data.json` | Son tarama: coinler, olasılıklar, metrikler, özet |
| `docs/ledger.json` | Kalıcı kayıt defteri: bekleyen/sonuçlanan tahminler ve ortak fiyat kayıtları |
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
- **Futures arşiv yedeği:** `fapi.binance.com` bazı bölgelerden (GitHub Actions dahil) HTTP 451 döndürür. Bu ilk görüldüğünde tarama boyunca canlı API bir daha denenmez ve OI, global ve top trader long/short oranları `data.binance.vision` günlük *metrics* arşivinden (son `futures_archive_days` gün) okunur. Arşiv ~1 gün gecikmeyle yayınlandığından seriler eğitimde ve canlı tahminde **aynı sabit gecikmeyle** (`futures_archive_lag_hours`, 48 saat) hizalanır. Funding arşivde günlük olmadığı için bu modda boştur. İndirilen günler `.cache/futures-archive` altında önbelleklenir.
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

**Yön filtresi** (`direction_filter_enabled`) iki modda çalışır ve mod her taramada `meta.direction` alanına yazılır:

- **`p_dir`**: yön modelinin walk-forward `dir_auc` değeri `direction_min_auc` (0,55) ve üzerindeyse; yükseliş adayları `p_dir >= direction_up_min`, düşüş adayları `p_dir <= direction_dn_max` koşulunu sağlamalıdır.
- **`balance`**: yön modeli zayıfsa (AUC eşiğin altında, model kurulamadı ya da isotonic kalibrasyon tüm coinlere aynı `p_dir` değerini verdiyse). Bu durumda eski filtre ya tüm coinleri tek yöne atıyor ya da listeyi tamamen boşaltıyordu. Yükseliş adayı için `p_up > p_dn`, düşüş adayı için `p_dn > p_up` aranır.

Yeterli aday yoksa liste **doldurulmaz**.

## Config parametreleri

| Parametre | Açıklama |
| --- | --- |
| `spot_base`, `futures_base` | Binance public taban adresleri |
| `top_n` | `null` ise coin sayısı sınırsız, sayı ise ilk N |
| `min_volume_usdt`, `min_history_hours`, `kline_pages` | Evren hacim eşiği, gerekli geçmiş, 1000'lik kline sayfa sayısı (5 → ~208 gün) |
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
| `direction_min_auc` | Yön modelinin kullanılması için gereken en düşük walk-forward `dir_auc`; altında `balance` modu |
| `futures_archive_*` | Arşiv yedeği: açık/kapalı, taban adres, gün sayısı, sabit gecikme (saat), paralel indirme, önbellek klasörü |
| `ledger_max_track`, `ledger_max_pending`, `price_history_max` | Kayıt defteri kapasiteleri (5000 / 500 / 1000) |
| `direction_filter_enabled`, `direction_up_min`, `direction_dn_max` | Yön filtresi. **Liste çok boş kalırsa `risk_max_atr14`'ü yükseltin, `direction_up_min`'i düşürün, `direction_dn_max`'ı yükseltin (gevşetin).** |
| `skip_assets` | Elenen stable/wrapped varlıklar |
| `model_params` | LightGBM parametreleri |
| `confidence_*` | Güven etiketi eşikleri (yalnızca veri yeterliliği) |

## Arayüz sekmeleri

Koyu tema varsayılandır (işletim sistemi açık temadaysa açık tema); sağ üstteki düğmeyle değiştirilebilir. Yükseliş/düşüş renkleri (`#20b2aa` / `#ef5b5b` koyu, `#008c82` / `#d9465f` açık) renk körlüğü doğrulayıcısından geçirilmiştir; renk hiçbir yerde tek başına anlam taşımaz (▲/▼ ikonları ve metin etiketleri vardır).

1. **Tahminler** — iki sütun (yükseliş/düşüş), arama, sıralama (olasılık, baz orana göre kat, oynaklık, hacim, değişim), favoriler, "yalnızca takip adayları", "Riskli coinleri gizle". Olasılık çubuğundaki dikey çizgi baz orandır, `×` değeri baz orana göre kattır. Takip defterine giren adaylar sol kenar şeridi ve "Takipte #n" etiketiyle işaretlenir. Satıra tıklayınca detay penceresi (55 gösterge, risk, order book, katkılar, bu coinin kayıtları) açılır.
2. **Performans** — canlı isabet kartları (tahmin ortalaması ve baz oranla birlikte), günlük isabet grafiği, canlı kalibrasyon grafiği, filtrelenebilir/sayfalı kayıt defteri (bekleyenlerde kalan süre çubuğu), CSV dışa aktarma, günlük özet tablosu. (Eski "Sonuçlar" ve "Takip" sekmeleri aynı veriyi iki kez gösteriyordu; birleştirildi.)
3. **Fiyat kayıtları** — ortak (otomatik) ve tarayıcıya özel kayıtlar, iki yön, hedef görüldü mü, kaynak filtresi, CSV ve "kayıtlarımı temizle".
4. **Model** — veri kaynağı ve yön modu açıklaması, walk-forward metrikleri (AUC, Brier, ilk-10 isabeti, baz oran, kat), kalibrasyon grafiği ve tablosu, gain importance.

## Kayıt defteri (`docs/ledger.json`)

- Her taramada her yönden ilk `top_k` aday (risk ve yön filtresinden geçen) `pending` listesine yazılır. Aynı coin ve yön için 24 saatlik penceresi hâlâ açık bir kayıt varsa yenisi **eklenmez**; böylece örtüşen pencereler aynı hareketi birden çok kez sayıp istatistiği şişirmez.
- Kayıtta `p`, `p_other`, `p_dir`, `rank`, `risk` saklanır. Referans fiyat yayından sonraki ilk tam saatlik mumun açılışıdır.
- 24 saat dolunca ilk temas kuralıyla sonuçlanır: `result` ∈ `yukari`, `asagi`, `yok`, `belirsiz`, `veri_yok`. Ayrıca `max_up`, `max_dn`, `close_ret` (24s kapanış getirisi) ve `hit_hours` (hedefe kaç saatte ulaşıldı) yazılır.
- Coin o taramada evrende değilse mumları ayrıca indirilir. 72 saat içinde hâlâ veri yoksa kayıt eskiden olduğu gibi sessizce silinmez; `veri_yok` olarak deftere geçer.
- Kapasite: 5000 sonuçlanan, 500 bekleyen, 1000 fiyat kaydı. `data.json` yalnızca son 300 sonucu ve `results_summary` özetini (30 günlük günlük özet, olasılık kovalarına göre canlı kalibrasyon, ortalama tahmin, medyan hedef süresi) taşır.
- İlk çalıştırmada eski `data.json` içindeki `pending`/`track`/`price_history` otomatik olarak deftere taşınır.

## Ortak fiyat kayıtları ve tarayıcıya özel kayıtlar

- **Ortak (Otomatik):** Her başarılı taramada her iki yönün adayları (risk ve yön filtresinden geçen ilk `top_k`) için Binance anlık USDT fiyatı kaydedilir; `ledger.json` içindeki `price_history` alanında tutulur ve herkes için aynıdır.
- **Bu tarayıcı:** "Adayları şimdi kaydet" ile ziyaretçinin tarayıcısı Binance'ten quote alır ve `localStorage` (`coin-radar-personal-prices-v1`) içine yazar. Yalnızca o cihazda görünür.
- Sonraki 24 saatin high/low değeri **tamamlanmış 1 dakikalık mumlardan** hesaplanır. Kayıt anını içeren kısmi dakika dışlanır; ilk tam dakikadan başlanır. Mum sürekliliği doğrulanmadan değer yayınlanmaz; eksik mumda önceki doğrulanmış değerler korunur ve hata gösterilir. Fiyat alınamazsa kayıt `unavailable` olur, model fiyatı kullanılmaz.
- Yüzdeler teoriktir; komisyon ve kayma içermez.

## GitHub Pages ve otomatik güncelleme

1. Repo ayarlarında **Settings → Pages → Branch: `main`, klasör `/docs`** seçin.
2. `.github/workflows/update.yml` (`update-data`) her 4 saatte bir (`17 */4 * * *`) ve elle (**Actions → update-data → Run workflow**) çalışır. Testleri çalıştırır, `scanner.py`'yi koşar ve değişiklik varsa `docs/data.json`, `docs/report.json` ve `docs/ledger.json` dosyalarını `veri güncellendi` mesajıyla commit eder. Aynı anda iki çalışma olmaz (`concurrency`); push reddedilirse uzak dalla birleştirip tekrar dener. Futures arşivi `actions/cache` ile önbelleklenir. `dry_run` işaretliyse commit atılmaz.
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

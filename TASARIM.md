# TASARIM — Bir Sonraki Sürüm İçin Tasarım Önerileri

> **Önemli:** Bu belge bir **öneri taslağıdır** ve mevcut production koduna uygulanmamıştır. Production davranışı korunur. Yatırım tavsiyesi değildir.

## 1. Mevcut production (korunan davranış)

- Etiket: ±%10 simetrik, 24 saat, ilk temas; aynı mum belirsiz (NaN).
- Modeller: `p_up`, `p_dn`, `p_dir` — LightGBM + isotonic calibration, walk-forward, 24 saat purge.
- Arayüz: iki sütunlu tahmin listesi (yükseliş/düşüş), Performans (eski Sonuçlar + Takip birleşik), Fiyat kayıtları, Model sekmeleri; koyu/açık tema.
- Kayıt defteri (`docs/ledger.json`) `result` değerleri: `yukari`, `asagi`, `yok`, `belirsiz`, `veri_yok`.
- Yön filtresi, yön modeli zayıfsa (`dir_auc < direction_min_auc`) `p_up`/`p_dn` dengesine geçer.
- Risk ve yön filtresi yalnızca çıktı/seçim aşamasında uygulanır.

## 2. Öneri A — ATR tabanlı asimetrik bariyer (uygulanmadı)

- Fikir: Eşiği coin oynaklığına göre ölçeklemek (`clip(atr14·k, min, max)`) ve yukarı/aşağı bariyerleri farklı çarpanlarla (ör. 3:1) tanımlamak.
- Gerekçe: Sabit ±%10, düşük oynaklıklı coinlerde nadir, yüksek oynaklıklı coinlerde sık olaydır; sınıf dengesi coin bazında çok değişir.
- Riskler: Etiket tanımı değiştiği için eski `track` kayıtlarıyla karşılaştırılamaz (yeni `label_version` gerekir); asimetrik bariyer baz oranı değiştirir, kalibrasyon yeniden yorumlanmalıdır.
- Mevcut durum: `atr_target_enabled=false`; açılırsa yalnızca `report.json › comparison` altında fixed/atr karşılaştırması üretir, production tahminleri ±%10 kalır.

## 3. Öneri B — EV tablosu ana sayfa (uygulanmadı)

- Fikir: Kullanıcı hedef/stop/maliyet seçer; `EV = p·(hedef−maliyet) − (1−p)·(stop+maliyet)` ve başabaş olasılığı `(stop+maliyet)/(hedef+stop)` hesaplanır; Wilson %90 bandı ile belirsizlik gösterilir.
- Tasarım taslağı: `docs/oneri/index.html` (koyu tema, sıralanabilir tek tablo, kalibrasyon grafiği, pending ledger).
- Riskler: Model olasılıkları ±%10 simetrik hedefe göre kalibredir; farklı hedef/stop için EV yaklaşık bir senaryodur. EV göstermek, kullanıcıya işlem sinyali gibi algılanabilir; yatırım tavsiyesi değildir uyarısı öne çıkarılmalıdır.

## 4. Öneri C — Tek tablo arayüz (uygulanmadı)

- Fikir: Yükseliş/düşüş sütunlarını tek sıralanabilir tabloda birleştirmek.
- Artı: Daha çok kolon (EV, ATR, likidite). Eksi: Mobilde yatay kaydırma, iki yönlü karşılaştırmanın zorlaşması. Production iki sütunlu düzeni korur.

## 5. Öneri D — Ranking modeli (uygulanmadı)

- Fikir: Coinleri zaman damgası içinde sıralamak için LambdaRank. Gerekçe: Ürün top-k seçimine dayanır.
- Riskler: Olasılık kalibrasyonu kaybolur; mevcut sistemin "kalibre olasılık" sözü bozulur. Önce precision@10'un mevcut modele göre ölçülü iyileşmesi gösterilmelidir.

## 6. Öneri E — Yeni veri kaynakları (uygulanmadı)

Yeni endpoint/API/veri kaynağı eklenmez. Tek istisna: taker hacmi, mevcut `/api/v3/klines` yanıtının index 9 alanından okunur.

## 7. Kabul ölçütü

Bir öneri production'a alınmadan önce: (1) walk-forward `dir_auc` / `precision@10` eski duruma göre ölçülüp raporlanmalı, (2) sızıntı testleri geçmeli, (3) `label_version` değişiyorsa eski kayıtlar ayrılmalı, (4) arayüzde yatırım tavsiyesi uyarısı korunmalıdır.

Yatırım tavsiyesi değildir.

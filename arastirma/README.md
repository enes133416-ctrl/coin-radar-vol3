# arastirma/ — Araştırma Betikleri

Bu klasör **production'dan ayrıdır**: `radar/` veya `scanner.py` içe aktarılmaz, çıktı dosyalarına yazılmaz. Amaç gösterge ailelerini, sızıntı risklerini ve aşırı uyumu incelemektir. **Yatırım tavsiyesi değildir.**

Tüm betikler `arastirma` klasöründen çalışır:

```powershell
cd arastirma
python gostergeler_analiz.py      # korelasyon kümeleri, PCA, aile içi korelasyon
python sinyal_testi.py            # sinyal enjeksiyonu
python gurultu_testi.py           # gürültü özellikleriyle aşırı uyum
python ablasyon.py                # 11 özellik seti ablasyonu
python ablasyon.py --real         # Binance public verisi (ağ gerekir)
python gostergeler_analiz.py --real
```

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| `gostergeler.py` | Wilder RMA/EMA, true range, ATR, RSI, stochastic, StochRSI, KDJ, Williams %R, CCI, MACD, Bollinger, Parabolic SAR, SuperTrend, OBV, VWAP, MFI, ADX, CMF; `feature_frame`; `FAMILIES`; `triple_barrier`; `synthetic_market`; `real_market` |
| `gostergeler_analiz.py` | Spearman kümeleri, PCA etkin boyut, aile içi korelasyon |
| `sinyal_testi.py` | flow / momentum / kontrol senaryoları |
| `gurultu_testi.py` | 5/10/20/35/60 gürültü özelliğiyle train-test AUC ayrışması |
| `ablasyon.py` | 11 özellik seti, AUC/Brier/BSS/top10/EV |

## Yöntem özeti

- **FAMILIES:** trend, momentum, volatility, flow, orderflow, position.
- **triple_barrier:** 3×ATR yukarı, 1×ATR aşağı, 24 saat; aynı barda iki temas NaN; son 24 satır NaN.
- **synthetic_market:** ortak piyasa faktörü, volatilite kümelenmesi, taker imbalance ve opsiyonel gözlenebilir drift (`drift`, `drift_source`). Drift, t-1'de bilinen değerden gelir; fitil ve hacim yalnızca mevcut ve geçmiş şoklardan üretilir (gelecek sızıntısı yok).
- **Bölme:** zaman sıralı train / calibration / test; **24 saat purge** (sinyal testinde 6 saat, etiket ufku kadar).

## Sızıntı riskleri

Gelecekten türetilen özellik, örtüşen etiketler, aynı zaman damgası dışı cross-sectional bilgi, snapshot verinin geçmişe yazılması ve test verisiyle kalibrasyon başlıca risklerdir. Ayrıntı için `../ANALIZ.md`.

## Bulgular hakkında

Bu klasördeki betikler belge hazırlanırken **çalıştırılmamıştır**; bu nedenle burada ölçülmüş sayısal bulgu verilmez. Beklenen yorumlar:

- **Korelasyon/PCA:** Aynı ailedeki göstergeler yüksek korelasyonludur; etkin boyut gösterge sayısından küçük çıkması beklenir.
- **Sinyal testi:** Kontrol AUC ≈ 0,50; enjekte sinyal doğru ailede yakalanmalı.
- **Gürültü testi:** Özellik arttıkça train AUC yükselir, test AUC ≈ 0,50.
- **Ablasyon:** Aile çıkarmanın etkisi gürültü düzeyinden büyükse aile bilgi taşıyordur.

Sonuçlar **sentetik** veriyle üretilirse gerçek piyasada edge garantisi vermez. `--real` sonuçları da survivorship bias ve küçük örneklem nedeniyle garanti değildir.

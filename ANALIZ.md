# ANALIZ — Bir Sonraki Sürüm İçin Analiz Notları

> **Önemli:** Bu belge bir **öneri/analiz taslağıdır**. Buradaki hiçbir madde mevcut production koduna uygulanmamıştır (ATR tabanlı asimetrik bariyer, EV ana sayfası, tek tablo arayüz, ranking/LambdaRank, yeni result durumları, yeni endpoint/veri kaynağı). Yatırım tavsiyesi değildir.

## 1. Amaç ve kapsam

Mevcut sistem ±%10 simetrik eşikte ilk temas olasılığını (p_up, p_dn) ve yön skorunu (p_dir) üretir. Bu belge, araştırma betiklerinin (`arastirma/`) yöntemlerini, bulgu türlerini ve sınırlılıklarını özetler. Betikler **sentetik veriyle** çalışır; `--real` seçeneği Binance public verisi kullanır.

## 2. Sayısal bulgular hakkında dürüstlük notu

Bu belge yazılırken araştırma betikleri çalıştırılmamıştır; dolayısıyla aşağıda **ölçülmüş sayı yoktur**. Her bölüm "ne ölçülür, nasıl yorumlanır" şeklindedir. Sayıları üretmek için:

```powershell
cd arastirma
python gostergeler_analiz.py
python sinyal_testi.py
python gurultu_testi.py
python ablasyon.py
```

Sentetik sonuçlar yalnızca **boru hattının doğruluğunu** sınar (sızıntı yok mu, enjekte sinyal yakalanıyor mu, gürültüye uyum var mı); gerçek piyasada bir edge olduğunu **göstermez ve garanti etmez**.

## 3. Yöntemler

### 3.1 Korelasyon kümeleri ve PCA (`gostergeler_analiz.py`)
- Göstergelerin Spearman |ρ| matrisinden `1-|ρ|` mesafesiyle ortalama bağlantılı hiyerarşik kümeleme yapılır.
- PCA'nın özdeğerlerinden **katılım oranı** `(Σλ)²/Σλ²` etkin boyut olarak raporlanır; %90 varyans için gereken bileşen sayısı da yazılır.
- Aile içi ortalama |ρ| (trend, momentum, volatility, flow, orderflow, position) hesaplanır.
- **Beklenen yorum:** Aynı aileden göstergeler (ör. RSI/StochRSI/Williams %R) yüksek ortak değişim taşır; etkin boyut gösterge sayısından belirgin küçükse çoğu gösterge yedeklidir. Production'daki `correlation_threshold=0.9` elemesi bu yedekliliği kısmen karşılar.

### 3.2 Sinyal enjeksiyon testi (`sinyal_testi.py`)
- Üç senaryo: kontrol (sinyal yok), flow (t-1'deki taker imbalance getiriye etki eder), momentum (son 6 saatlik getiri işareti etki eder).
- Her aile ayrı LightGBM ile eğitilir; zaman sıralı bölme ve purge uygulanır.
- **Beklenti:** Kontrol AUC ≈ 0,50; flow senaryosunda orderflow/flow, momentum senaryosunda momentum/trend ailesi öne çıkmalı. Bu olmuyorsa özellik/etiket hattında hata vardır.

### 3.3 Gürültü testi (`gurultu_testi.py`)
- 5/10/20/35/60 saf gürültü özelliğiyle eğitim ve test AUC'si karşılaştırılır.
- **Beklenti:** Özellik sayısı arttıkça eğitim AUC'si yükselir, test AUC'si ≈ 0,50 kalır; ayrışma aşırı uyum riskinin ölçüsüdür. Çok özellikli (55) production modelinde `min_child_samples`, `reg_lambda` ve özellik seçiminin neden gerekli olduğunu gösterir.

### 3.4 Ablasyon (`ablasyon.py`)
- 11 özellik seti (6 aile, 3 kombinasyon, "hepsi-orderflow", "hepsi"), zaman sıralı train/calibration/test, **24 saat purge**.
- Hedef: triple-barrier (3×ATR yukarı, 1×ATR aşağı, 24 saat; aynı barda temas NaN).
- Metrikler: AUC, Brier, BSS (Brier skill score), top10 precision, EV(R) = p·(3−maliyet) − (1−p)·(1+maliyet).
- **Yorum:** Seti kaldırınca AUC/BSS düşüyorsa o aile bilgi taşıyordur; fark gürültü düzeyindeyse (±0,01 AUC) aile çıkarılabilir. EV(R) yalnızca maliyet varsayımı altında anlamlıdır.

## 4. Sızıntı riskleri ve alınan önlemler

| Risk | Önlem |
| --- | --- |
| Özellikte gelecek veri | Yalnızca kapanmış mum ve geçmiş pencereler; test: 700. saatten sonrasını değiştirmek önceki özellikleri değiştirmez |
| Etiket örtüşmesi | 24 saat purge (train→cal→test), `thin()` ile 24 saatlik örnekleme |
| Futures verisinin gecikmesi | OI/long-short +1 saat gecikme, funding as-of; güncel snapshot geçmişe yazılmaz |
| Order book | Yalnızca snapshot; eğitim özelliği değil |
| Cross-sectional özellikler | Yalnızca aynı zaman damgası; coin sayısı değişimi sınırlılık |
| Sentetik üretimde sızıntı | Mum t'nin fitil/hacim/taker değeri yalnızca t ve geçmiş şoklardan türetilir |
| Kalibrasyon | Ayrı calibration dönemi; test verisi kullanılmaz |

## 5. Sınırlılıklar

- Sentetik piyasa gerçek mikro-yapıyı (likidasyon zincirleri, haber şokları, rejim değişimi) içermez.
- Survivorship bias: güncel likit evren seçimi.
- Tarihsel likidasyon ve order book verisi yok.
- Çok sayıda test/ablasyon çoklu karşılaştırma yanlılığı yaratır.

## 6. Gelecek önerileri (UYGULANMADI)

Aşağıdakiler yalnızca tasarım fikirleridir ve production'a **uygulanmamıştır**:
1. ATR tabanlı asimetrik bariyer (config'te `atr_target_enabled` varsayılan kapalıdır; açılsa bile yalnızca karşılaştırma raporuna yazar).
2. EV tablosunun ana sayfa olması (taslak: `docs/oneri/index.html`).
3. İki sütunlu arayüzün tek tabloya çevrilmesi.
4. Ranking modeli / LambdaRank.
5. Yeni endpoint, yeni API veya yeni veri kaynağı.

Yatırım tavsiyesi değildir.

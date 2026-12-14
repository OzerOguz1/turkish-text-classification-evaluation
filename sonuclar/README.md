# Sonuç dosyaları

Veri seti sırası TTC-3600, TTC-4900 ve TRT-11'dir. CSV dosyalarında ondalık ayraç noktadır. Doküman sıra numaraları test bölümüne göre sıfırdan başlar. S1 temel temizleme, S2 Snowball, S3 Zeyrek senaryosudur.

## 01_ana_deney

`kod/01_ana_deney.ipynb` defterinin çıktılarıdır.

| Dosya | İçerik |
| --- | --- |
| `TEST_*.csv`, `TRAIN_*.csv` | Her model ve ön işleme senaryosu için test ve eğitim puanları (geleneksel, derin, ön eğitimli fastText, Transformer, BERTurk vektörleri ile LinSVC) |
| `SONUC_TABLOSU_TUM.csv`, `SONUC_PIVOT_TestF1.csv`, `SONUC_OZET_aile.csv`, `SONUC_RAPOR.xlsx` | Birleşik sonuç tabloları |
| `SONUC_secim_yanliligi.csv` | Doğrulama puanıyla seçilen ve test puanı en yüksek olan yapılandırmalar |
| `preds_*.npy`, `preds_*.npz` | Test tahminleri |
| `cv_*.csv`, `seed_*.csv`, `seed_raw_*.csv`, `friedman_*.csv`, `nemenyi_*.csv`, `mcnemar_*.csv` | Geleneksel modellerde çapraz doğrulama, tekrarlı eğitim ve sıra karşılaştırmaları |
| `seed_gpu_*.csv`, `bootstrap_ci.csv`, `cross_family_mcnemar.csv`, `kararlilik_karsilastirma.csv` | Aile temsilcilerinin tekrarlı eğitimi, bootstrap güven aralıkları ve aileler arası McNemar testi |
| `fs_*.csv`, `fs_chi2_sweep_*.csv`, `k_analysis.csv` | Öznitelik seçimi ve TF-IDF öznitelik sayısı analizleri |
| `ablation_*.csv` | BERTurk ön işleme ve eğitim tasarımı ablasyonları |
| `transformer_kirpma_raporu.csv`, `belge_uzunluk.csv`, `eda_ozet.csv` | Doküman uzunlukları ve bağlam kırpma |
| `onisleme_*.csv`, `zeyrek_belirsizlik.csv` | Ön işleme denetimleri |
| `xai_*.csv`, `lime_*.csv`, `shap_*.csv`, `keywords_*.csv` | Açıklama yöntemlerinin çıktıları ve özetleri |
| `*.png` | Karışıklık matrisleri (`cm_*`), eğitim eğrileri (`conv_*`), dikkat ve IG görselleri (`attn_*`), diğer grafikler (`plot_*`) |
| `tablo_*.tex` | LaTeX tablo çıktıları |

Her sonuç satırındaki `_MUHUR` sütunu, satırın üretildiği veri ve ön işleme mührünü taşır.

## 02_aciklama_analizleri

Derin ağlar için LIME, SHAP ve IG katkıları, Transformer modelleri için LIME katkıları, çapraz vaka özeti (`xai_capraz_vaka_ozet.csv`), token parçalanma istatistikleri (`belirtec_parcalanma.csv`) ve ilgili grafikler.

## 03_dokuman_duzeyi

**Metin örtüşmesi ve sınıflandırma**

- `test_ortusme.csv`: `exact`, S1 temizliğinden sonra eğitim veya doğrulamayla birebir eşleşen test dokümanıdır. `near`, birebir eşleşmeyen bir test dokümanının en az bir eğitim veya doğrulama metniyle ardışık beş kelimelik dizilerin kümeleri üzerinden Jaccard benzerliğinin 0,85 veya daha yüksek olmasıdır. `keep`, bu iki eşleşme türünün dışında kalan dokümandır.
- `siniflandirma.csv`, `mcnemar.csv`: aynı tahminlerin tüm test dokümanlarında ve iki alt kümede değerlendirilmesi. McNemar testinde süreklilik düzeltmesi, üç aile çifti için veri seti içinde Holm düzeltmesi uygulanmıştır.
- `eslestirilmis_farklar.csv`: fark A eksi B'dir. %95 yüzdelik aralıklar sınıf içinde 2.000 eşleştirilmiş doküman bootstrap örneklemesinden elde edilmiştir (random seed = 42).
- `temsilci_bes_tekrar.csv`, `temsilci_orneklem_ss.csv`: aile temsilcilerinin beş tekrardaki puanları, ortalaması, n − 1 bölenli örneklem standart sapması ve değişim katsayısı.
- `yerel_ag_on_isleme.csv`: her veri setinde seçilen ağın mimarisi ve kelime gömme türü sabitken üç ön işleme senaryosundaki doğrulama ve test makro-F1 puanları.
- `trt11_ana_ve_m3_tahminleri.csv`: TRT-11'in 6.989 test dokümanında ana deneydeki ve CPU ölçümündeki BERTurk ve LogReg tahminleri.

**Açıklamalar**

- `klasik_xai_102_belge.csv`, `klasik_xai_102_ozet.csv`: örtüşme saptanmayan 102 dokümanda geleneksel açıklama modellerinin sonuçları. `random` sütunu on rastgele sıralamanın ortalama silme etkisidir. `kazanc` sütunları yöntemin AOPC-C değeri ile rastgele referansın farkıdır.
- `dikkat_belge.csv`, `dikkat_kosullar.csv`, `dikkat_karsitliklar.csv`: son katman dikkat sıralamasının S1 ve S3 girdileriyle, doküman başına bir ve on rastgele sıralamaya karşı silme etkisi. Dört koşul ve üç veri setindeki 12 Wilcoxon testine tek Holm düzeltmesi uygulanmıştır. Ortalama etkilerin %95 aralıkları 10.000 eşleştirilmiş örneklemeye dayanır.
- `gercek_hedef_belge.csv`, `gercek_hedef_ozet.csv`, `gercek_hedef_test.csv`: aynı 102 dokümanın S3 girdilerinde üç derin ağ ve üç Transformer temsilcisi için gerçek sınıf hedefli LIME, SHAP ve IG sonuçları.
- `ortak_hedef_belge.csv`, `ortak_hedef_ozet.csv`, `ortak_hedef_test.csv`: yalnızca doğru sınıflandırılan alt örneklemde AOPC-C karşılaştırması.

**Çıkarım maliyeti**

- `m3_tahmin.csv`: süre ölçümünde kullanılan modellerin TRT-11 test tahminleri. BERTurk girdisi özel token'larla birlikte 512 token'da sağdan kırpılmıştır.
- `m3_ozet.csv`: tüm test bölümünün ve zamanlanan ilk 200 dokümanın makro-F1 puanları.
- `m3_sureler.csv`: Apple M3 üzerindeki üç ham tekrar. Tek doküman gecikmesi ortanca toplam sürenin 200'e bölünmesiyle, 32 dokümanlı gruplardaki işleme hızı 200'ün ortanca süreye bölünmesiyle bulunmuştur.
- `m3_fark.csv`: iki model arasındaki makro-F1 farkı ve sınıf içinde 2.000 eşleştirilmiş bootstrap örneklemesine dayanan aralığı.
- `kaynak_olcumleri.csv`: üç veri setinde model boyutu, bellek ve süre ölçümleri.

## 04_ortusme_ve_etiket_denetimleri

- `trt11_birebir_eslesme_tum_esler.csv`: S1 temizliğinden sonra eğitim veya doğrulama metinleriyle birebir eşleşen 468 TRT-11 test dokümanının tüm eşleri. `hicbir_es_uyusmuyor`, test etiketi eşlerin hiçbirinin etiketiyle aynı değilse True'dur (283 doküman). `esler_karisik`, eşler kendi aralarında farklı kategorilere atanmışsa True'dur. `tahmin_bir_esin_etiketi`, ana deneydeki BERTurk tahmini yanlış ve eşlerden birinin kategorisine eşitse True'dur.
- `trt11_birebir_eslesme_etiket.csv`, `trt11_cakisma_283.csv`, `trt11_cakisma_kategori_capraz.csv`: aynı dokümanların eş etiketleri, etiketi hiçbir eşiyle uyuşmayan 283 doküman ve bunların test etiketi ile eşlerin çoğunluk etiketine göre dağılımı.
- `trt11_ana_karisiklik_sayim.csv`: ana deneydeki BERTurk tahminlerinin 11 × 11 karışıklık matrisi. Satırlar gerçek, sütunlar tahmin edilen kategorilerdir.
- `trt11_ilk200_uzunluk.csv`: çıkarım süresinin ölçüldüğü ilk 200 test dokümanı ile test bölümünün S1 uzunlukları. `tok`, özel token'lar dahil token sayısıdır.
- `trt11_15k_30k_uyum.csv`, `ttc_15k_30k_uyum.csv`: 15.000 öznitelikli açıklama modelleri ile 30.000 öznitelikli ana modellerin test makro-F1 puanları ve aynı sınıfı öngördükleri test dokümanı oranı.
- `egitim_dogrulama_ortusme.csv`: eğitim ve doğrulama bölümleri arasındaki birebir ve yakın eşleşmeler, etiketi eşleriyle uyuşmayan doğrulama dokümanları ve eğitim bölümü içindeki tekrar grupları.
- `klasik_102_aopc_c_s.csv`, `klasik_102_aopc_s_ozet.csv`: geleneksel açıklama modellerinde 102 dokümanın AOPC-C ve AOPC-S değerleri ve veri seti özetleri. `_lo` ve `_hi` sütunları %95 yüzdelik bootstrap aralığıdır. `kayit_` ön ekli sütunlar `03_dokuman_duzeyi/klasik_xai_102_belge.csv` dosyasındaki AOPC-C değerleridir.
- `ortusme_esik_duyarliligi.csv`: yakın eşleşme tanımına duyarlılık (`kod/denetim/esik_duyarlilik.py`). Jaccard eşiği 0,70 ile 0,95 arasında, kelime dizisi uzunluğu 0,85 eşiğinde üç, beş ve sekiz olarak değiştirilmiştir. Her tanım için birebir ve yakın eşleşen test dokümanı sayıları ile kalan dokümanlarda ana karşılaştırmadaki BERTurk (S1) tahminlerinin makro-F1 puanı verilmiştir. Model eğitimi içermez.
- `klasik_102_lime_duyarlilik.csv`, `klasik_102_lime_duyarlilik_ozet.csv`, `klasik_102_lime_kota_asimi.csv`: geleneksel açıklama modellerinde LIME'ın puanladığı kelime sayısına göre duyarlılık hesabı (`kod/denetim/lime_duyarlilik.py`). `LIME10` ana protokoldeki on kelimelik sıralama, `LIMEtum` bütün kelimelerin puanlandığı sıralama, `LIME10s` silme ve korumanın on kelimelik sıralamanın pozitif katkılı konumlarıyla sınırlandığı hesaptır. `randoms_` sütunları aynı sayıda rastgele konumla alınan referanstır. Kota aşımı dosyası, her silme oranında kotanın pozitif katkılı konum sayısını aştığı doküman sayısını verir. `LIME10` sütunları `klasik_102_aopc_c_s.csv` dosyasındaki LIME değerleriyle aynıdır.

## 05_ek_deneyler

`kod/02_ek_deneyler.ipynb` defterinin çıktılarıdır (NVIDIA T4, random seed = 42). Bütün denetimlerin sonucu `kontrol_ozeti.csv`, yazılım sürümleri `ortam.json` dosyasındadır.

- `A_*.csv`: BERTurk S0 ve S1 koşuları, eşleştirilmiş bootstrap aralıkları, McNemar testi ve token uzunlukları.
- `B_*.csv`: Transformer temsilcilerinde S1 girdisi ve tahmin edilen sınıfla LIME, SHAP, IG ve dikkat için doküman düzeyinde AOPC-C ve AOPC-S, özetler ve Wilcoxon testleri.
- `C_*.csv`: derin ağlarda S3 girdisi ve gerçek sınıfla aynı ölçüler.
- `D_*.csv`: test eşleri çıkarılmış eğitim bölümleri, geleneksel temsilciler ve BERTurk sonuçları.
- `s0_denetimi.csv`, `trt11_ham_kunye_orani.csv`: S0 temizliğinin künye denetimi.
- `preds_BERTurk_*.npy`: test tahminleri.

## 06_coklu_seed

`kod/03_coklu_seed.ipynb` defterinin çıktılarıdır (NVIDIA A100, random seed 42, 123 ve 456, 36 koşu). `E_coklu_seed_kosular.csv` koşuları, `E_coklu_seed_senaryo_ozet.csv` senaryo ortalamalarını, `E_coklu_seed_fark_seed.csv` ve `E_coklu_seed_fark_ozet.csv` S1'e göre eşleştirilmiş farkları verir.

## 07_temiz_bolum_ve_konum

- `temiz_bolum_aile_farki.csv`: eşleşmeleri çıkarılmış eğitim ve doğrulama bölümleriyle eğitilen BERTurk ile geleneksel temsilci arasındaki makro-F1 ve doğruluk farkı (tam test bölümü ve eğitimde eşi bulunmayan test dokümanları).
- `aciklama_102_token_sayisi.csv`: 102 açıklama dokümanında ilk 256 kelimenin özel token'larla birlikte tuttuğu konum sayısı.

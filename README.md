# Türkçe metin sınıflandırmasında ön işleme, model aileleri, istatistiksel sağlamlık ve açıklama güveninin değerlendirilmesi

Bu depo, aynı adlı makalenin kodlarını, bölünme indekslerini ve doküman düzeyindeki sonuç dosyalarını içerir.

> **English summary.** Code, split indices and document-level results for a study on Turkish news text classification. Three preprocessing scenarios (basic cleaning, Snowball stemming, Zeyrek lemmatization) are compared across traditional machine learning models, word-embedding-based neural networks and Transformer models on TTC-3600, TTC-4900 and TRT-11. The repository also covers the statistical robustness analyses (repeated training, McNemar tests with Holm correction, bootstrap confidence intervals, overlap audits), inference cost measurements and the faithfulness evaluation of LIME, SHAP, Integrated Gradients and attention explanations.

## Çalışmanın kapsamı

- **Veri setleri.** TTC-3600 (6 sınıf, 3.600 haber), TTC-4900 (7 sınıf, 4.900 haber) ve TRT-11 (11 sınıf, 34.941 haber). Her veri seti sınıf oranları korunarak %70 eğitim, %10 doğrulama ve %20 test olarak bölünmüştür (random seed = 42).
- **Ön işleme senaryoları.** S1 temel temizleme, S2 Snowball ile gövdeleme, S3 Zeyrek ile lemma tabanlı gövdeleme. BERTurk için ayrıca doğal metne yakın S0 girdisi sınanmıştır.
- **Model aileleri.** TF-IDF öznitelikleriyle dokuz geleneksel sınıflandırıcı, kelime gömme tabanlı CNN, LSTM, GRU, BiLSTM ve BiGRU ağları, beş Transformer modeli (BERTurk, ELECTRA-TR, XLM-RoBERTa, mBERT, DistilBERT). Ana tarama 306 yapılandırmayı kapsar.
- **İstatistiksel sağlamlık.** Beş katlı çapraz doğrulama, tekrarlı eğitim, BERTurk ön işleme karşılaştırmasının üç random seed ile yinelenmesi, aileler arası McNemar testi ve Holm düzeltmesi, eşleştirilmiş bootstrap güven aralıkları.
- **Örtüşme denetimi.** Test dokümanlarının eğitim ve doğrulama metinleriyle birebir ve yakın eşleşmeleri, eşleşmeler çıkarılarak yeniden değerlendirme ve yeniden eğitim, TRT-11'de etiket çakışmaları.
- **Çıkarım maliyeti.** TRT-11'de BERTurk ve lojistik regresyon için aynı CPU üzerinde gecikme ve işleme hızı.
- **Açıklama güveni.** LIME, SHAP, Integrated Gradients ve son katman dikkati için silme etkisi (AOPC-C), koruma etkisi (AOPC-S) ve rastgele sıralama referansı.

## Depo yapısı

```
kod/
  01_ana_deney.ipynb        ana tarama, istatistiksel testler, açıklama yöntemleri, birleşik sonuç tabloları
  02_ek_deneyler.ipynb      S0 ve S1 girdisi, 102 dokümanda açıklama güveni, eşleşmeler çıkarılarak yeniden eğitim
  03_coklu_seed.ipynb       BERTurk ön işleme karşılaştırması, üç random seed
  denetim/                  bölünme, örtüşme ve açıklama denetimlerinin betikleri
sonuclar/                   doküman düzeyindeki sonuç dosyaları (ayrıntılar: sonuclar/README.md)
sekiller/                   makaledeki Şekil 1–5 (dosya adları makaledeki numaralarla aynıdır)
bolunme/                    bölünme indeksleri ve parmak izleri
requirements.txt
LICENSE
```

## Veri

Ham veri setleri depoda yer almaz. Kaynaklarından indirilip `veri/` klasörüne aşağıdaki adlarla konmalıdır.

| Veri seti | Dosya adı | Kaynak |
| --- | --- | --- |
| TTC-3600 | `veri/TTC-3600.zip` | Kılınç ve ark. (2017), TTC-3600: A new benchmark dataset for Turkish text categorization |
| TTC-4900 | `veri/TTC-4900_7allV03-2.csv` | Yıldırım ve Yıldız (2018), özgün dosya adı `7allV03-2.csv` |
| TRT-11 | `veri/TRT-11_trt_11_category.xlsx` | https://github.com/gurkan08/datasets/tree/master/trt_11_category, özgün dosya adı `trt_11_category.xlsx` |

`bolunme/` klasöründeki dosyalar bölünmenin yeniden kurulmasına gerek kalmadan denetlenmesini sağlar.

- `<veri seti>_bolunme.csv`: beş karakterden uzun metinler tutulduktan sonraki satır indeksi (`satir_indeksi`), dokümanın bölümü (`bolum`), bölüm içindeki sırası ve kategorisi.
- `split_fingerprint.csv`: bölüm indekslerinin, test etiketlerinin ve ön işlenmiş test metinlerinin MD5 parmak izleri. Defterler ve betikler bölünmeyi kurduktan sonra bu değerlerle karşılaştırma yapar.

## Çalıştırma

Defterler Google Colab'da GPU ile çalıştırılmıştır (NVIDIA A100, ek deneylerin bir bölümü T4). Girdi dosyaları Google Drive'da `MyDrive/NLP_Ders/` klasöründen okunur. Çalışma klasörü her defterin ilk kod hücresinden değiştirilebilir.

1. `kod/01_ana_deney.ipynb` ana taramayı yürütür ve model ağırlıklarını, tahminleri ve sonuç tablolarını üretir.
2. `kod/02_ek_deneyler.ipynb` ana defterin ürettiği ağırlık ve önbellek dosyalarını kullanır.
3. `kod/03_coklu_seed.ipynb` yalnızca ham veriyi ve S3 metin önbelleklerini kullanır.

Denetim betikleri CPU üzerinde çalışır. Komutlar `kod/denetim` klasöründe verilmelidir. Çıktılar bulunulan klasördeki `yeniden_uretim/` altına yazılır.

```bash
pip install -r requirements.txt
cd kod/denetim
python build_splits.py            # bölünmeyi ve S1, S2 metinlerini kurar, parmak izlerini denetler
python dup_trainval.py            # eğitim ve doğrulama arasındaki örtüşme
python klasik_temiz_egitim.py     # eşleşmeler çıkarılarak geleneksel temsilcilerin yeniden eğitimi
python temiz_bolum_aile_farki.py  # aynı bölümlerde BERTurk ile geleneksel temsilci farkı
python trt11_etiket_cakismasi.py  # TRT-11 etiket çakışmaları ve karışıklık sayımları
python aciklama_modeli_uyumu.py   # açıklama modelleri ile ana modellerin uyumu
python aopc_klasik.py             # geleneksel modellerde LIME ve SHAP için AOPC-C ve AOPC-S
python lime_duyarlilik.py         # LIME'ın puanladığı kelime sayısına göre duyarlılık (Bölüm 8.1)
python esik_duyarlilik.py         # yakın eşleşme eşiğine ve dizi uzunluğuna duyarlılık (Bölüm 7.3)
python klasik_aopc_s_ozet.py      # AOPC-S özetleri ve Wilcoxon testleri
```

| Betik | İşlev |
| --- | --- |
| `prep_cells.py` | Stopwords listesi, temel temizleme ve Snowball ile gövdeleme (ana defterin ön işleme hücreleri) |
| `build_splits.py` | Katmanlı 70/10/20 bölünme, S1 ve S2 metinleri, parmak izi denetimi |
| `ortusme.py` | Birebir ve yakın eşleşme araması (beş kelimelik diziler, Jaccard ≥ 0,85) |

Deneylerde kullanılan başlıca sürümler: Python 3.13, PyTorch 2.13–2.14, Transformers 5.13–5.24, scikit-learn 1.6–1.7, SHAP 0.52–0.54, XGBoost 3.4. Koşulara ait sürüm kayıtları `sonuclar/05_ek_deneyler/ortam.json` ve `sonuclar/06_coklu_seed/E_ortam.json` dosyalarındadır.

## Makaledeki tablo ve şekillerin kaynakları

| Makale | Sonuç dosyaları | Kod |
| --- | --- | --- |
| Tablo 6, 7, 8 ve Şekil 2, 3 (ana tarama) | `sonuclar/01_ana_deney/` (`TEST_*.csv`, `SONUC_TABLOSU_TUM.csv`) | `01_ana_deney.ipynb` |
| Bölüm 4.1 (öznitelik seçimi) | `sonuclar/01_ana_deney/fs_*.csv` | `01_ana_deney.ipynb` |
| Tablo 9 (a) (üç random seed) | `sonuclar/06_coklu_seed/` | `03_coklu_seed.ipynb` |
| Tablo 9 (b) (eğitim tasarımı ablasyonu) | `sonuclar/01_ana_deney/ablation_*.csv` | `01_ana_deney.ipynb` |
| Tablo 10 (BERTurk uyarlama yöntemleri) | `sonuclar/01_ana_deney/TEST_bert_emb_svc.csv`, `TEST_bert_ft_emb_svc.csv` | `01_ana_deney.ipynb` |
| Tablo 11 (token ve kırpma) | `sonuclar/01_ana_deney/transformer_kirpma_raporu.csv`, `sonuclar/02_aciklama_analizleri/belirtec_parcalanma.csv` | `01_ana_deney.ipynb` |
| Tablo 12 (çapraz doğrulama ve sıralar) | `sonuclar/01_ana_deney/cv_*.csv`, `seed_*.csv`, `friedman_ranks_*.csv` | `01_ana_deney.ipynb` |
| Tablo 13 (tekrarlı eğitim) | `sonuclar/03_dokuman_duzeyi/temsilci_bes_tekrar.csv`, `temsilci_orneklem_ss.csv`, `sonuclar/01_ana_deney/seed_gpu_*.csv`, `bootstrap_ci.csv` | `01_ana_deney.ipynb` |
| Tablo 14 (aileler arası karşılaştırma) | `sonuclar/03_dokuman_duzeyi/mcnemar.csv`, `eslestirilmis_farklar.csv`, `siniflandirma.csv`, `test_ortusme.csv`, `sonuclar/01_ana_deney/cross_family_mcnemar.csv` | `01_ana_deney.ipynb` (tahminler), `denetim/ortusme.py` (eşleşme araması) |
| Bölüm 6.1 (S0 girdisi, tek seed) | `sonuclar/05_ek_deneyler/A_*.csv` | `02_ek_deneyler.ipynb` |
| Tablo 15 ve Bölüm 7.3 (eşleşme denetimi, eşik duyarlılığı ve yeniden eğitim) | `sonuclar/05_ek_deneyler/D_*.csv`, `sonuclar/04_ortusme_ve_etiket_denetimleri/egitim_dogrulama_ortusme.csv`, `sonuclar/07_temiz_bolum_ve_konum/temiz_bolum_aile_farki.csv`, `sonuclar/04_ortusme_ve_etiket_denetimleri/ortusme_esik_duyarliligi.csv` | `02_ek_deneyler.ipynb`, `denetim/` |
| Tablo 16 (doğrulama ve test sıralamaları) | `sonuclar/01_ana_deney/SONUC_secim_yanliligi.csv` | `01_ana_deney.ipynb` |
| Tablo 17 ve Bölüm 7.5 (çıkarım maliyeti) | `sonuclar/03_dokuman_duzeyi/m3_*.csv`, `kaynak_olcumleri.csv`, `sonuclar/04_ortusme_ve_etiket_denetimleri/trt11_ilk200_uzunluk.csv` | kayıtlı ölçümler |
| Tablo 18 (açıklama güveni) | `sonuclar/03_dokuman_duzeyi/klasik_xai_102_*.csv`, `gercek_hedef_*.csv`, `ortak_hedef_*.csv`, `sonuclar/04_ortusme_ve_etiket_denetimleri/klasik_102_aopc_*.csv`, `sonuclar/05_ek_deneyler/B_*.csv`, `C_*.csv` | `02_ek_deneyler.ipynb`, `denetim/aopc_klasik.py`, `denetim/klasik_aopc_s_ozet.py` |
| Tablo 19 (doküman düzeyindeki sonuçlar ve LIME duyarlılığı) | `sonuclar/04_ortusme_ve_etiket_denetimleri/klasik_102_aopc_c_s.csv`, `klasik_102_lime_*.csv` | `denetim/aopc_klasik.py`, `denetim/lime_duyarlilik.py` |
| Tablo 20 (dikkat, girdi biçimi ve sıralama sayısı) | `sonuclar/03_dokuman_duzeyi/dikkat_*.csv` | kayıtlı hesaplar |
| Bölüm 2.5 (açıklama modellerinin uyumu, token sayıları) | `sonuclar/04_ortusme_ve_etiket_denetimleri/*_15k_30k_uyum.csv`, `sonuclar/07_temiz_bolum_ve_konum/aciklama_102_token_sayisi.csv` | `denetim/aciklama_modeli_uyumu.py`, `denetim/temiz_bolum_aile_farki.py` |
| Şekil 4 (çapraz vaka) | `sonuclar/02_aciklama_analizleri/` | `01_ana_deney.ipynb` |
| Tablo 21, 22, Şekil 5 ve Bölüm 9 (hata analizi) | `sonuclar/04_ortusme_ve_etiket_denetimleri/trt11_*.csv` | `denetim/trt11_etiket_cakismasi.py` |

Makalede ön eğitimli fastText kullanan ağlar kelime gömme tabanlı sinir ağları ailesi içinde sayılmıştır. `SONUC_secim_yanliligi.csv` dosyasındaki iki "Derin Ağ" satırı birlikte değerlendirildiğinde Tablo 16'daki 12 grup elde edilir.

## Notlar

- İnce ayarlı model ağırlıkları, kelime gömme dosyaları ve S3 metin önbellekleri boyutları nedeniyle depoda yer almaz. Bunlar `01_ana_deney.ipynb` tarafından yeniden üretilir.
- `sonuclar/03_dokuman_duzeyi/` klasöründeki çıkarım süresi ölçümleri, dikkat koşulları ve gerçek sınıf hedefli açıklama hesapları kayıtlı çıktılar olarak verilmiştir.
- Sonuç dosyalarında ondalık ayraç noktadır. Test dokümanlarının sıra numaraları sıfırdan başlar.
- `sonuclar/01_ana_deney/` klasöründeki her sonuç satırı, veri ve ön işleme mührünü (`_MUHUR`) taşır. Makaledeki sonuçların mührü `0e84b021a65f` değeridir.

## Lisans

Kodlar ve sonuç dosyaları MIT lisansı ile paylaşılmıştır (`LICENSE`). Veri setleri kendi kaynaklarının koşullarına tabidir.

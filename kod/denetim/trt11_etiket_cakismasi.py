"""TRT-11 test bölümünde birebir eşleşen dokümanların etiket çakışmaları ve ana deney karışıklık matrisi.

Makale Bölüm 9'daki sayımların (birebir eşleşen 468 test dokümanı, hiçbir eşiyle etiketi uyuşmayan 283 doküman,
bunlardan yanlış sınıflandırılan ve eşinin kategorisi öngörülenler) ve Tablo 20–21 ile Şekil 6'nın dayandığı
karışıklık sayımlarının kaynağıdır. Model eğitimi içermez. Ana deneydeki BERTurk tahminleri
sonuclar/03_dokuman_duzeyi/trt11_ana_ve_m3_tahminleri.csv dosyasından okunur.

Komut kod/denetim klasöründe çalıştırılmalıdır. Çıktılar yeniden_uretim/ altına yazılır.
"""
import os, sys, numpy as np, pandas as pd
from collections import Counter, defaultdict
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
_BURASI = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
PAKET = os.path.abspath(os.path.join(_BURASI, '..', '..'))
CIKTI = os.path.join(os.getcwd(), 'yeniden_uretim')
os.makedirs(CIKTI, exist_ok=True)
if 'SP' not in globals():
    exec(open(os.path.join(_BURASI, 'build_splits.py'), encoding='utf-8').read())

S = SP['TRT-11']; labels = S['labels']
s1_tr, s1_va, s1_te = list(S['S1_tr']), list(S['S1_va']), list(S['S1_te'])
y_tr, y_va, y_te = np.asarray(S['y_tr']), np.asarray(S['y_va']), np.asarray(S['y_te'])
pool_txt = s1_tr + s1_va; pool_y = np.concatenate([y_tr, y_va]); pool_idx = np.concatenate([S['idx_tr'], S['idx_va']])
ntr = len(s1_tr)

T = pd.read_csv(os.path.join(PAKET, 'sonuclar', '03_dokuman_duzeyi', 'trt11_ana_ve_m3_tahminleri.csv'))
assert (T.source_idx.values == S['idx_te']).all() and (T.gercek.values == y_te).all()
yp = T.ana_BERTurk.values
print('ana deney BERTurk: makro-F1 %.4f, doğruluk %.4f' % (f1_score(y_te, yp, average='macro'), accuracy_score(y_te, yp)))

# birebir eşleşmeler (S1 temizliğinden sonra aynı metin; boş metin eşleşme sayılmaz)
pos = defaultdict(list)
for j, t in enumerate(pool_txt):
    pos[t].append(j)
exact = [i for i, t in enumerate(s1_te) if t in pos]

# 1) tüm eşleriyle birebir eşleşen test dokümanları
rows = []
for i in exact:
    ps = list(pos[s1_te[i]]); labs = [labels[int(pool_y[p])] for p in ps]
    y = labels[int(y_te[i])]; pred = labels[int(yp[i])]
    rows.append(dict(test_idx=i, source_idx=int(S['idx_te'][i]), test_etiketi=y, es_sayisi=len(ps),
                     es_source_idx='|'.join(str(int(pool_idx[p])) for p in ps),
                     es_bolumu='|'.join('egitim' if p < ntr else 'dogrulama' for p in ps),
                     es_etiketleri='|'.join(labs),
                     hicbir_es_uyusmuyor=all(l != y for l in labs), esler_karisik=len(set(labs)) > 1,
                     ana_BERTurk_tahmini=pred, tahmin_dogru=(pred == y),
                     tahmin_bir_esin_etiketi=(pred in labs and pred != y)))
E_tum = pd.DataFrame(rows)
E_tum.to_csv(os.path.join(CIKTI, 'trt11_birebir_eslesme_tum_esler.csv'), index=False, encoding='utf-8-sig')
c = E_tum[E_tum.hicbir_es_uyusmuyor]
print('birebir eşleşen test dokümanı %d | hiçbir eşiyle uyuşmayan %d | eşleri karışık %d' % (len(E_tum), len(c), int(E_tum.esler_karisik.sum())))
print('çakışmalı dokümanlarda yanlış tahmin %d | eşin kategorisi öngörülen %d' % (int((~c.tahmin_dogru).sum()), int(c.tahmin_bir_esin_etiketi.sum())))
print('birebir eşleşenlerde doğru %d/%d | kalanlarda doğru %d/%d' % (int(E_tum.tahmin_dogru.sum()), len(E_tum),
      int((np.delete(yp, exact) == np.delete(y_te, exact)).sum()), len(y_te) - len(exact)))

# 2) eşlerin çoğunluk etiketi ve çakışmalı 283 doküman
recs = []
for i in exact:
    ls = pool_y[pos[s1_te[i]]]; cnt = Counter(ls); maj = cnt.most_common(1)[0][0]
    recs.append(dict(i=i, y=y_te[i], maj=maj, all_diff=all(l != y_te[i] for l in ls), any_diff=any(l != y_te[i] for l in ls),
                     mixed=len(cnt) > 1, n=len(ls), maxidx_lab=pool_y[max(pos[s1_te[i]], key=lambda j: pool_idx[j])]))
E = pd.DataFrame(recs)
E2 = E.copy()
for k in ('y', 'maj', 'maxidx_lab'):
    E2[k] = E2[k].map(lambda v: labels[v])
E2.to_csv(os.path.join(CIKTI, 'trt11_birebir_eslesme_etiket.csv'), index=False)

TR_AD = {'bilim_teknoloji': 'bilim ve teknoloji', 'dunya': 'dünya', 'egitim': 'eğitim', 'ekonomi': 'ekonomi', 'guncel': 'güncel',
         'gundem': 'gündem', 'kultur_sanat': 'kültür ve sanat', 'saglik': 'sağlık', 'spor': 'spor', 'turkiye': 'Türkiye', 'yasam': 'yaşam'}
A = E[E.all_diff]
ct = pd.crosstab(A.y.map(lambda k: TR_AD[labels[k]]), A.maj.map(lambda k: TR_AD[labels[k]]))
ct.to_csv(os.path.join(CIKTI, 'trt11_cakisma_kategori_capraz.csv'))

A2 = A.copy(); A2['pred'] = yp[A2.i.values]
A2['pred_eq_partner'] = [p in set(pool_y[pos[s1_te[i]]]) for p, i in zip(A2.pred, A2.i)]
A2['pred_eq_maj'] = A2.pred == A2.maj
A2.assign(y=A2.y.map(lambda k: labels[k]), maj=A2.maj.map(lambda k: labels[k]), pred=A2.pred.map(lambda k: labels[k])).to_csv(
    os.path.join(CIKTI, 'trt11_cakisma_283.csv'), index=False)

# 3) ana deney karışıklık sayımları (satır gerçek, sütun tahmin)
cmm = confusion_matrix(y_te, yp, labels=range(len(labels)))
pd.DataFrame(cmm, index=labels, columns=labels).to_csv(os.path.join(CIKTI, 'trt11_ana_karisiklik_sayim.csv'))
dusuk = [labels.index(x) for x in ('gundem', 'guncel', 'turkiye', 'yasam')]
hata_dusuk = sum(cmm[k].sum() - cmm[k, k] for k in dusuk)
c_dusuk = A2[A2.y.isin(dusuk)]
print('düşük duyarlılıklı dört kategoride hata %d | bunlardan çakışmalı ve eşinin kategorisi öngörülen %d' % (
      hata_dusuk, int(((c_dusuk.pred != c_dusuk.y) & c_dusuk.pred_eq_partner).sum())))

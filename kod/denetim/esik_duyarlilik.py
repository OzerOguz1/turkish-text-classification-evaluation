"""Yakın eşleşme tanımına duyarlılık (makale Bölüm 2.2 ve 7.3).

Test dokümanlarının eğitim ve doğrulama metinleriyle yakın eşleşmesi, Jaccard eşiği ve kelime dizisi
uzunluğu değiştirilerek yeniden sayılır. Her tanımda birebir ve yakın eşleşen test dokümanları çıkarılır,
kalan dokümanlarda ana karşılaştırmadaki BERTurk (S1) tahminlerinin makro-F1 puanı hesaplanır.
Model eğitimi yapılmaz. Kayıtlı tahminler: sonuclar/01_ana_deney/preds_BERTurk_*_S1-Temel.npy.

Komut kod/denetim klasöründe çalıştırılmalıdır. Çıktı yeniden_uretim/ altına yazılır.
"""
import os, sys, numpy as np, pandas as pd
_BURASI = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
PAKET = os.path.abspath(os.path.join(_BURASI, '..', '..'))
ANA = os.path.join(PAKET, 'sonuclar', '01_ana_deney')
CIKTI = os.path.join(os.getcwd(), 'yeniden_uretim')
os.makedirs(CIKTI, exist_ok=True)
sys.path.insert(0, _BURASI)
from ortusme import ortusme_bul
if 'SP' not in globals():
    exec(open(os.path.join(_BURASI, 'build_splits.py'), encoding='utf-8').read())

TANIMLAR = [(5, e) for e in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)] + [(3, 0.85), (8, 0.85)]


def makro_f1(y, p):
    f = []
    for k in np.union1d(y, p):
        tp = np.sum((y == k) & (p == k)); fp = np.sum((y != k) & (p == k)); fn = np.sum((y == k) & (p != k))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


out = []
for ad, S in SP.items():
    yte = np.asarray(S['y_te'])
    bt = np.load(os.path.join(ANA, 'preds_BERTurk_%s_S1-Temel.npy' % ad.replace('-', '')))
    assert len(bt) == len(yte), ad
    havuz = list(S['S1_tr']) + list(S['S1_va'])
    for n, esik in TANIMLAR:
        be, ya = ortusme_bul(S['S1_te'], havuz, esik=esik, n=n)
        birebir = np.array([bool(b) for b in be]); yakin = np.array([bool(y) and not b for b, y in zip(be, ya)])
        kalan = ~birebir & ~yakin
        out.append(dict(dataset=ad, dizi_uzunlugu=n, jaccard_esigi=esik, test=len(yte), birebir=int(birebir.sum()),
                        yakin=int(yakin.sum()), kalan=int(kalan.sum()),
                        berturk_makro_f1_tam=makro_f1(yte, bt),
                        berturk_makro_f1_birebir_cikarilmis=makro_f1(yte[~birebir], bt[~birebir]),
                        berturk_makro_f1_kalan=makro_f1(yte[kalan], bt[kalan])))
R = pd.DataFrame(out)
R.to_csv(os.path.join(CIKTI, 'ortusme_esik_duyarliligi.csv'), index=False)
print(R.round(4).to_string(index=False))

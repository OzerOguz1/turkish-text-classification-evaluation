"""Açıklama modelleri (15.000 öznitelik) ile ana sınıflandırma modellerinin (30.000 öznitelik) uyumu.

Makale Bölüm 2.5'teki uyuşma oranlarının ve açıklama modellerinin test makro-F1 puanlarının kaynağıdır.
TTC veri setlerinde ana model TF-IDF ve LinearSVC (S2), açıklama modeli yalnızca eğitim bölümünde üç katlı
sigmoid kalibrasyonlu LinearSVC'dir. TRT-11'de iki model de lojistik regresyondur (S1).

Komut kod/denetim klasöründe çalıştırılmalıdır. Çıktılar yeniden_uretim/ altına yazılır.
"""
import os, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
_BURASI = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
PAKET = os.path.abspath(os.path.join(_BURASI, '..', '..'))
ANA = os.path.join(PAKET, 'sonuclar', '01_ana_deney')
CIKTI = os.path.join(os.getcwd(), 'yeniden_uretim')
os.makedirs(CIKTI, exist_ok=True)
if 'SP' not in globals():
    exec(open(os.path.join(_BURASI, 'build_splits.py'), encoding='utf-8').read())


def tfidf(k):
    return TfidfVectorizer(ngram_range=(1, 2), max_features=k, sublinear_tf=True, min_df=2)


# ---- TTC-3600 ve TTC-4900
rows = []
for name in ['TTC-3600', 'TTC-4900']:
    S = SP[name]; y = S['y_te']
    rec = np.load(os.path.join(ANA, 'preds_classical_%s.npz' % name.replace('-', '')), allow_pickle=True)['LinSVC[S2-Snowball]']
    p30 = Pipeline([('tfv', tfidf(30000)), ('clf', LinearSVC(C=1.0, max_iter=2000, random_state=42))]).fit(S['S2_tr'], S['y_tr']).predict(S['S2_te'])
    p15 = Pipeline([('tfv', tfidf(15000)), ('clf', CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=5000, random_state=42), method='sigmoid', cv=3))]).fit(
        S['S2_tr'], S['y_tr']).predict(S['S2_te'])
    rows.append(dict(veri_seti=name, test_belgesi=len(y),
                     makroF1_30k_kayitli=f1_score(y, rec, average='macro'), makroF1_30k_yeniden=f1_score(y, p30, average='macro'),
                     kayitli_yeniden_ayni_tahmin=float(np.mean(rec == p30)), makroF1_15k_aciklama=f1_score(y, p15, average='macro'),
                     uyusma_15k_30k_kayitli=float(np.mean(p15 == rec)), uyusma_15k_30k_yeniden=float(np.mean(p15 == p30))))
U = pd.DataFrame(rows); U.to_csv(os.path.join(CIKTI, 'ttc_15k_30k_uyum.csv'), index=False)
print(U.round(4).to_string(index=False))

# ---- TRT-11
S = SP['TRT-11']; y = S['y_te']
def fit(maxf, maxit):
    return Pipeline([('tfv', tfidf(maxf)), ('clf', LogisticRegression(max_iter=maxit, C=1.0, random_state=42))]).fit(S['S1_tr'], S['y_tr'])
pr30 = fit(30000, 2000).predict(S['S1_te']); pr15 = fit(15000, 5000).predict(S['S1_te'])
V = pd.DataFrame([{'model': 'LogReg 30k (max_iter 2000)', 'test_macroF1': round(f1_score(y, pr30, average='macro'), 4)},
                  {'model': 'LogReg 15k (max_iter 5000)', 'test_macroF1': round(f1_score(y, pr15, average='macro'), 4)},
                  {'model': 'uyusma', 'test_macroF1': round(float((pr30 == pr15).mean()), 4)}])
V.to_csv(os.path.join(CIKTI, 'trt11_15k_30k_uyum.csv'), index=False)
print(V.to_string(index=False))

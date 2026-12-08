"""Leakage control, classical representatives: retrain after removing every training/validation
document that exactly or nearly matches a test document; same test set."""
import sys, time, pickle, numpy as np, pandas as pd
import os
_BURASI = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
PAKET = os.path.abspath(os.path.join(_BURASI, '..', '..'))
VERI = os.path.join(PAKET, 'veri')
CIKTI = os.path.join(os.getcwd(), 'yeniden_uretim')
os.makedirs(CIKTI, exist_ok=True)
sys.path.insert(0, _BURASI)
from ortusme import ortusme_bul
if 'SP' not in globals():
    exec(open(os.path.join(_BURASI, 'build_splits.py'), encoding='utf-8').read())
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
from scipy.stats import chi2
TFIDF_KW = dict(ngram_range=(1, 2), max_features=30000, sublinear_tf=True, min_df=2)
KAYIT = {'TTC-3600': 0.9443, 'TTC-4900': 0.9229, 'TRT-11': 0.7747}
def mcnemar(y, a, b):
    n01 = int(np.sum((a == y) & (b != y))); n10 = int(np.sum((a != y) & (b == y)))
    return n01, n10, (1.0 if n01 + n10 == 0 else float(chi2.sf((abs(n01 - n10) - 1) ** 2 / (n01 + n10), 1)))
def ga(y, a, b, n=2000, seed=42):
    rng = np.random.default_rng(seed); gr = [np.where(y == k)[0] for k in np.unique(y)]; d = []
    for _ in range(n):
        ix = np.concatenate([rng.choice(g, len(g), replace=True) for g in gr])
        d.append(f1_score(y[ix], a[ix], average='macro') - f1_score(y[ix], b[ix], average='macro'))
    return np.percentile(d, [2.5, 97.5])
rows = []
for ad, var, mdl in [('TTC-3600', 'S2', 'LinSVC'), ('TTC-4900', 'S2', 'LinSVC'), ('TRT-11', 'S1', 'LogReg')]:
    S = SP[ad]; ntr, nva = len(S['y_tr']), len(S['y_va'])
    havuz = list(S['S1_tr']) + list(S['S1_va'])
    be, ya = ortusme_bul(S['S1_te'], havuz)
    cik = set(i for b, y in zip(be, ya) for i in b + y)
    tr_k = np.array([i for i in range(ntr) if i not in cik])
    va_k0 = [j for j in range(nva) if ntr + j not in cik]
    be2, ya2 = ortusme_bul([S['S1_va'][j] for j in va_k0], [S['S1_tr'][i] for i in tr_k])
    va_k = np.array([j for j, b, y in zip(va_k0, be2, ya2) if not b and not y])
    yte = np.asarray(S['y_te'])
    keep = np.array([not b and not y for b, y in zip(be, ya)])
    def fit(ix):
        clf = LinearSVC(C=1.0, max_iter=2000, random_state=42) if mdl == 'LinSVC' else LogisticRegression(max_iter=2000, C=1.0, random_state=42)
        p = Pipeline([('t', TfidfVectorizer(**TFIDF_KW)), ('c', clf)]).fit([S[var + '_tr'][i] for i in ix], S['y_tr'][ix])
        return p
    t0 = time.time()
    pa = fit(np.arange(ntr)); a = pa.predict(S[var + '_te'])
    pb = fit(tr_k); b = pb.predict(S[var + '_te'])
    va_a = f1_score(S['y_va'][va_k], pa.predict([S[var + '_va'][j] for j in va_k]), average='macro')
    va_b = f1_score(S['y_va'][va_k], pb.predict([S[var + '_va'][j] for j in va_k]), average='macro')
    lo, hi = ga(yte, b, a); n01, n10, p = mcnemar(yte, b, a)
    r = dict(dataset=ad, model=f'{mdl}[{var}]', egitim=ntr, egitim_temiz=len(tr_k), dogrulama=nva, dogrulama_temiz=len(va_k),
             cikan_egitim=ntr - len(tr_k), cikan_dogrulama=nva - len(va_k),
             kayitli_test_f1=KAYIT[ad], tum_egitim_test_f1=f1_score(yte, a, average='macro'),
             temiz_egitim_test_f1=f1_score(yte, b, average='macro'),
             fark_temiz_eksi_tum=f1_score(yte, b, average='macro') - f1_score(yte, a, average='macro'),
             fark_ga_alt=lo, fark_ga_ust=hi, yalniz_temiz_dogru=n01, yalniz_tum_dogru=n10, mcnemar_p=p,
             eslesmesiz_test_n=int(keep.sum()),
             tum_egitim_eslesmesiz_f1=f1_score(yte[keep], a[keep], average='macro'),
             temiz_egitim_eslesmesiz_f1=f1_score(yte[keep], b[keep], average='macro'),
             temiz_dogrulama_f1_tum=va_a, temiz_dogrulama_f1_temiz=va_b, ayni_tahmin=float((a == b).mean()))
    rows.append(r); print(ad, f'{time.time()-t0:.0f}s', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(CIKTI, 'D_klasik_temiz_egitim.csv'), index=False)

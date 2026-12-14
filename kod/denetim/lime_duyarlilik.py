"""Sensitivity of the classical LIME deletion results to the number of scored words.

The main protocol (aopc_klasik.py) scores the ten highest-weighted words per document with LIME
and gives every other word a zero score. This script repeats the calculation on the same 102
non-overlapping documents, models, perturbation samples and random rankings in three forms:
  LIME10      ten scored words, as in the main protocol
  LIMEtum     every word of the document scored
  LIME10s     deletion and retention limited to the positively scored positions of LIME10,
              compared with random rankings that select the same number of positions
It also counts, for each ratio, the documents whose quota exceeds the positively scored positions."""
import os, numpy as np, pandas as pd
_BURASI = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
PAKET = os.path.abspath(os.path.join(_BURASI, '..', '..'))
CIKTI = os.path.join(os.getcwd(), 'yeniden_uretim')
os.makedirs(CIKTI, exist_ok=True)
if 'SP' not in globals():
    exec(open(os.path.join(_BURASI, 'build_splits.py'), encoding='utf-8').read())
import lime.lime_text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

KS = [0.05, 0.10, 0.20, 0.50]
REC = pd.read_csv(os.path.join(PAKET, 'sonuclar', '03_dokuman_duzeyi', 'klasik_xai_102_belge.csv'))


def skor_sozlugu(kelimeler, skorlar):
    d = {}
    for w, s in zip(kelimeler, skorlar):
        w = str(w).strip()
        if not w:
            continue
        d[w] = d.get(w, 0.0) + float(s)
    return d


def hizala(metin, d):
    ws = metin.split()
    return ws, np.asarray([float(d.get(w, 0.0)) for w in ws])


def kota(n, oran):
    return max(1, int(round(oran * n)))


def metinler(kelimeler, secilen):
    sec = set(int(j) for j in secilen)
    kalan = ' '.join(w for j, w in enumerate(kelimeler) if j not in sec)
    yalniz = ' '.join(w for j, w in enumerate(kelimeler) if j in sec)
    return (kalan if kalan.strip() else 'bos'), (yalniz if yalniz.strip() else 'bos')


def aopc(pred, kelimeler, sira, c, p0, adet):
    """Mean probability loss over the ratios; adet[i] positions are taken from the ranking."""
    girdi = []
    for m in adet:
        a, b = metinler(kelimeler, sira[:m]); girdi += [a, b]
    P = pred(girdi)
    comp = [p0 - P[2 * i][c] for i in range(len(adet))]
    suff = [p0 - P[2 * i + 1][c] for i in range(len(adet))]
    return float(np.mean(comp)), float(np.mean(suff))


out = []
for name, part, model in [('TTC-3600', 'S2', 'LinSVC'), ('TTC-4900', 'S2', 'LinSVC'), ('TRT-11', 'S1', 'LogReg')]:
    S = SP[name]
    clf = (CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=5000, random_state=42), method='sigmoid', cv=3)
           if model == 'LinSVC' else LogisticRegression(max_iter=5000, C=1.0, random_state=42))
    pipe = Pipeline([('tfv', TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True, min_df=2)),
                     ('clf', clf)]).fit(S[part + '_tr'], S['y_tr'])
    pred = lambda m, _p=pipe: np.asarray(_p.predict_proba(list(np.atleast_1d(m))))
    # Two explainers with the same seed draw the same perturbation samples for each document.
    lime10 = lime.lime_text.LimeTextExplainer(class_names=S['labels'], random_state=42)
    limetum = lime.lime_text.LimeTextExplainer(class_names=S['labels'], random_state=42)
    rng = np.random.default_rng(42)
    sub = REC[REC.dataset == name].sort_values('ornek_no')
    for r in sub.itertuples():
        metin = ' '.join(S[part + '_te'][int(r.test_idx)].split()[:256])
        p_full = pred([metin])[0]; c = int(np.argmax(p_full)); p0 = float(p_full[c])
        ws = metin.split(); n = len(ws)
        k = [kota(n, o) for o in KS]
        res = dict(dataset=name, test_idx=int(r.test_idx), ornek_no=int(r.ornek_no), girdi=part, sinif=c,
                   kelime=n, k5=k[0], k10=k[1], k20=k[2], k50=k[3])
        e = lime10.explain_instance(metin, pred, num_features=10, labels=[c], num_samples=1500)
        _, sc = hizala(metin, skor_sozlugu(*zip(*e.as_list(label=c))))
        sira10 = np.argsort(-sc)
        npos = int((sc > 0).sum())
        res['puanli_konum'] = int((sc != 0).sum()); res['pozitif_konum'] = npos
        res['LIME10_C'], res['LIME10_S'] = aopc(pred, ws, sira10, c, p0, k)
        e = limetum.explain_instance(metin, pred, num_features=len(set(ws)) + 5, labels=[c], num_samples=1500)
        _, sct = hizala(metin, skor_sozlugu(*zip(*e.as_list(label=c))))
        res['tum_puanli_konum'] = int((sct != 0).sum())
        res['LIMEtum_C'], res['LIMEtum_S'] = aopc(pred, ws, np.argsort(-sct), c, p0, k)
        ks = [min(m, max(npos, 1)) for m in k]
        res['LIME10s_C'], res['LIME10s_S'] = aopc(pred, ws, sira10, c, p0, ks)
        rc, rs, rcs, rss = [], [], [], []
        for _ in range(10):
            perm = rng.permutation(n)
            a, b = aopc(pred, ws, perm, c, p0, k); rc.append(a); rs.append(b)
            a, b = aopc(pred, ws, perm, c, p0, ks); rcs.append(a); rss.append(b)
        res['random_C'], res['random_S'] = float(np.mean(rc)), float(np.mean(rs))
        res['randoms_C'], res['randoms_S'] = float(np.mean(rcs)), float(np.mean(rss))
        out.append(res)
    print(name, 'done', flush=True)
A = pd.DataFrame(out)
A.to_csv(os.path.join(CIKTI, 'klasik_102_lime_duyarlilik.csv'), index=False)


def ci(v, B=20000, seed=42):
    """Percentile bootstrap interval of the mean over documents."""
    rs = np.random.default_rng(seed); v = np.asarray(v)
    m = v[rs.integers(0, len(v), (B, len(v)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


ozet, kota_asimi = [], []
for name, g in A.groupby('dataset', sort=False):
    for ad, c, s_, rc, rs_ in (('LIME10', 'LIME10_C', 'LIME10_S', 'random_C', 'random_S'),
                               ('LIMEtum', 'LIMEtum_C', 'LIMEtum_S', 'random_C', 'random_S'),
                               ('LIME10s', 'LIME10s_C', 'LIME10s_S', 'randoms_C', 'randoms_S')):
        kz = g[c] - g[rc]; lo, hi = ci(kz)
        ozet.append(dict(dataset=name, yontem=ad, n=len(g), AOPC_C=g[c].mean(), rastgele_C=g[rc].mean(), kazanc=kz.mean(),
                         kazanc_lo=lo, kazanc_hi=hi, kazanc_pozitif_dokuman=int((kz > 0).sum()), AOPC_S=g[s_].mean(),
                         rastgele_S=g[rs_].mean(), S_rastgeleden_dusuk_dokuman=int((g[s_] < g[rs_]).sum())))
    for o in (5, 10, 20, 50):
        kota_asimi.append(dict(dataset=name, oran=o, n=len(g),
                               kota_pozitif_konumu_asan_dokuman=int((g['k%d' % o] > g.pozitif_konum).sum()),
                               ortanca_kota=float(g['k%d' % o].median()), ortanca_pozitif_konum=float(g.pozitif_konum.median())))
pd.DataFrame(ozet).round(6).to_csv(os.path.join(CIKTI, 'klasik_102_lime_duyarlilik_ozet.csv'), index=False)
pd.DataFrame(kota_asimi).to_csv(os.path.join(CIKTI, 'klasik_102_lime_kota_asimi.csv'), index=False)
print(pd.DataFrame(ozet).round(4).to_string(index=False))
print(pd.DataFrame(kota_asimi).to_string(index=False))

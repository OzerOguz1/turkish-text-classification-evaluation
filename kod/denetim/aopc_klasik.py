"""Training-matched classical explanations on the 102 non-overlapping documents:
LIME and SHAP recomputed with the notebook's settings, AOPC-C and AOPC-S, ten random rankings."""
import sys, numpy as np, pandas as pd
import os
_BURASI = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
PAKET = os.path.abspath(os.path.join(_BURASI, '..', '..'))
VERI = os.path.join(PAKET, 'veri')
CIKTI = os.path.join(os.getcwd(), 'yeniden_uretim')
os.makedirs(CIKTI, exist_ok=True)
if 'SP' not in globals():
    exec(open(os.path.join(_BURASI, 'build_splits.py'), encoding='utf-8').read())
import lime.lime_text, shap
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
    return ws, [float(d.get(w, 0.0)) for w in ws]


def bol(kelimeler, sira, oran):
    k = max(1, int(round(oran * len(kelimeler))))
    sec = set(sira[:k].tolist())
    kalan = ' '.join(w for j, w in enumerate(kelimeler) if j not in sec)
    yalniz = ' '.join(w for j, w in enumerate(kelimeler) if j in sec)
    return (kalan if kalan.strip() else 'bos'), (yalniz if yalniz.strip() else 'bos')


def aopc(pred, kelimeler, sira, c, p0):
    girdi = []
    for r in KS:
        a, b = bol(kelimeler, sira, r); girdi += [a, b]
    P = pred(girdi)
    comp = [p0 - P[2 * i][c] for i in range(len(KS))]
    suff = [p0 - P[2 * i + 1][c] for i in range(len(KS))]
    return float(np.mean(comp)), float(np.mean(suff))


out = []
for name, part, model in [('TTC-3600', 'S2', 'LinSVC'), ('TTC-4900', 'S2', 'LinSVC'), ('TRT-11', 'S1', 'LogReg')]:
    S = SP[name]
    clf = (CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=5000, random_state=42), method='sigmoid', cv=3)
           if model == 'LinSVC' else LogisticRegression(max_iter=5000, C=1.0, random_state=42))
    pipe = Pipeline([('tfv', TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True, min_df=2)),
                     ('clf', clf)]).fit(S[part + '_tr'], S['y_tr'])
    pred = lambda m, _p=pipe: np.asarray(_p.predict_proba(list(np.atleast_1d(m))))
    lime_exp = lime.lime_text.LimeTextExplainer(class_names=S['labels'], random_state=42)
    shap_exp = shap.Explainer(pred, shap.maskers.Text(r"\W+"), output_names=S['labels'])
    rng = np.random.default_rng(42)
    sub = REC[REC.dataset == name].sort_values('ornek_no')
    for r in sub.itertuples():
        metin = ' '.join(S[part + '_te'][int(r.test_idx)].split()[:256])
        p_full = pred([metin])[0]; c = int(np.argmax(p_full)); p0 = float(p_full[c])
        res = dict(dataset=name, test_idx=int(r.test_idx), ornek_no=int(r.ornek_no), girdi=part, sinif=c,
                   dogru=bool(c == int(S['y_te'][int(r.test_idx)])))
        e = lime_exp.explain_instance(metin, pred, num_features=10, labels=[c], num_samples=1500)
        ws, sc = hizala(metin, skor_sozlugu(*zip(*e.as_list(label=c))))
        res['LIME_C'], res['LIME_S'] = aopc(pred, ws, np.argsort(-np.asarray(sc)), c, p0)
        sv = shap_exp(np.array([metin]), max_evals=800, batch_size=256, silent=True)
        vals = np.asarray(sv.values[0]); toks = [str(t) for t in np.asarray(sv.data[0])]
        v = vals[:, c] if vals.ndim == 2 else vals
        ws, sc = hizala(metin, skor_sozlugu(toks, v))
        res['SHAP_C'], res['SHAP_S'] = aopc(pred, ws, np.argsort(-np.asarray(sc)), c, p0)
        rc, rs = [], []
        for _ in range(10):
            a, b = aopc(pred, ws, rng.permutation(len(ws)), c, p0); rc.append(a); rs.append(b)
        res['random_C'], res['random_S'] = float(np.mean(rc)), float(np.mean(rs))
        res['kayit_LIME_C'], res['kayit_SHAP_C'], res['kayit_random_C'] = float(r.LIME), float(r.SHAP), float(r.random)
        out.append(res)
    print(name, 'done')
A = pd.DataFrame(out)
A.to_csv(os.path.join(CIKTI, 'klasik_102_aopc_c_s.csv'), index=False)
for name, g in A.groupby('dataset', sort=False):
    print(name, len(g),
          'LIME C new/rec %.4f/%.4f r=%.3f' % (g.LIME_C.mean(), g.kayit_LIME_C.mean(), np.corrcoef(g.LIME_C, g.kayit_LIME_C)[0, 1]),
          'SHAP C new/rec %.4f/%.4f r=%.3f' % (g.SHAP_C.mean(), g.kayit_SHAP_C.mean(), np.corrcoef(g.SHAP_C, g.kayit_SHAP_C)[0, 1]),
          'rand C new/rec %.4f/%.4f' % (g.random_C.mean(), g.kayit_random_C.mean()),
          '| S: LIME %.4f SHAP %.4f rand %.4f' % (g.LIME_S.mean(), g.SHAP_S.mean(), g.random_S.mean()))

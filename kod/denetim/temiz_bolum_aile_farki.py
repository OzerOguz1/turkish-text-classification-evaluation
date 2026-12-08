"""Eşleşmeleri çıkarılmış bölümlerde aile farkı ve açıklama dokümanlarının konum sayısı.

1) Makale Bölüm 7.3: eşleşen dokümanları çıkarılmış eğitim ve doğrulama bölümleriyle eğitilen BERTurk
   (kayıtlı tahminler: sonuclar/05_ek_deneyler/preds_BERTurk_*_S1temiz_seed42.npy) ile aynı bölümlerle
   eğitilen geleneksel temsilci arasındaki makro-F1 ve doğruluk farkı (eşleştirilmiş bootstrap, McNemar).
2) Makale Bölüm 2.5: 102 açıklama dokümanında ilk 256 kelimenin özel token'larla birlikte tuttuğu konum sayısı.
   Tokenizer dosyalarının yolu komut satırından verilir:
       python temiz_bolum_aile_farki.py <BERTurk tokenizer.json> <XLM-RoBERTa tokenizer.json>
   Yol verilmezse yalnızca birinci hesap yapılır.

Komut kod/denetim klasöründe çalıştırılmalıdır. Çıktılar yeniden_uretim/ altına yazılır.
"""
import os, sys, numpy as np, pandas as pd
_BURASI = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
PAKET = os.path.abspath(os.path.join(_BURASI, '..', '..'))
EK = os.path.join(PAKET, 'sonuclar', '05_ek_deneyler')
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


def mcnemar(y, a, b):
    n01 = int(np.sum((a == y) & (b != y))); n10 = int(np.sum((a != y) & (b == y)))
    return n01, n10, (1.0 if n01 + n10 == 0 else float(chi2.sf((abs(n01 - n10) - 1) ** 2 / (n01 + n10), 1)))


def ga(y, a, b, n=2000, seed=42):
    rng = np.random.default_rng(seed); gr = [np.where(y == k)[0] for k in np.unique(y)]; d = []
    for _ in range(n):
        ix = np.concatenate([rng.choice(g, len(g), replace=True) for g in gr])
        d.append(f1_score(y[ix], a[ix], average='macro') - f1_score(y[ix], b[ix], average='macro'))
    return np.percentile(d, [2.5, 97.5])


# ---- 1) Eşleşmeleri çıkarılmış bölümlerde aile farkı
KAYIT = pd.read_csv(os.path.join(EK, 'D_klasik_temiz_egitim.csv')).set_index('dataset')
KAYITB = pd.read_csv(os.path.join(EK, 'D_berturk_temiz_egitim.csv')).set_index('dataset')
out = []
for ad, var, mdl in [('TTC-4900', 'S2', 'LinSVC'), ('TRT-11', 'S1', 'LogReg')]:
    S = SP[ad]; ntr = len(S['y_tr'])
    be, ya = ortusme_bul(S['S1_te'], list(S['S1_tr']) + list(S['S1_va']))
    cik = set(i for b, y in zip(be, ya) for i in b + y)
    tr_k = np.array([i for i in range(ntr) if i not in cik])
    keep = np.array([not b and not y for b, y in zip(be, ya)])
    yte = np.asarray(S['y_te'])
    clf = LinearSVC(C=1.0, max_iter=2000, random_state=42) if mdl == 'LinSVC' else LogisticRegression(max_iter=2000, C=1.0, random_state=42)
    kl = Pipeline([('t', TfidfVectorizer(**TFIDF_KW)), ('c', clf)]).fit([S[var + '_tr'][i] for i in tr_k], S['y_tr'][tr_k]).predict(S[var + '_te'])
    bt = np.load(os.path.join(EK, 'preds_BERTurk_%s_S1temiz_seed42.npy' % ad.replace('-', '')))
    # kayıtlı puanlarla denetim
    assert abs(f1_score(yte, kl, average='macro') - KAYIT.loc[ad, 'temiz_egitim_test_f1']) < 5e-4, ad
    assert abs(f1_score(yte, bt, average='macro') - KAYITB.loc[ad, 'temiz_egitim_test_f1']) < 5e-4, ad
    for etiket, m in [('tam test', np.ones(len(yte), bool)), ('eşleşmesiz test', keep)]:
        y, a, b = yte[m], bt[m], kl[m]
        lo, hi = ga(y, a, b); n01, n10, p = mcnemar(y, a, b); N = len(y)
        dacc = (n01 - n10) / N; h = 1.96 * np.sqrt(n01 + n10) / N
        out.append(dict(dataset=ad, test=etiket, n=N, geleneksel=f'{mdl}[{var}]',
                        berturk_temiz_f1=f1_score(y, a, average='macro'), geleneksel_temiz_f1=f1_score(y, b, average='macro'),
                        f1_fark=f1_score(y, a, average='macro') - f1_score(y, b, average='macro'), f1_ga_alt=lo, f1_ga_ust=hi,
                        yalniz_berturk_dogru=n01, yalniz_geleneksel_dogru=n10,
                        dogruluk_fark=dacc, dogruluk_ga_alt=dacc - h, dogruluk_ga_ust=dacc + h, mcnemar_p=p))
R = pd.DataFrame(out); R.to_csv(os.path.join(CIKTI, 'temiz_bolum_aile_farki.csv'), index=False)
print(R.round(4).T.to_string())

# ---- 2) Açıklama dokümanlarında konum sayısı
if len(sys.argv) >= 3:
    from tokenizers import Tokenizer
    TOK = {'bert': Tokenizer.from_file(sys.argv[1]), 'xlmr': Tokenizer.from_file(sys.argv[2])}
    for t in TOK.values():
        t.no_truncation(); t.no_padding()
    hangi = {'TTC-3600': 'xlmr', 'TTC-4900': 'bert', 'TRT-11': 'bert'}
    B = pd.read_csv(os.path.join(EK, 'B_transformer_102_belge.csv')); rows = []
    for r in B.itertuples():
        kel = SP[r.dataset]['S1_te'][r.test_idx].split()[:256]
        assert len(kel) == r.sozcuk
        rows.append(dict(dataset=r.dataset, test_idx=r.test_idx, kelime=len(kel),
                         konum=len(TOK[hangi[r.dataset]].encode(' '.join(kel), add_special_tokens=True).ids)))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(CIKTI, 'aciklama_102_token_sayisi.csv'), index=False)
    print('512 konumu aşan doküman:', int((T.konum > 512).sum()), '| en çok konum:', int(T.konum.max()))

"""Rebuild the notebook's splits (seed 42) and S1/S2 texts for all three collections.
Loads from cache when present. Defines SP, temel_temizlik, snowball_stem, _md5_idx, _md5_txt."""
import os, re, zipfile, pickle, hashlib
import numpy as np, pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import snowballstemmer
import os
_BURASI = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
PAKET = os.path.abspath(os.path.join(_BURASI, '..', '..'))
VERI = os.path.join(PAKET, 'veri')
CIKTI = os.path.join(os.getcwd(), 'yeniden_uretim')
os.makedirs(CIKTI, exist_ok=True)

exec(open(os.path.join(_BURASI, 'prep_cells.py'), encoding='utf-8').read())
SEED = 42
CACHE = os.path.join(os.environ.get('ONBELLEK_KLASORU', '.'), '.cache')
os.makedirs(CACHE, exist_ok=True)
CPATH = os.path.join(CACHE, 'SP_splits.pkl')


def _md5_idx(arr):
    return hashlib.md5(np.asarray(arr, dtype=np.int64).tobytes()).hexdigest()[:12]


def _md5_txt(lst):
    h = hashlib.md5()
    for t in lst:
        h.update(str(t).encode('utf-8')); h.update(b'\x00')
    return h.hexdigest()[:12]


def _load_raw():
    tmp = os.path.join(os.environ.get('TMPDIR', '/tmp'), 'ttc3600')
    os.makedirs(tmp, exist_ok=True)
    with zipfile.ZipFile(os.path.join(VERI, 'TTC-3600.zip')) as z:
        z.extractall(tmp)
    root = tmp
    for dp, dn, fn in os.walk(tmp):
        if os.path.basename(dp) == 'TTC-3600':
            root = dp; break
    rows = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        txts = [f for f in filenames if f.endswith('.txt')]
        if not txts:
            continue
        kat = os.path.basename(dirpath.rstrip('/'))
        for d in sorted(txts):
            with open(os.path.join(dirpath, d), 'r', encoding='utf-8', errors='ignore') as f:
                rows.append({'text': f.read(), 'label': kat})
    d36 = pd.DataFrame(rows)
    d49 = pd.read_csv(os.path.join(VERI, 'TTC-4900_7allV03-2.csv'))
    if 'category' in d49.columns and 'label' not in d49.columns:
        d49 = d49.rename(columns={'category': 'label'})
    d49 = d49[['text', 'label']].dropna().reset_index(drop=True)
    d11 = pd.read_excel(os.path.join(VERI, 'TRT-11_trt_11_category.xlsx'))
    d11 = d11.rename(columns={'context': 'text', 'category': 'label'})[['text', 'label']].dropna().reset_index(drop=True)
    return {'TTC-3600': d36, 'TTC-4900': d49, 'TRT-11': d11}


def build():
    SP = {}
    for name, df in _load_raw().items():
        le = LabelEncoder(); df = df.copy(); df['label_id'] = le.fit_transform(df['label'])
        dc = df[df['text'].astype(str).str.strip().str.len() > 5].reset_index(drop=True)
        ia = np.arange(len(dc)); ya = dc['label_id'].values
        itv, ite = train_test_split(ia, test_size=0.20, stratify=ya, random_state=SEED)
        itr, iva = train_test_split(itv, test_size=0.125, stratify=ya[itv], random_state=SEED)
        S = {'labels': list(le.classes_), 'idx_tr': itr, 'idx_va': iva, 'idx_te': ite,
             'y_tr': ya[itr], 'y_va': ya[iva], 'y_te': ya[ite]}
        for part, ix in [('tr', itr), ('va', iva), ('te', ite)]:
            s1 = [temel_temizlik(t) for t in dc.loc[ix, 'text'].astype(str).values]
            S['S1_' + part] = s1
            S['S2_' + part] = [snowball_stem(t) for t in s1]
        S['fp'] = dict(idx_tr=_md5_idx(itr), idx_va=_md5_idx(iva), idx_te=_md5_idx(ite),
                       y_te=_md5_idx(S['y_te']), S1_te=_md5_txt(S['S1_te']), S2_te=_md5_txt(S['S2_te']))
        SP[name] = S
    pickle.dump(SP, open(CPATH, 'wb'))
    return SP


SP = pickle.load(open(CPATH, 'rb')) if os.path.exists(CPATH) else build()
REF = pd.read_csv(os.path.join(VERI, 'split_fingerprint.csv')).set_index('Dataset')
for name, S in SP.items():
    r = REF.loc[name]
    ok = (S['fp']['idx_tr'] == r['idx_tr'] and S['fp']['idx_va'] == r['idx_va'] and S['fp']['idx_te'] == r['idx_te']
          and S['fp']['y_te'] == r['y_te'] and S['fp']['S1_te'] == r['txt_te_S1-Temel'] and S['fp']['S2_te'] == r['txt_te_S2-Snowball'])
    print(name, 'fingerprints match' if ok else 'MISMATCH', S['fp'])

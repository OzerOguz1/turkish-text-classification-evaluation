"""Exact and near duplicates between training and validation parts (S1 texts),
and duplicate groups with conflicting labels inside the training part."""
from collections import defaultdict, Counter
import numpy as np, pandas as pd
import os
_BURASI = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
PAKET = os.path.abspath(os.path.join(_BURASI, '..', '..'))
VERI = os.path.join(PAKET, 'veri')
CIKTI = os.path.join(os.getcwd(), 'yeniden_uretim')
os.makedirs(CIKTI, exist_ok=True)
if 'SP' not in globals():
    exec(open(os.path.join(_BURASI, 'build_splits.py'), encoding='utf-8').read())


def shingles(toks, n=5):
    return {' '.join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def audit(S, thr=0.85, df_cap=300):
    tr, va = S['S1_tr'], S['S1_va']
    ytr, yva = S['y_tr'], S['y_va']
    # exact
    pos = defaultdict(list)
    for i, t in enumerate(tr):
        if t.strip():
            pos[t].append(i)
    ex_partner = {}
    for j, t in enumerate(va):
        if t.strip() and t in pos:
            ex_partner[j] = pos[t]
    ex_conf = sum(1 for j, ps in ex_partner.items() if all(ytr[p] != yva[j] for p in ps))
    # near (5-gram Jaccard) for validation documents without an exact partner
    sh_tr = [shingles(t.split()) for t in tr]
    inv = defaultdict(list)
    for i, s in enumerate(sh_tr):
        for g in s:
            inv[g].append(i)
    near_partner = {}
    for j, t in enumerate(va):
        if j in ex_partner:
            continue
        A = shingles(t.split())
        if not A:
            continue
        cnt = Counter()
        for g in A:
            post = inv.get(g)
            if post and len(post) <= df_cap:
                cnt.update(post)
        hits = []
        for i, inter in cnt.items():
            B = sh_tr[i]
            if not (thr * len(A) <= len(B) <= len(A) / thr):
                continue
            jac = inter / (len(A) + len(B) - inter)
            if jac >= thr:
                hits.append(i)
        if hits:
            near_partner[j] = hits
    near_conf = sum(1 for j, ps in near_partner.items() if all(ytr[p] != yva[j] for p in ps))
    # duplicate groups inside training
    groups = [ps for t, ps in pos.items() if len(ps) > 1]
    conf_groups = [ps for ps in groups if len({int(ytr[p]) for p in ps}) > 1]
    return dict(n_egitim=len(tr), n_dogrulama=len(va),
                dogrulama_birebir=len(ex_partner), dogrulama_birebir_etiket_cakisan=ex_conf,
                dogrulama_yakin=len(near_partner), dogrulama_yakin_etiket_cakisan=near_conf,
                egitim_tekrar_grubu=len(groups), egitim_tekrar_belgesi=sum(len(g) for g in groups),
                egitim_cakisan_grup=len(conf_groups), egitim_cakisan_belge=sum(len(g) for g in conf_groups))


rows = []
for name in ['TTC-3600', 'TTC-4900', 'TRT-11']:
    r = audit(SP[name]); r = {'veri_seti': name, **r}; rows.append(r)
    print(r)
D = pd.DataFrame(rows)
D.to_csv(os.path.join(CIKTI, 'egitim_dogrulama_ortusme.csv'), index=False)
print(D.to_string(index=False))

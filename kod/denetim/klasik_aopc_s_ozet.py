"""Geleneksel açıklama modellerinde AOPC-S özetleri (makale Tablo 18, geleneksel aile).

aopc_klasik.py betiğinin doküman düzeyindeki çıktısını (klasik_102_aopc_c_s.csv) veri setine göre özetler.
Ortalamaların %95 aralıkları 2.000, rastgele sıralamaya göre kazançlarınki 20.000 bootstrap tekrarına dayanır.
Yöntem ile rastgele referans ve LIME ile SHAP arasındaki farklar iki yönlü Wilcoxon işaretli sıralar testiyle sınanır.

Kullanım: python klasik_aopc_s_ozet.py [klasik_102_aopc_c_s.csv yolu]
Yol verilmezse sonuclar/04_ortusme_ve_etiket_denetimleri/klasik_102_aopc_c_s.csv okunur.
"""
import os, sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
_BURASI = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
PAKET = os.path.abspath(os.path.join(_BURASI, '..', '..'))
CIKTI = os.path.join(os.getcwd(), 'yeniden_uretim')
os.makedirs(CIKTI, exist_ok=True)
yol = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PAKET, 'sonuclar', '04_ortusme_ve_etiket_denetimleri', 'klasik_102_aopc_c_s.csv')
A = pd.read_csv(yol)


def ci(x, n, seed=42):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return np.percentile(m, [2.5, 97.5])


rows = []
for ds, g in A.groupby('dataset', sort=False):
    r = {'dataset': ds, 'n': len(g)}
    for k in ['LIME_S', 'SHAP_S', 'random_S']:
        lo, hi = ci(g[k], 2000); r[k] = g[k].mean(); r[k + '_lo'] = lo; r[k + '_hi'] = hi
    for m in ['LIME', 'SHAP']:
        d = g['random_S'] - g[m + '_S']; lo, hi = ci(d, 20000)
        r[m + '_Skazanc'] = d.mean(); r[m + '_Skazanc_lo'] = lo; r[m + '_Skazanc_hi'] = hi
        r[m + '_S_lt_random'] = int((g[m + '_S'] < g['random_S']).sum())
        r[m + '_p'] = wilcoxon(g[m + '_S'], g['random_S']).pvalue
        r[m + '_C_absfark_ort'] = np.mean(np.abs(g[m + '_C'] - g['kayit_' + m + '_C']))
        r[m + '_C_fark_ort'] = g[m + '_C'].mean() - g['kayit_' + m + '_C'].mean()
    r['p_LIME_vs_SHAP_S'] = wilcoxon(g['LIME_S'], g['SHAP_S']).pvalue
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(os.path.join(CIKTI, 'klasik_102_aopc_s_ozet.csv'), index=False)
print(R.T.round(4).to_string())

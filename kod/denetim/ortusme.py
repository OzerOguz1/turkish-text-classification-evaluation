from collections import defaultdict, Counter
import math
import numpy as np


def _shingle(t, n=5):
    w = t.split()
    return frozenset(hash(" ".join(w[i:i + n])) for i in range(len(w) - n + 1))


def ortusme_bul(sorgu, havuz, esik=0.85, n=5):
    """Birebir ve yakın eşleşmeler (5 sözcüklük dizilerin Jaccard benzerliği ≥ esik).
    Boş metin eşleşme sayılmaz. Beş sözcükten kısa metinlerde yalnız birebir eşleşme aranır.
    Ön ek süzgeci ve uzunluk sınırıyla aday çiftler bulunur, Jaccard tam kümelerle doğrulanır
    (yaklaşıklık yoktur). Dönüş: her sorgu belgesi için (birebir eşler, yakın eşler) listeleri."""
    poz = defaultdict(list)
    for i, t in enumerate(havuz):
        if t.strip():
            poz[t].append(i)
    birebir = [poz.get(t, []) if t.strip() else [] for t in sorgu]
    A = [_shingle(t, n) for t in sorgu]
    B = [_shingle(t, n) for t in havuz]
    sik = Counter()
    for s in B:
        sik.update(s)
    for s in A:
        sik.update(s)
    sira = lambda s: sorted(s, key=lambda g: (sik[g], g))
    dizin = defaultdict(list)
    for i, s in enumerate(B):
        if s:
            o = sira(s)
            for g in o[:len(o) - math.ceil(esik * len(o)) + 1]:
                dizin[g].append(i)
    yakin = []
    for j, s in enumerate(A):
        if not s:
            yakin.append([]); continue
        o = sira(s); aday = set()
        for g in o[:len(o) - math.ceil(esik * len(o)) + 1]:
            aday.update(dizin.get(g, ()))
        bulunan = []
        for i in aday:
            b = B[i]
            if esik * len(s) <= len(b) <= len(s) / esik:
                k = len(s & b)
                if k / (len(s) + len(b) - k) >= esik:
                    bulunan.append(i)
        yakin.append(sorted(set(bulunan) - set(birebir[j])))
    return birebir, yakin

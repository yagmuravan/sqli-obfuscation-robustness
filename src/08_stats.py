"""Birincil analiz: tohum bazlı eşleştirilmiş farklar üzerinde kesin iki yönlü Wilcoxon, Holm(3),
Hodges–Lehmann medyanı + Walsh güven aralığı ve sıra-biserial etki büyüklüğü.

Girdi: her klasik model için 10 tohumluk d(m,s) = dF1_klasik - dF1_CodeBERT dizisi.
Kullanım: python 08_stats.py            (sentetik veriyle kendi kendine sınama)
          from stats08 import analiz     (gerçek veriyle: analiz({"LR": d_lr, "SVM": d_svm, "RF": d_rf}))
"""
import itertools
import numpy as np
from scipy.stats import rankdata


def wilcoxon_kesin(d):
    """Sıfırlar atılır; ortalama sıra; 2^n işaret çevirmesinin tam sayımı. Dönüş: W+, W-, W=min, p (iki yönlü)."""
    d = np.asarray([x for x in d if x != 0.0], float)
    n = len(d)
    if n == 0:
        return 0.0, 0.0, 0.0, 1.0
    r = rankdata(np.abs(d))
    wp = r[d > 0].sum()
    wm = r[d < 0].sum()
    w = min(wp, wm)
    sayi = 0
    for isaret in itertools.product((0, 1), repeat=n):
        s = np.dot(isaret, r)
        if min(s, r.sum() - s) <= w + 1e-9:
            sayi += 1
    return wp, wm, w, sayi / 2 ** n


def holm(pler, alfa=0.05):
    """Holm adım-aşağı. Dönüş: ayarlı p değerleri ve ret kararları (giriş sırasıyla)."""
    m = len(pler)
    sira = np.argsort(pler)
    ayarli = np.empty(m)
    ret = np.zeros(m, bool)
    onceki = 0.0
    durdu = False
    for k, i in enumerate(sira):
        a = min(1.0, (m - k) * pler[i])
        onceki = max(onceki, a)
        ayarli[i] = onceki
        if not durdu and pler[i] <= alfa / (m - k):
            ret[i] = True
        else:
            durdu = True
    return ayarli, ret


def hl_ci(d, alt, ust):
    """Hodges–Lehmann medyanı (Walsh ortalamalarının medyanı) ve Walsh ortalamalarının alt..ust. sıra istatistikleriyle GA."""
    d = np.asarray(d, float)
    walsh = np.sort([(d[i] + d[j]) / 2 for i in range(len(d)) for j in range(i, len(d))])
    return float(np.median(walsh)), float(walsh[alt - 1]), float(walsh[ust - 1])


def analiz(farklar, alfa=0.05):
    """farklar: {model: 10 tohumluk d dizisi}. n=10 için GA: 9.–47. (%95,1) ve 5.–51. (%98,6, Holm'un son eşiği ile uyumlu)."""
    ad = list(farklar)
    sonuc = {}
    pler = []
    for a in ad:
        wp, wm, w, p = wilcoxon_kesin(farklar[a])
        n = len([x for x in farklar[a] if x != 0.0])
        sonuc[a] = dict(W_plus=wp, W_minus=wm, W=w, p=p, n_sifirsiz=n,
                        r_rb=(wp - wm) / (n * (n + 1) / 2) if n else 0.0)
        pler.append(p)
    ayar, ret = holm(np.array(pler), alfa)
    for k, a in enumerate(ad):
        hl, lo, hi = hl_ci(farklar[a], 9, 47)
        _, lo2, hi2 = hl_ci(farklar[a], 5, 51)
        sonuc[a].update(p_holm=float(ayar[k]), ret=bool(ret[k]), HL=hl, GA95=(lo, hi), GA986=(lo2, hi2))
    return sonuc


def _sinama():
    # 1) Bilinen eşikler: n=10, hepsi aynı işaret -> W=0, p=2/1024
    assert abs(wilcoxon_kesin(np.arange(1, 11) * 1.0)[3] - 2 / 1024) < 1e-12
    # 2) Holm eşikleri W<=4 / <=5 / <=8 (n=10) — Bölüm 3.8, Tablo 10
    ts = {}
    for w in (4, 5, 8, 9):
        # W değeri w olan en küçük örnek: sıra 1..10 içinde pozitif sıra toplamı = w
        ds = [1.0 if k in _alt(w) else -1.0 for k in range(1, 11)]
        # sıralar = |d| ; farklı büyüklükler kullan
        d = np.array([k * (1 if k in _alt(w) else -1) for k in range(1, 11)], float)
        ts[w] = wilcoxon_kesin(d)[3]
    assert ts[4] <= 0.0167 and ts[5] <= 0.025 and ts[8] <= 0.05 and ts[9] > 0.05, ts
    # 3) scipy ile çapraz kontrol (kesin, bağsız)
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(0)
    d = rng.normal(0.3, 1, 10)
    assert abs(wilcoxon_kesin(d)[3] - wilcoxon(d, method="exact").pvalue) < 1e-9
    # 4) HL: simetrik dizide medyan = merkez
    assert abs(hl_ci(np.arange(-5, 6.0), 9, 47)[0]) < 1e-12
    # 5) Holm monotonluğu
    a, r = holm(np.array([0.01, 0.04, 0.03]))
    assert list(np.round(a, 4)) == [0.03, 0.06, 0.06] and list(r) == [True, False, False]
    print("08_stats sınamaları geçti")


def _alt(w):
    """Toplamı w olan {1..10} altkümesi (en küçük elemanlı greedy)."""
    s, k = [], 10
    while w > 0 and k > 0:
        if k <= w:
            s.append(k); w -= k
        k -= 1
    return set(s)


if __name__ == "__main__":
    _sinama()

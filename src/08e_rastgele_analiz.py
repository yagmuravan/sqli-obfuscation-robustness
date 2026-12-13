"""08e - Rastgele bölme duyarlılık analizi (A3 Bölüm 3.8, keşfedici): norm ve raw ayarı, 10 tohum.
Aynı test (kesin Wilcoxon, Holm(3)); d(m,s) = dF1_klasik(m,s) - dF1_CodeBERT(s).
Çıktı: results/h1_istatistik_random.csv, results/rastgele_ozet.csv"""
import glob, importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sp = importlib.util.spec_from_file_location("stats08", ROOT / "src/08_stats.py")
S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S)
kl = pd.read_csv(ROOT / "results/klasik_sonuclar_random.csv")
cb = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "results/codebert_random/seed*_*.csv")))])
assert len(cb) == 140 and cb.seed.nunique() == 10 and set(cb.ayar) == {"norm", "raw"}
cb.to_csv(ROOT / "results/codebert_random_birlesik.csv", index=False)
rows, ozet = [], []
for ayar, kosullar in (("norm", ("KB", "K2", "K3")), ("raw", ("KB", "K1", "K2", "K3", "K4", "K5"))):
    for kosul in kosullar:
        fark = {}
        for m in ("LR", "SVM", "RF"):
            a = kl[(kl.ayar == ayar) & (kl.model == m) & (kl.kosul == kosul)].set_index("seed").delta.sort_index()
            c = cb[(cb.ayar == ayar) & (cb.kosul == kosul)].set_index("seed").delta.sort_index()
            fark[m] = (a - c).to_numpy()
            ozet.append(dict(ayar=ayar, kosul=kosul, model=m, dF1_ort=a.mean(), dF1_sd=a.std()))
        ozet.append(dict(ayar=ayar, kosul=kosul, model="CodeBERT", dF1_ort=c.mean(), dF1_sd=c.std()))
        for m, r in S.analiz(fark).items():
            rows.append(dict(ayar=ayar, kosul=kosul, model=m, W_plus=r["W_plus"], W_minus=r["W_minus"], p=r["p"], p_holm=r["p_holm"],
                             ret=r["ret"], HL=r["HL"], GA95_alt=r["GA95"][0], GA95_ust=r["GA95"][1], r_rb=r["r_rb"],
                             ort_d=float(np.mean(fark[m])), n_pozitif=int((fark[m] > 0).sum())))
R = pd.DataFrame(rows); R.to_csv(ROOT / "results/h1_istatistik_random.csv", index=False)
O = pd.DataFrame(ozet); O.to_csv(ROOT / "results/rastgele_ozet.csv", index=False)
pd.set_option("display.width", 200)
for ayar in ("norm", "raw"):
    print(f"Temiz test ({ayar}, rastgele bölme)")
    t = kl[(kl.ayar == ayar) & (kl.kosul == "temiz")].groupby("model")[["f1", "duyarlilik", "yanlis_alarm"]].mean()
    t.loc["CodeBERT"] = cb[(cb.ayar == ayar) & (cb.kosul == "temiz")][["f1", "duyarlilik", "yanlis_alarm"]].mean()
    print(t.round(4))
print("\nΔF1 özet"); print(O.round(4).to_string(index=False))
print("\nKESİN WILCOXON (rastgele bölme)"); print(R.round(4).to_string(index=False))

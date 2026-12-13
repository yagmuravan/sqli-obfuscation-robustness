"""08b - H1 birincil analizi (A3 Bölüm 3.8): norm + KB. d(m,s) = dF1_klasik(m,s) - dF1_CodeBERT(s), m in {LR, SVM, RF}.
Kontrol: ham koşul. Duyarlılık: diğer gizleme koşulları. Çıktı: results/h1_istatistik.csv, results/codebert_ozet.csv"""
import glob, importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sp = importlib.util.spec_from_file_location("stats08", ROOT / "src/08_stats.py")
S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S)

kl = pd.read_csv(ROOT / "results/klasik_sonuclar.csv")
cb = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "results/codebert/seed*_*.csv"))])
assert len(cb) == 20 * 7, len(cb)
cb.to_csv(ROOT / "results/codebert_birlesik.csv", index=False)
print("CodeBERT temiz F1 (ort±sd) ve ΔF1 ortalama")
print(cb[cb.kosul == "temiz"].groupby("ayar").f1.agg(["mean", "std"]).round(4))
print(cb[cb.kosul != "temiz"].pivot_table(index="ayar", columns="kosul", values="delta", aggfunc="mean").round(4))
print("kırpılan % (512)"); print(cb.groupby("kosul").kirpilan.mean().round(2).to_dict())

rows = []
for ayar in ("norm", "raw"):
    for kosul in ("KB", "K1", "K2", "K3", "K4", "K5"):
        fark = {}
        for m in ("LR", "SVM", "RF"):
            a = kl[(kl.ayar == ayar) & (kl.model == m) & (kl.kosul == kosul)].set_index("seed").delta.sort_index()
            c = cb[(cb.ayar == ayar) & (cb.kosul == kosul)].set_index("seed").delta.sort_index()
            fark[m] = (a - c).to_numpy()
        for m, r in S.analiz(fark).items():
            rows.append(dict(ayar=ayar, kosul=kosul, model=m, W_plus=r["W_plus"], W_minus=r["W_minus"], W=r["W"], p=r["p"],
                             p_holm=r["p_holm"], ret=r["ret"], HL=r["HL"], GA95_alt=r["GA95"][0], GA95_ust=r["GA95"][1], GA986_alt=r["GA986"][0], GA986_ust=r["GA986"][1],
                             r_rb=r["r_rb"], ort_d=float(np.mean(fark[m])), n_pozitif=int((fark[m] > 0).sum())))
R = pd.DataFrame(rows); R.to_csv(ROOT / "results/h1_istatistik.csv", index=False)
pd.set_option("display.width", 200)
print("\nBİRİNCİL (norm, KB)"); print(R[(R.ayar == "norm") & (R.kosul == "KB")].round(4).to_string(index=False))
print("\nKONTROL (raw, KB)"); print(R[(R.ayar == "raw") & (R.kosul == "KB")].round(4).to_string(index=False))
print("\nDiğer koşullar: Holm-ret sayısı (norm / raw)")
print(R.groupby(["ayar", "kosul"]).ret.sum().unstack(0))

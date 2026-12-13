"""08c - BCCC keşfedici analizi ve yerel koşu tekrarlanabilirlik kontrolü.
(1) sajid_tekrar (RTX 4050, mikro batch 8x4) ile Colab T4 sonuçlarının karşılaştırılması.
(2) BCCC: d(m,s) = dDuyarlilik_klasik - dDuyarlilik_CodeBERT; kesin Wilcoxon + Holm(3) (keşfedici). Çıktı: results/bccc_istatistik.csv"""
import glob, importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sp = importlib.util.spec_from_file_location("stats08", ROOT / "src/08_stats.py")
S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S)
pd.set_option("display.width", 200)

B = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "results/codebert_bccc/bccc_seed*_*.csv"))]); assert len(B) == 140
T = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "results/codebert_bccc/sajid_tekrar_seed*_*.csv"))]); assert len(T) == 140
C = pd.read_csv(ROOT / "results/codebert_birlesik.csv")

print("== (1) Sajid tekrar (yerel) vs Colab T4: F1 farkı (yerel - Colab)")
m = T.merge(C, on=["seed", "ayar", "kosul"], suffixes=("_yerel", "_colab"))
m["f1_fark"] = m.f1_yerel - m.f1_colab; m["delta_fark"] = m.delta_yerel - m.delta_colab
print(m.groupby(["ayar", "kosul"])[["f1_fark", "delta_fark"]].agg(["mean", "std", lambda x: x.abs().max()]).round(5).to_string())
print("Temiz F1 ort: yerel %.4f | colab %.4f" % (m[m.kosul == "temiz"].f1_yerel.mean(), m[m.kosul == "temiz"].f1_colab.mean()))
print("Eşleşen KB ΔF1: yerel %.4f | colab %.4f" % (m[m.kosul == "KB"].delta_yerel.mean(), m[m.kosul == "KB"].delta_colab.mean()))

print("\n== (2) BCCC CodeBERT duyarlılık ve kırpılan %")
print(B.pivot_table(index="ayar", columns="kosul", values="duyarlilik", aggfunc="mean").round(4))
print(B.pivot_table(index="ayar", columns="kosul", values="kirpilan", aggfunc="mean").round(2))
print("ΔDuyarlılık (CodeBERT)")
print(B[B.kosul != "temiz"].pivot_table(index="ayar", columns="kosul", values="delta", aggfunc="mean").round(4))

K = pd.read_csv(ROOT / "results/bccc_klasik.csv")
rows = []
for ayar in ("norm", "raw"):
    for kosul in ("KB", "K1", "K2", "K3", "K4", "K5"):
        fark = {}
        for mm in ("LR", "SVM", "RF"):
            a = K[(K.ayar == ayar) & (K.model == mm) & (K.kosul == kosul)].set_index("seed").delta.sort_index()
            c = B[(B.ayar == ayar) & (B.kosul == kosul)].set_index("seed").delta.sort_index()
            fark[mm] = (a - c).to_numpy()
        for mm, r in S.analiz(fark).items():
            rows.append(dict(ayar=ayar, kosul=kosul, model=mm, ort_d=float(np.mean(fark[mm])), W=r["W"], p=r["p"], p_holm=r["p_holm"],
                             ret=r["ret"], HL=r["HL"], GA95_alt=r["GA95"][0], GA95_ust=r["GA95"][1], r_rb=r["r_rb"],
                             n_pozitif=int((fark[mm] > 0).sum()), n_negatif=int((fark[mm] < 0).sum())))
R = pd.DataFrame(rows); R.to_csv(ROOT / "results/bccc_istatistik.csv", index=False)
print("\n== BCCC keşfedici: d = ΔDuyarlılık(klasik) - ΔDuyarlılık(CodeBERT)")
print(R[R.kosul == "KB"].round(4).to_string(index=False))
print("\nTüm koşullar, Holm-ret sayısı:"); print(R.groupby(["ayar", "kosul"]).ret.sum().unstack(0))
print("\nBCCC temiz duyarlılık (10 tohum ort): CodeBERT vs klasik")
print(pd.concat([B[B.kosul == "temiz"].groupby("ayar").duyarlilik.mean().rename("CodeBERT"),
                 K[K.kosul == "temiz"].pivot_table(index="ayar", columns="model", values="duyarlilik", aggfunc="mean")], axis=1).round(4))

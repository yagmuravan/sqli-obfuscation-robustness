"""08d - A3'te vaat edilen ek raporlamalar: (a) bölme bileşimi (tek sözcüklü sorgu payı), (b) yanlış alarm oranı,
(c) aile bazlı betimsel ΔF1 (ortalama + Hodges-Lehmann %95 GA, 9.-47. Walsh). Çıktı: results/ek_kontroller_*.csv"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from common import template_key, n_tokens
import importlib.util
sp = importlib.util.spec_from_file_location("s", ROOT / "src/08_stats.py"); S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S)
pd.set_option("display.width", 220)

# (a) bölme bileşimi
df = pd.read_csv(ROOT / "data/processed/sajid_clean.csv", keep_default_na=False).set_index("id")
df["tek"] = df["query"].map(lambda q: n_tokens(template_key(q)) < 2)   # bölme kuralındaki tanım: şablonda 2 belirteçten az (4.866 sorgu; tam "a" olan 4.765, sıfır belirteçli 101)
print("Tek sözcüklü sorgu: tüm veri %.2f%% | saldırı oranı içinde %.2f%%" % (df.tek.mean() * 100, df[df.tek].label.mean() * 100))
rows = []
for kind in ("grouped", "random"):
    for s in range(1, 11):
        j = json.load(open(ROOT / f"splits/{kind}_seed{s}.json"))
        for part in ("train", "val", "test"):
            d = df.loc[j[part]]
            rows.append(dict(bolme=kind, seed=s, parca=part, n=len(d), tek_pay=d.tek.mean() * 100, saldiri_orani=d.label.mean() * 100))
A = pd.DataFrame(rows); A.to_csv(ROOT / "results/ek_kontroller_bolme_bilesimi.csv", index=False)
print(A.groupby(["bolme", "parca"])[["n", "tek_pay", "saldiri_orani"]].agg(["mean", "min", "max"]).round(2).to_string())

# (b) yanlış alarm ve (c) aile kırılımı
kl = pd.read_csv(ROOT / "results/klasik_sonuclar.csv")
cb = pd.read_csv(ROOT / "results/codebert_birlesik.csv")
kl = kl.assign(model=kl.model); allr = pd.concat([kl, cb[kl.columns.intersection(cb.columns)]], ignore_index=True)
tf = allr[allr.kosul == "temiz"].groupby(["ayar", "model"])[["f1", "duyarlilik", "yanlis_alarm"]].agg(["mean", "std"]).round(4)
print("\nTemiz test: F1 / duyarlılık / yanlış alarm (10 tohum ort ± sd)"); print(tf.to_string())
tf.to_csv(ROOT / "results/ek_kontroller_temiz_ozet.csv")
print("\nKB koşulunda yanlış alarm (gizleme yalnızca saldırıya uygulanır; sabit kalmalı):")
print(allr[allr.kosul == "KB"].groupby(["ayar", "model"]).yanlis_alarm.mean().round(4).to_string())

R = []
for ayar, fams in (("norm", ["K2", "K3", "K5"]), ("raw", ["K1", "K2", "K3", "K4", "K5"])):
    for fam in fams:
        for m in ("LR", "SVM", "RF", "CodeBERT"):
            d = allr[(allr.ayar == ayar) & (allr.model == m) & (allr.kosul == fam)].sort_values("seed").delta.to_numpy()
            hl, lo, hi = S.hl_ci(d, 9, 47)
            R.append(dict(ayar=ayar, aile=fam, model=m, ort_dF1=d.mean(), HL=hl, GA95_alt=lo, GA95_ust=hi))
R = pd.DataFrame(R); R.to_csv(ROOT / "results/ek_kontroller_aile_dF1.csv", index=False)
print("\nAile bazlı ΔF1 (betimsel)"); print(R.pivot_table(index=["ayar", "aile"], columns="model", values="ort_dF1").round(4).to_string())
print(R.assign(ga=lambda x: x.apply(lambda r: f"{r.HL:.4f} [{r.GA95_alt:.4f}; {r.GA95_ust:.4f}]", axis=1)).pivot_table(index=["ayar", "aile"], columns="model", values="ga", aggfunc="first").to_string())

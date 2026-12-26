"""09b - Sözlük eşiği duyarlılığında d = ΔF1(klasik) - ΔF1(CodeBERT) testi (A5, keşfedici, sonradan eklendi).
Girdi: results/mindf_duyarlilik.csv, results/codebert/. Çıktı: results/mindf_h1_duyarlilik.csv"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

R = Path(__file__).resolve().parents[1] / "results"
m = pd.read_csv(R / "mindf_duyarlilik.csv")
c = pd.concat([pd.read_csv(R / f"codebert/seed{s}_{a}.csv") for s in range(1, 11) for a in ("norm", "raw")])
cb = c[c.kosul == "KB"].set_index(["seed", "ayar"]).delta
rows = []
for (ayar, md), g in m.groupby(["ayar", "min_df"]):
    res = []
    for model, h in g.groupby("model"):
        h = h.set_index("seed").sort_index()
        d = np.array([h.delta_KB[s] - cb[(s, ayar)] for s in h.index])
        w = [(d[i] + d[j]) / 2 for i in range(len(d)) for j in range(i, len(d))]
        res.append(dict(ayar=ayar, min_df=md, model=model, ort_d=d.mean(), HL=np.median(w),
                        p=wilcoxon(d, method="exact").pvalue, n_pozitif=int((d > 0).sum())))
    res.sort(key=lambda r: r["p"])
    prev = 0
    for i, r in enumerate(res):
        prev = max(prev, min(1, (3 - i) * r["p"])); r["p_holm"] = prev
    rows += res
out = pd.DataFrame(rows).sort_values(["ayar", "min_df", "model"])
out.to_csv(R / "mindf_h1_duyarlilik.csv", index=False)
print(out.round(4).to_string(index=False))

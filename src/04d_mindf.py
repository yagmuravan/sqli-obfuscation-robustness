"""04d - min_df duyarlılık analizi (A3 geri bildirimi): min_df ∈ {2, 4, 8}; seçili hiperparametreler sabit (04_classical.py çıktısı).
Yalnızca temiz ve KB koşulları, 10 tohum. Çıktı: results/mindf_duyarlilik.csv"""
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sp = importlib.util.spec_from_file_location("klasik", ROOT / "src/04_classical.py")
K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K)
SECIM = {("LR", "raw"): 1000, ("SVM", "raw"): 10, ("RF", "raw"): 1,
         ("LR", "norm"): 100000, ("SVM", "norm"): 10, ("RF", "norm"): 1}
rows = []
for mdf in (2, 4, 8):
    for seed in range(1, 11):
        tr, va, te = K.yukle(seed)
        for ayar in ("raw", "norm"):
            v = TfidfVectorizer(analyzer=K.analiz, lowercase=False, min_df=mdf, dtype=np.float32)
            Xtr = v.fit_transform(K.hazirla(tr["query"], ayar))
            Xte = {k: v.transform(K.hazirla(te[k], ayar)) for k in ("temiz", "KB")}
            for ad in K.MODELLER:
                m = K.MODELLER[ad](SECIM[(ad, ayar)], seed).fit(Xtr, tr.label)
                f = {k: K.olc(te.Label, m.predict(Xte[k]))[0] for k in Xte}
                rows.append(dict(min_df=mdf, seed=seed, ayar=ayar, model=ad, ozellik_sayisi=Xtr.shape[1],
                                 f1_temiz=f["temiz"], f1_KB=f["KB"], delta_KB=f["temiz"] - f["KB"]))
    print("min_df", mdf, "bitti", flush=True)
R = pd.DataFrame(rows); R.to_csv(ROOT / "results/mindf_duyarlilik.csv", index=False)
print(R.groupby(["ayar", "model", "min_df"])[["ozellik_sayisi", "f1_temiz", "delta_KB"]].mean().round(4))

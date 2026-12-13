"""07 - Klasik modellerin BCCC bağımsız testi (yalnızca duyarlılık; ΔDuyarlılık = duyarlılık(temiz) - duyarlılık(gizlenmiş)).

Eğitim: Sajid eğitim kümesi (tohum S, grupları bölme), hiperparametreler 04_classical.py ile aynı seçimler (raw/norm).
Test  : work/bccc/bccc_seed{S}.json (06 çıktısı); tüm sorgular saldırı (etiket 1).
Çıktı : results/bccc_klasik.csv (seed, ayar, model, kosul, duyarlilik, delta)
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
ROOT = Path(__file__).resolve().parents[1]
sp = importlib.util.spec_from_file_location("klasik", ROOT / "src/04_classical.py")
K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K)
SECIM = {("LR", "raw"): 1000, ("SVM", "raw"): 10, ("RF", "raw"): 1, ("LR", "norm"): 100000, ("SVM", "norm"): 10, ("RF", "norm"): 1}
KOS = ["temiz", "K1", "K2", "K3", "K4", "K5", "KB"]

def seed_is(seed):
    sp_ = json.load(open(ROOT / f"splits/grouped_seed{seed}.json"))
    tr = K.df.loc[sp_["train"]]
    d = json.load(open(ROOT / f"work/bccc/bccc_seed{seed}.json"))
    rows = []
    for ayar in ("raw", "norm"):
        v = K.vec(); Xtr = v.fit_transform(K.hazirla(tr["query"], ayar))
        metin = {k: K.hazirla(d[k], ayar) for k in KOS}
        essiz = sorted(set(t for k in KOS for t in metin[k]))
        idx = {t: i for i, t in enumerate(essiz)}
        Xe = v.transform(essiz)
        X = {k: Xe[[idx[t] for t in metin[k]]] for k in KOS}
        for ad in K.MODELLER:
            m = K.MODELLER[ad](SECIM[(ad, ayar)], seed).fit(Xtr, tr.label)
            rec = {k: float(m.predict(X[k]).mean()) for k in KOS}
            for k in KOS:
                rows.append(dict(seed=seed, ayar=ayar, model=ad, kosul=k, duyarlilik=rec[k], delta=rec["temiz"] - rec[k]))
    print("tohum", seed, "bitti", flush=True)
    return rows

if __name__ == "__main__":
    out = Parallel(n_jobs=2)(delayed(seed_is)(s) for s in range(1, 11))
    R = pd.DataFrame([r for o in out for r in o]); R.to_csv(ROOT / "results/bccc_klasik.csv", index=False)
    print(R.pivot_table(index=["ayar", "model"], columns="kosul", values="duyarlilik", aggfunc="mean").round(4))
    print(R[R.kosul != "temiz"].pivot_table(index=["ayar", "model"], columns="kosul", values="delta", aggfunc="mean").round(4))

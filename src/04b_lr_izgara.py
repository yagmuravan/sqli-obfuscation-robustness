"""04b - Lojistik Regresyon ızgarasının genişletilmesi (A3 geri bildirimi, danışman yorumu).

A3'te seçilen C = 1000 ızgaranın üst sınırındaydı. Izgara 10^4 - 10^7 ile genişletilir; seçim yine yalnızca
tohum 1'in doğrulama kümesinde yapılır. max_iter = 1000 ve ayrıca yakınsama uyarısı sayılır.
Çıktı: results/lr_izgara.csv (ayar, C, val_f1, yakinsama_uyarisi)
"""
import importlib.util
import sys
import warnings
from pathlib import Path
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("klasik", ROOT / "src/04_classical.py")
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)

IZGARA_LR = [1, 10, 100, 1000, 10000, 100000, 1000000, 10000000]
tr, va, _ = K.yukle(1)
rows = []
for ayar in ("raw", "norm"):
    v = K.vec()
    Xtr, Xva = v.fit_transform(K.hazirla(tr["query"], ayar)), v.transform(K.hazirla(va["query"], ayar))
    for C in IZGARA_LR:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = LogisticRegression(C=C, max_iter=1000).fit(Xtr, tr.label)
            yak = any(issubclass(x.category, ConvergenceWarning) for x in w)
        f1 = f1_score(va.label, m.predict(Xva))
        rows.append(dict(ayar=ayar, C=C, val_f1=f1, yakinsama_uyarisi=yak))
        print(ayar, C, round(f1, 4), "yakınsama uyarısı" if yak else "", flush=True)
R = pd.DataFrame(rows)
R.to_csv(ROOT / "results/lr_izgara.csv", index=False)
for ayar, g in R.groupby("ayar"):
    print(ayar, "seçilen C =", g.loc[g.val_f1.idxmax(), "C"])

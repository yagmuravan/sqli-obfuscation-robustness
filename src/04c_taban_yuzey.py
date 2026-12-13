"""04c - Yüzey-özellik taban modeli (A3 geri bildirimi: harf/boşluk biçimi taban çizgisi).

Sorgunun yalnızca biçimsel özellikleri (uzunluk, harf/rakam/boşluk/özel karakter sayıları ve oranları, büyük harf oranı,
yüzde-kodlama sayısı, tırnak/yorum işareti sayısı) kullanılır; n-gram içeriği kullanılmaz. Ayar aranmaz: LR (C=1, standardize) ve
RF (200 ağaç, min_samples_leaf=1). Çıktı: results/taban_yuzey_sonuclar.csv (04_classical.py ile aynı şema)."""
import importlib.util, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sp = importlib.util.spec_from_file_location("klasik", ROOT / "src/04_classical.py")
K = importlib.util.module_from_spec(sp); sp.loader.exec_module(K)

def ozellik(s):
    n = max(len(s), 1)
    harf = sum(c.isalpha() for c in s); rak = sum(c.isdigit() for c in s); bos = sum(c.isspace() for c in s)
    ust = sum(c.isupper() for c in s); ozel = n - harf - rak - bos
    return [len(s), harf, rak, bos, ozel, ust, harf / n, rak / n, bos / n, ozel / n, ust / max(harf, 1),
            s.count("%"), s.count("'"), s.count('"'), s.count("--") + s.count("/*") + s.count("#"), s.count("("), s.count("="),
            len(s.split())]

def X(xs): return np.array([ozellik(x) for x in xs], dtype=np.float64)

MODELLER = {
    "LR_yuzey": lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
    "RF_yuzey": lambda s: RandomForestClassifier(n_estimators=200, min_samples_leaf=1, n_jobs=-1, random_state=s),
}
rows = []
for seed in range(1, 11):
    tr, va, te = K.yukle(seed)
    for ayar in ("raw", "norm"):
        Xtr = X(K.hazirla(tr["query"], ayar)); Xte = {k: X(K.hazirla(te[k], ayar)) for k in K.KOSULLAR}
        for ad, mk in MODELLER.items():
            m = mk(seed).fit(Xtr, tr.label)
            for k in K.KOSULLAR:
                f1, rec, fpr = K.olc(te.Label, m.predict(Xte[k]))
                rows.append(dict(seed=seed, ayar=ayar, model=ad, kosul=k, f1=f1, duyarlilik=rec, yanlis_alarm=fpr))
    print("tohum", seed, flush=True)
R = pd.DataFrame(rows)
t = R[R.kosul == "temiz"].set_index(["seed", "ayar", "model"]).f1
R["delta"] = [t[(s, a, m)] - f for s, a, m, f in zip(R.seed, R.ayar, R.model, R.f1)]
R.to_csv(ROOT / "results/taban_yuzey_sonuclar.csv", index=False)
print(R.pivot_table(index=["ayar", "model"], columns="kosul", values="f1", aggfunc="mean").round(3))
print(R[R.kosul != "temiz"].pivot_table(index=["ayar", "model"], columns="kosul", values="delta", aggfunc="mean").round(3))

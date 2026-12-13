"""04 - Klasik modeller (LR, LinearSVC, RF): karakter 3-5-gram TF-IDF, raw ve norm ayarı, 10 tohum.

Hiperparametre seçimi yalnızca tohum 1'in doğrulama kümesinde yapılır; seçilen değer tüm tohumlarda sabittir.
Girdi : data/processed/sajid_clean.csv, splits/grouped_seed{S}.json, work/obf/obf_seed{S}.pkl
Çıktı : results/klasik_sonuclar.csv (seed, ayar, model, kosul, f1, duyarlilik, yanlis_alarm, delta)
"""
import json
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import canon  # noqa: E402

df = pd.read_csv(ROOT / "data/processed/sajid_clean.csv", keep_default_na=False).set_index("id")
import os
BOLME = os.environ.get("BOLME", "grouped")   # grouped (varsayılan) | random
SUF = "" if BOLME == "grouped" else "_" + BOLME
MIN_DF = 4
KOSULLAR = ["temiz", "K1", "K2", "K3", "K4", "K5", "KB"]
IZGARA = {"LR": [1, 10, 100, 1000, 10000, 100000], "SVM": [0.1, 1, 10, 100], "RF": [1, 2, 5]}
MODELLER = {
    "LR": lambda hp, s: LogisticRegression(C=hp, max_iter=1000),
    "SVM": lambda hp, s: LinearSVC(C=hp, random_state=s),
    "RF": lambda hp, s: RandomForestClassifier(n_estimators=200, max_features="sqrt", min_samples_leaf=hp,
                                               n_jobs=-1, random_state=s),
}


def analiz(s):   # özel karakter n-gram çözümleyicisi: hazır analyzer="char" boşlukları daraltır
    return [s[i:i + k] for k in range(3, 6) for i in range(len(s) - k + 1)]


def hazirla(xs, ayar):
    return [canon(x) for x in xs] if ayar == "norm" else list(xs)


def vec():
    return TfidfVectorizer(analyzer=analiz, lowercase=False, min_df=MIN_DF, dtype=np.float32)


def yukle(seed):
    sp = json.load(open(ROOT / f"splits/{BOLME}_seed{seed}.json"))
    te = pd.read_pickle(ROOT / f"work/obf{SUF}/obf_seed{seed}.pkl")
    return df.loc[sp["train"]], df.loc[sp["val"]], te


def olc(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return f1_score(y, p), tp / (tp + fn), fp / (fp + tn)


if __name__ == "__main__":
    tr, va, _ = yukle(1)
    SECIM = {}
    for ayar in ("raw", "norm"):
        v = vec()
        Xtr, Xva = v.fit_transform(hazirla(tr["query"], ayar)), v.transform(hazirla(va["query"], ayar))
        for ad in MODELLER:
            sk = {hp: f1_score(va.label, MODELLER[ad](hp, 1).fit(Xtr, tr.label).predict(Xva)) for hp in IZGARA[ad]}
            SECIM[(ad, ayar)] = max(sk, key=sk.get)
            print(ayar, ad, {k: round(x, 4) for k, x in sk.items()}, "-> seçilen", SECIM[(ad, ayar)])
    rows, t0 = [], time.time()
    for seed in range(1, 11):
        tr, va, te = yukle(seed)
        for ayar in ("raw", "norm"):
            v = vec()
            Xtr = v.fit_transform(hazirla(tr["query"], ayar))
            Xte = {k: v.transform(hazirla(te[k], ayar)) for k in KOSULLAR}
            for ad in MODELLER:
                m = MODELLER[ad](SECIM[(ad, ayar)], seed).fit(Xtr, tr.label)
                for k in KOSULLAR:
                    f1, rec, fpr = olc(te.Label, m.predict(Xte[k]))
                    rows.append(dict(seed=seed, ayar=ayar, model=ad, kosul=k, f1=f1, duyarlilik=rec, yanlis_alarm=fpr))
        print("tohum", seed, "bitti, %.0f sn" % (time.time() - t0), flush=True)
    R = pd.DataFrame(rows)
    temiz = R[R.kosul == "temiz"].set_index(["seed", "ayar", "model"]).f1
    R["delta"] = [temiz[(s, a, m)] - f for s, a, m, f in zip(R.seed, R.ayar, R.model, R.f1)]
    (ROOT / "results").mkdir(exist_ok=True)
    R.to_csv(ROOT / f"results/klasik_sonuclar{SUF}.csv", index=False)
    print("\nTemiz F1 (10 tohum ort ± sd)")
    print(R[R.kosul == "temiz"].groupby(["ayar", "model"]).f1.agg(["mean", "std"]).round(4))
    print("\nΔF1 ortalama (temiz − gizlenmiş)")
    print(R[R.kosul != "temiz"].pivot_table(index=["ayar", "model"], columns="kosul", values="delta", aggfunc="mean").round(4))

"""03 - Gizlenmiş test kümelerini üret (yalnızca test saldırı sorgularına) ve geçerlilik özetini yaz.

Girdi : data/processed/sajid_clean.csv, splits/grouped_seed{S}.json
Çıktı : work/obf/obf_seed{S}.pkl  (sütunlar: Label, temiz, K1..K5, KB; indeks = sorgu kimliği)
        work/obf/obf_ozet.csv     (aile bazında değişen oran, geçerlilik oranı, normal sorgulara dokunulmadığı)
Not   : work/ dizini .gitignore'dadır; gizlenmiş kümeler Sajid metnini içerdiğinden depoya konmaz,
        bu betikle yeniden üretilir (üretim deterministiktir: tohum, aile, sorgu kimliği).
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import obfuscation as O  # noqa: E402

OUT = ROOT / "work/obf"
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(ROOT / "data/processed/sajid_clean.csv", keep_default_na=False).set_index("id")
rows, t0 = [], time.time()
for s in range(1, 11):
    sp = json.load(open(ROOT / f"splits/grouped_seed{s}.json"))
    te = df.loc[sp["test"], ["label", "query"]].rename(columns={"label": "Label", "query": "temiz"}).copy()
    te.index.name = "id"
    for a in O.AILELER:
        te[a] = [O.uret(a, i, q, s) if l == 1 else q for i, q, l in zip(te.index, te.temiz, te.Label)]
    te.to_pickle(OUT / f"obf_seed{s}.pkl")
    sal, nor = te[te.Label == 1], te[te.Label == 0]
    for a in O.AILELER:
        rows.append(dict(
            seed=s, aile=a, n_sal=len(sal), degisen=(sal[a] != sal.temiz).mean() * 100,
            gecerli=np.mean([O.tam_gecerli(a, e, n) for e, n in zip(sal.temiz, sal[a])]) * 100,
            normal_dokunulmadi=(nor[a] == nor.temiz).mean() * 100))
r = pd.DataFrame(rows)
r.to_csv(OUT / "obf_ozet.csv", index=False)
print(r.groupby("aile")[["n_sal", "degisen", "gecerli", "normal_dokunulmadi"]].agg(["mean", "std"]).round(2))
print("süre %.1f sn" % (time.time() - t0))

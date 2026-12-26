"""09 - Dönüşüm izi denetimi (A5, keşfedici; model eğitilmez).

Gizleme yalnızca test saldırılarına uygulandığından, dönüşümlerin saldırı sınıfına özgü bir biçim izi bırakıp
bırakmadığı ölçülür. Her tohumun şablon-gruplu test kümesinde, normal sorgular ile temiz ve birleşik gizlenmiş (KB)
saldırılarda %xx kodlaması ya da /**/ yorumu bulunma oranı hesaplanır; "bu iki izden biri varsa saldırı" diyen
tek satırlık kuralın duyarlılık, yanlış alarm ve F1 değeri verilir. Kural bir tespit modeli önerisi değildir.
Çıktı: results/bicim_izi.csv"""
import json, re, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import obfuscation as O  # noqa: E402

IZ = re.compile(r"%[0-9a-fA-F]{2}|/\*\*/")
df = pd.read_csv(ROOT / "data/processed/sajid_clean.csv", keep_default_na=False).set_index("id")
rows = []
for s in range(1, 11):
    sp = json.load(open(ROOT / f"splits/grouped_seed{s}.json"))
    te = df.loc[sp["test"], ["label", "query"]]
    nor = te[te.label == 0]["query"]
    sal = te[te.label == 1]["query"]
    kb = pd.Series([O.uret("KB", i, q, s) for i, q in sal.items()], index=sal.index)
    for ayar in ("raw", "norm"):
        h = (lambda x: O.canon(x)) if ayar == "norm" else (lambda x: x)
        fp = sum(bool(IZ.search(h(q))) for q in nor)
        for kosul, x in (("temiz", sal), ("KB", kb)):
            tp = sum(bool(IZ.search(h(q))) for q in x)
            rows.append(dict(seed=s, ayar=ayar, kosul=kosul, n_normal=len(nor), n_saldiri=len(x),
                             iz_normal_pct=100 * fp / len(nor), iz_saldiri_pct=100 * tp / len(x),
                             kural_f1=2 * tp / (2 * tp + fp + (len(x) - tp))))
R = pd.DataFrame(rows)
R.to_csv(ROOT / "results/bicim_izi.csv", index=False)
print(R.groupby(["ayar", "kosul"])[["iz_normal_pct", "iz_saldiri_pct", "kural_f1"]].mean().round(4))

"""02 - Bölmeleri üret ve sızıntıyı ölç.

İki bölme türü, aynı 10 tohum, %70 eğitim / %10 doğrulama / %20 test:
  grouped : şablon-gruplu, sınıf-katmanlı (BİRİNCİL)       -> StratifiedGroupKFold, iki aşama
  random  : rastgele, sınıf-katmanlı (duyarlılık analizi)  -> train_test_split, stratify
Çıktılar:
  splits/{grouped,random}_seed{S}.json   (id listeleri)
  results/leakage_by_seed.csv            (tohum bazında örtüşme)
  results/leakage_summary.csv            (ortalama ± sd)
  results/template_group_stats.txt       (grup boyutu dağılımı)
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SEEDS = list(range(1, 11))
df = pd.read_csv(ROOT / "data/processed/sajid_clean.csv", keep_default_na=False)
y = df.label.to_numpy()
groups = pd.factorize(df.group)[0]  # bkz. common.group_key (Taqi şablonu + tek sözcük istisnası)
ids = df.id.to_numpy()


def grouped_split(seed):
    """İki aşamalı: önce %20 test (5 kat -> 1 kat), sonra kalan %80'den %10 doğrulama (8 kat -> 1 kat)."""
    s1 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(s1.split(ids, y, groups))
    s2 = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed)
    tr_rel, va_rel = next(s2.split(rest_idx, y[rest_idx], groups[rest_idx]))
    return rest_idx[tr_rel], rest_idx[va_rel], test_idx


def random_split(seed):
    idx = np.arange(len(df))
    rest, test = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    tr, va = train_test_split(rest, test_size=0.125, stratify=y[rest], random_state=seed)  # 0.125*0.8=0.10
    return tr, va, test


def overlap(col, a, b):
    """b'deki satırların, a'da da bulunan anahtar taşıyanlarının oranı (Taqi 2026b ölçüsü)."""
    ka = set(df[col].iloc[a])
    return float(df[col].iloc[b].isin(ka).mean())


def overlap_struct(a, b):
    """Yalnızca yapılı şablonlar (>=2 belirteç) için örtüşme: şablon-gruplu bölmede 0 olmalıdır."""
    d = df[df.n_tok >= 2]
    ka = set(d.template[d.id.isin(df.id.iloc[a])])
    bb = d[d.id.isin(df.id.iloc[b])]
    return float(bb.template.isin(ka).mean()) if len(bb) else 0.0


rows = []
for kind, fn in (("grouped", grouped_split), ("random", random_split)):
    for s in SEEDS:
        tr, va, te = fn(s)
        # Beklenen kural: kümeler ayrık ve toplam = N
        assert len(set(tr) | set(va) | set(te)) == len(df) and not (set(tr) & set(te)) and not (set(tr) & set(va)) and not (set(va) & set(te))
        json.dump({"train": ids[tr].tolist(), "val": ids[va].tolist(), "test": ids[te].tolist()},
                  open(ROOT / f"splits/{kind}_seed{s}.json", "w"))
        rows.append(dict(
            kind=kind, seed=s, n_train=len(tr), n_val=len(va), n_test=len(te),
            test_pct=100 * len(te) / len(df), val_pct=100 * len(va) / len(df),
            test_attack_pct=100 * y[te].mean(), train_attack_pct=100 * y[tr].mean(),
            ov_exact_raw=100 * overlap("query", tr, te),
            ov_near=100 * overlap("near", tr, te),
            ov_template_strict=100 * overlap("template", tr, te),
            ov_template_struct=100 * overlap_struct(tr, te),
            ov_group=100 * overlap("group", tr, te),
            ov_template_val_test=100 * overlap("template", va, te),
        ))

lk = pd.DataFrame(rows)
lk.to_csv(ROOT / "results/leakage_by_seed.csv", index=False)
summ = lk.groupby("kind").agg(["mean", "std"]).round(2)
summ.to_csv(ROOT / "results/leakage_summary.csv")
pd.set_option("display.width", 220)
print(lk.groupby("kind")[["n_train", "n_val", "n_test", "test_pct", "val_pct", "test_attack_pct",
                          "ov_exact_raw", "ov_near", "ov_template_strict", "ov_template_struct", "ov_group"]].agg(["mean", "std"]).round(2).T.to_string())
print("\nTohum bazında en küçük/en büyük test oranı (grouped):",
      lk[lk.kind == "grouped"].test_pct.min().round(2), lk[lk.kind == "grouped"].test_pct.max().round(2))

# Şablon grup istatistikleri
g = df.groupby("group").agg(n=("id", "size"), n_attack=("label", "sum"))
g["pure"] = (g.n_attack == 0) | (g.n_attack == g.n)
lines = [
    f"Benzersiz grup: {len(g):,}",
    f"Ortalama grup boyutu: {g.n.mean():.2f}; medyan: {g.n.median():.0f}; en büyük 5 grup: {g.n.nlargest(5).tolist()}",
    f"En büyük grubun veri payı: %{100*g.n.max()/len(df):.2f}",
    f"Tek elemanlı şablon sayısı: {(g.n==1).sum():,}",
    f"Her iki sınıfı da içeren şablon: {(~g.pure).sum():,} (satır: {int(g.loc[~g.pure,'n'].sum()):,}, %{100*g.loc[~g.pure,'n'].sum()/len(df):.1f})",
]
open(ROOT / "results/template_group_stats.txt", "w").write("\n".join(lines))
print("\n" + "\n".join(lines))

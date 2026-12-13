"""01 - Sajid (2021) veri setini temizle.

Adımlar (A2 Bölüm 1.3 ile birebir):
  1. Normalleştir (küçük harf + boşluk daraltma).
  2. Aynı normalleştirilmiş metni hem normal hem saldırı olarak etiketleyen çelişkili sorguları çıkar.
  3. Kalan yinelenenleri tekilleştir (ilk görülen ham metin korunur).
Çıktı: data/processed/sajid_clean.csv (id, query, label, near, template, group, n_tok)
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import canon, near_key, template_key, group_key, n_tokens  # noqa: E402

raw = pd.read_csv(ROOT / "data/raw/sajid_2021.csv")
assert list(raw.columns) == ["Query", "Label"]
raw["Query"] = raw["Query"].astype(str)
print(f"Ham satır: {len(raw):,}  (normal={int((raw.Label==0).sum()):,}, saldırı={int((raw.Label==1).sum()):,})")

raw_dup = int(raw.Query.duplicated().sum())
raw["norm"] = raw.Query.map(canon)
norm_dup = int(raw.norm.duplicated().sum())
lab_per_norm = raw.groupby("norm").Label.nunique()
conflict = set(lab_per_norm[lab_per_norm > 1].index)
print(f"Ham metin yinelemesi: {raw_dup}")
print(f"Norm sonrası yinelenen satır: {norm_dup}")
print(f"Çelişkili sorgu (norm metin sayısı): {len(conflict)}  (satır: {int(raw.norm.isin(conflict).sum())})")

df = raw[~raw.norm.isin(conflict)].drop_duplicates("norm").reset_index(drop=True)
df = df.rename(columns={"Query": "query", "Label": "label"})
df["near"] = df["query"].map(near_key)
df["template"] = df["query"].map(template_key)
df["group"] = df["query"].map(group_key)
df["n_tok"] = df["template"].map(n_tokens)
df.insert(0, "id", range(len(df)))

print(f"Temiz küme: {len(df):,}  (normal={int((df.label==0).sum()):,}, saldırı={int((df.label==1).sum()):,})")
assert len(df) == 30815 and int((df.label == 0).sum()) == 19504 and int((df.label == 1).sum()) == 11311, \
    "A2'deki 30.815 / 19.504 / 11.311 sayılarıyla uyuşmuyor"

# Yüzeysel ipucu oranları (A2 Bölüm 1.3)
for lab, name in ((0, "normal"), (1, "saldırı")):
    s = raw[raw.Label == lab].Query
    print(f"[{name}] büyük SELECT ile başlar %{100*s.str.lstrip().str.startswith('SELECT').mean():.1f} | "
          f"küçük harfli select geçer %{100*s.str.contains(r'\bselect\b').mean():.1f} | "
          f"ardışık boşluk %{100*s.str.contains('  ').mean():.1f}")

# Anahtar özeti
print(f"Benzersiz near anahtarı: {df.near.nunique():,} | benzersiz şablon: {df.template.nunique():,} | benzersiz grup: {df.group.nunique():,}")
df.to_csv(ROOT / "data/processed/sajid_clean.csv", index=False)  # okurken keep_default_na=False kullanın
print("Yazıldı: data/processed/sajid_clean.csv")

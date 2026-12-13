"""06 - BCCC-SFU-SQLInj-2023 bağımsız test kümesinin hazırlanması (A3 Bölüm 3.4, 3.10.1).

1) Normalleştirmeyle (canon) tekilleştirme; 2) Sajid ile sızıntı ölçümü (exact / near / template / canon eşleşmesi);
3) uzunluk dağılımı; 4) 10 tohum için K1-K5 ve KB gizleme + geçerlilik ve değişen-oran özeti.
Çıktı: work/bccc/bccc_seed{S}.json (id, temiz, K1..K5, KB), results/bccc_hazirlik.txt, results/bccc_obf_ozet.csv
Not  : Gizleme yalnızca saldırı sorgularına uygulanır; BCCC'nin tümü saldırıdır.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import obfuscation as O
from common import canon, near_key, template_key, group_key

OUT = ROOT / "work/bccc"; OUT.mkdir(parents=True, exist_ok=True)
raw = pd.read_csv(ROOT / "data/raw/bccc_2023.csv", keep_default_na=False)
raw = raw.rename(columns={"Data": "query"})
raw["id"] = raw["Unnamed: 0"]
raw["canon"] = raw["query"].map(canon)
b = raw.drop_duplicates("canon", keep="first").reset_index(drop=True)
sj = pd.read_csv(ROOT / "data/processed/sajid_clean.csv", keep_default_na=False)
L = []
def p(*a):
    s = " ".join(str(x) for x in a); print(s); L.append(s)
p(f"BCCC ham satır: {len(raw)} | normalleştirme sonrası benzersiz: {len(b)} | çıkarılan: {len(raw)-len(b)}")
for ad, f in (("exact (ham metin)", lambda s: s), ("canon", canon), ("near", near_key), ("template", template_key), ("grup anahtarı", group_key)):
    ks = set(sj["query"].map(f)); kb = b["query"].map(f)
    oran = kb.isin(ks).mean() * 100
    p(f"Sajid ile {ad} örtüşmesi: {kb.isin(ks).sum()} / {len(b)} (%{oran:.2f}) | BCCC benzersiz anahtar: {kb.nunique()}")
uz = b["query"].str.len()
p("Uzunluk (karakter): medyan %d | ort %.1f | p95 %d | maks %d" % (uz.median(), uz.mean(), uz.quantile(.95), uz.max()))
sj_uz = sj["query"].str.len()
p("Sajid uzunluk medyan %d | Sajid saldırı medyan %d" % (sj_uz.median(), sj_uz[sj.label == 1].median()))
ozet = []
t0 = time.time()
for s in range(1, 11):
    d = pd.DataFrame({"id": b["id"], "temiz": b["query"]})
    for a in O.AILELER:
        d[a] = [O.uret(a, i, q, s) for i, q in zip(d["id"], d["temiz"])]
    json.dump({c: d[c].tolist() for c in d.columns}, open(OUT / f"bccc_seed{s}.json", "w"), ensure_ascii=False)
    for a in O.AILELER:
        ozet.append(dict(seed=s, aile=a, n=len(d), degisen=(d[a] != d.temiz).mean() * 100,
                         gecerli=np.mean([O.tam_gecerli(a, e, n) for e, n in zip(d.temiz, d[a])]) * 100,
                         uzunluk_medyan=d[a].str.len().median()))
    print("tohum", s, "%.0f sn" % (time.time() - t0), flush=True)
Z = pd.DataFrame(ozet); Z.to_csv(ROOT / "results/bccc_obf_ozet.csv", index=False)
p("\nGizleme özeti (10 tohum ort): değişen % / geçerli %")
p(Z.groupby("aile")[["degisen", "gecerli", "uzunluk_medyan"]].mean().round(2).to_string())
open(ROOT / "results/bccc_hazirlik.txt", "w").write("\n".join(L) + "\n")

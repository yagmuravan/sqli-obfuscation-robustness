"""05 - CodeBERT (microsoft/codebert-base) ince ayarı ve değerlendirmesi. GPU gerektirir.

Ayarlar (A3 Bölüm 3.6): AdamW, öğrenme oranı 2e-5, ağırlık azaltımı 0,01, toplu boyut 32, 3 dönem,
%10 ısınma + doğrusal azalma, fp16 karışık duyarlılık, gradyan normu kesme 1,0, en fazla 512 belirteç,
dönem sonunda doğrulama F1'i en yüksek olan ağırlıklar, karar kuralı argmax (eşik 0,5).

Kullanım:
  python src/05_codebert.py --pilot            # tohum 1, raw (A3 pilotu)
  python src/05_codebert.py --all              # 10 tohum x raw/norm; biten koşular atlanır (A4)
Çıktı : results/codebert/seed{S}_{ayar}.csv
Not   : --all döngüsü A3 aşamasında GPU'da çalıştırılmamıştır; yalnızca --pilot çalıştırılmıştır.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import canon  # noqa: E402

MAXLEN = 512
KOSULLAR = ["temiz", "K1", "K2", "K3", "K4", "K5", "KB"]
OUT = ROOT / "results/codebert"


def hazirla(xs, ayar):
    return [canon(x) for x in xs] if ayar == "norm" else list(xs)


def main(args):
    import torch
    from sklearn.metrics import confusion_matrix, f1_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    import transformers
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "GPU YOK")
    print("transformers", transformers.__version__, "| torch", torch.__version__)
    assert torch.cuda.is_available(), "GPU gerekli"
    tok = AutoTokenizer.from_pretrained("microsoft/codebert-base")
    df = pd.read_csv(ROOT / "data/processed/sajid_clean.csv", keep_default_na=False).set_index("id")

    def seed_ata(s):
        random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

    def kodla(m):
        return tok(list(m), truncation=True, max_length=MAXLEN)["input_ids"]

    def toplu(parca):
        n = max(len(u) for u in parca)
        x = torch.full((len(parca), n), tok.pad_token_id, dtype=torch.long)
        mk = torch.zeros((len(parca), n), dtype=torch.long)
        for i, u in enumerate(parca):
            x[i, :len(u)] = torch.tensor(u); mk[i, :len(u)] = 1
        return x.cuda(), mk.cuda()

    @torch.no_grad()
    def tahmin(model, ids_list, bs=128):
        model.eval()
        sira = np.argsort([len(u) for u in ids_list])
        out = np.zeros(len(ids_list), dtype=int)
        for b in range(0, len(sira), bs):
            idx = sira[b:b + bs]
            x, mk = toplu([ids_list[i] for i in idx])
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(input_ids=x, attention_mask=mk).logits
            out[idx] = lg.argmax(-1).cpu().numpy()
        return out

    def olc(y, p):
        tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
        return f1_score(y, p), tp / (tp + fn), fp / (fp + tn)

    def kos(seed, ayar, epoch=3, bs=32, lr=2e-5):
        t0 = time.time(); seed_ata(seed)
        sp = json.load(open(ROOT / f"splits/grouped_seed{seed}.json"))
        tr, va = df.loc[sp["train"]], df.loc[sp["val"]]
        Xtr, ytr = kodla(hazirla(tr["query"], ayar)), tr.label.to_numpy()
        Xva, yva = kodla(hazirla(va["query"], ayar)), va.label.to_numpy()
        model = AutoModelForSequenceClassification.from_pretrained("microsoft/codebert-base", num_labels=2).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        adim = epoch * int(np.ceil(len(Xtr) / bs))
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * adim), adim)
        scaler = torch.amp.GradScaler("cuda")
        en_iyi, durum = -1, None
        for e in range(epoch):
            model.train()
            sira = np.random.default_rng(seed * 100 + e).permutation(len(Xtr))
            for b in range(0, len(sira), bs):
                idx = sira[b:b + bs]
                x, mk = toplu([Xtr[i] for i in idx])
                y = torch.tensor(ytr[idx]).cuda()
                with torch.autocast("cuda", dtype=torch.float16):
                    kayip = model(input_ids=x, attention_mask=mk, labels=y).loss
                opt.zero_grad(); scaler.scale(kayip).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sch.step()
            f = f1_score(yva, tahmin(model, Xva))
            print(f"  dönem {e+1}: val F1 {f:.4f}  ({time.time()-t0:.0f} sn)", flush=True)
            if f > en_iyi:
                en_iyi = f; durum = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(durum)
        te = pd.read_pickle(ROOT / f"work/obf/obf_seed{seed}.pkl")
        rows = []
        for k in KOSULLAR:
            ids = kodla(hazirla(te[k].tolist(), ayar))
            f1, rec, fpr = olc(te.Label, tahmin(model, ids))
            rows.append(dict(seed=seed, ayar=ayar, model="CodeBERT", kosul=k, f1=f1, duyarlilik=rec,
                             yanlis_alarm=fpr, kirpilan=np.mean([len(u) >= MAXLEN for u in ids]) * 100))
        P = pd.DataFrame(rows)
        P["delta"] = P.f1[0] - P.f1
        print(P.round(4).to_string(index=False))
        print("toplam süre %.0f sn | en yüksek GPU belleği %.1f GB" % (time.time() - t0, torch.cuda.max_memory_allocated() / 1e9))
        return P

    OUT.mkdir(parents=True, exist_ok=True)
    isler = [(1, "raw")] if args.pilot else [(s, a) for s in range(1, 11) for a in ("raw", "norm")]
    for seed, ayar in isler:
        dosya = OUT / f"seed{seed}_{ayar}.csv"
        if dosya.exists():
            print("atlandı (var):", dosya.name); continue
        kos(seed, ayar).to_csv(dosya, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--all", action="store_true")
    main(ap.parse_args())

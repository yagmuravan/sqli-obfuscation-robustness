"""05 - CodeBERT (microsoft/codebert-base) ince ayarı ve değerlendirmesi. GPU gerektirir.

Ayarlar (A3 Bölüm 3.6): AdamW, öğrenme oranı 2e-5, ağırlık azaltımı 0,01, toplu boyut 32, 3 dönem,
%10 ısınma + doğrusal azalma, fp16 karışık duyarlılık, gradyan normu kesme 1,0, en fazla 512 belirteç,
dönem sonunda doğrulama F1'i en yüksek olan ağırlıklar, karar kuralı argmax (eşik 0,5).

Kullanım:
  python src/05_codebert.py --pilot            # tohum 1, raw (A3 pilotu)
  python src/05_codebert.py --all              # 10 tohum x raw/norm; biten koşular atlanır (A4)
  python src/05_codebert.py --all --bccc       # aynı koşu + BCCC bağımsız testi (duyarlılık); çıktı results/codebert_bccc/
Çıktı : results/codebert/seed{S}_{ayar}.csv  (BOLME=random ise results/codebert_random/)
Not   : Yerel 6 GB GPU için: --micro 8 --eval-bs 32 (mantıksal toplu boyutu 32 korunur). --bccc kipi Sajid sonuçlarını
        results/codebert_bccc/sajid_tekrar_*.csv olarak da yazar; raporlanan Sajid sonuçları bu dosyaların results/codebert/ altına kopyasıdır.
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

import os
BOLME = os.environ.get("BOLME", "grouped")   # grouped (varsayılan) | random
SUF = "" if BOLME == "grouped" else "_" + BOLME
MAXLEN = 512
KOSULLAR = ["temiz", "K1", "K2", "K3", "K4", "K5", "KB"]
OUT = ROOT / f"results/codebert{SUF}"


def yukle_test(seed):
    """Gizlenmiş test kümesi; pandas sürümünden bağımsız JSON (work/obf_json), yoksa pickle."""
    j = ROOT / f"work/obf_json{SUF}/obf_seed{seed}.json"
    if j.exists():
        d = json.load(open(j))
        return pd.DataFrame({k: v for k, v in d.items() if k != "id"}, index=pd.Index(d["id"], name="id"))
    return pd.read_pickle(ROOT / f"work/obf{SUF}/obf_seed{seed}.pkl")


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
    def tahmin(model, ids_list, bs=None):
        bs = bs or args.eval_bs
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
        te = yukle_test(seed)   # eğitimden önce yüklenir: veri hatası 9 dakikalık eğitimden sonra değil, hemen görülür
        sp = json.load(open(ROOT / f"splits/{BOLME}_seed{seed}.json"))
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
                opt.zero_grad()
                # Mantıksal toplu boyut hep bs (=32). --micro < bs ise aynı toplu, bellek için küçük parçalara bölünür ve
                # kayıplar parça boyutuyla ağırlıklandırılarak toplanır (gradyan, 32'lik toplu ortalamasına eşittir).
                for c in range(0, len(idx), args.micro):
                    ci = idx[c:c + args.micro]
                    x, mk = toplu([Xtr[i] for i in ci])
                    y = torch.tensor(ytr[ci]).cuda()
                    with torch.autocast("cuda", dtype=torch.float16):
                        kayip = model(input_ids=x, attention_mask=mk, labels=y).loss * (len(ci) / len(idx))
                    scaler.scale(kayip).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sch.step()
            f = f1_score(yva, tahmin(model, Xva))
            print(f"  dönem {e+1}: val F1 {f:.4f}  ({time.time()-t0:.0f} sn)", flush=True)
            if f > en_iyi:
                en_iyi = f; durum = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(durum)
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
        B = None
        if args.bccc:   # BCCC: tüm sorgular saldırı (etiket 1); yalnızca duyarlılık
            d = json.load(open(ROOT / f"work/bccc/bccc_seed{seed}.json"))
            brows = []
            for k in KOSULLAR:
                ids = kodla(hazirla(d[k], ayar))
                brows.append(dict(seed=seed, ayar=ayar, model="CodeBERT", kosul=k, duyarlilik=float(tahmin(model, ids).mean()),
                                  kirpilan=np.mean([len(u) >= MAXLEN for u in ids]) * 100))
            B = pd.DataFrame(brows); B["delta"] = B.duyarlilik[0] - B.duyarlilik
            print(B.round(4).to_string(index=False))
        return P, B

    OUTB = ROOT / "results/codebert_bccc"
    (OUTB if args.bccc else OUT).mkdir(parents=True, exist_ok=True)
    isler = [(1, "raw")] if args.pilot else [(s, a) for s in range(1, 11) for a in args.ayar.split(",")]
    if args.ilk:
        isler = isler[:args.ilk]   # duman testi: yalnızca ilk N koşu
    for seed, ayar in isler:
        dosya = (OUTB / f"bccc_seed{seed}_{ayar}.csv") if args.bccc else (OUT / f"seed{seed}_{ayar}.csv")
        if dosya.exists():
            print("atlandı (var):", dosya.name); continue
        P, B = kos(seed, ayar)
        if args.bccc:
            P.to_csv(OUTB / f"sajid_tekrar_seed{seed}_{ayar}.csv", index=False)   # tekrarlanabilirlik kontrolü
            B.to_csv(dosya, index=False)
        else:
            P.to_csv(dosya, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--micro", type=int, default=32, help="mikro toplu boyutu (varsayılan 32 = bölme yok; 6 GB GPU için 8)")
    ap.add_argument("--eval-bs", dest="eval_bs", type=int, default=128, help="değerlendirme toplu boyutu (6 GB GPU için 32)")
    ap.add_argument("--ayar", default="raw,norm", help="virgülle ayrılmış ayarlar (raw,norm)")
    ap.add_argument("--ilk", type=int, default=0, help="yalnızca ilk N koşuyu çalıştır (duman testi)")
    ap.add_argument("--bccc", action="store_true", help="BCCC bağımsız testini de değerlendir (work/bccc gerekir)")
    main(ap.parse_args())

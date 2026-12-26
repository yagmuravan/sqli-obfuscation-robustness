# SQL enjeksiyonu tespitinde klasik ve dönüştürücü modellerin gizlemeye dayanıklılığı

Yağmur Avan (435868) · Danışman: Mustafa Bilgehan İmamoğlu · Bitirme Projesi (YBS), A5 aşaması · teslim etiketi: `v1.0-a5`

Bu depo, raporun Bölüm 3 (Yöntem), Bölüm 4 (Deneysel kurgu) ve Bölüm 5 (Bulgular) için gereken ve Bölüm 6'daki (Tartışma) sayıların dayandığı kodu ve sonuç tablolarını içerir.

## Dizin yapısı
```
.
├── README.md
├── requirements.txt          # sabit sürümler (scikit-learn 1.9.1, torch 2.14.1, transformers 5.22.1)
├── .gitignore                # ham/türetilmiş veri ve work/ dışlanır
├── data/README.md            # indirme yönergesi (veri depoda yok)
├── src/
│   ├── common.py, obfuscation.py, test_obfuscation.py
│   ├── 01_prepare_data.py    # temizleme: 30.919 -> 30.815
│   ├── 02_make_splits.py     # 10 tohum, şablon-gruplu ve rastgele bölme + sızıntı ölçümü
│   ├── 03_make_obfuscated.py # gizlenmiş test kümeleri (BOLME=random: rastgele bölme)
│   ├── 04_classical.py       # LR / LinearSVC / RF, karakter 3-5-gram TF-IDF (BOLME=random)
│   ├── 04b_lr_izgara.py, 04c_taban_yuzey.py, 04d_mindf.py   # duyarlılık analizleri
│   ├── 05_codebert.py        # CodeBERT ince ayarı (GPU); --pilot, --all, --bccc, --ayar, --micro, --eval-bs
│   ├── 06_bccc_hazirla.py, 07_bccc_klasik.py                # BCCC bağımsız testi
│   ├── 08_stats.py, 08b_h1_analiz.py, 08c_bccc_analiz.py, 08d_ek_kontroller.py, 08e_rastgele_analiz.py
│   ├── 09_bicim_izi.py       # A5: dönüşüm izi denetimi (model eğitilmez)
│   └── 09b_mindf_test.py     # A5: sözlük eşiğine göre model farkı testi (keşfedici)
├── notebooks/                # Colab sarmalayıcıları (Sajid CodeBERT, ilk koşu)
├── splits/                   # yalnızca tamsayı kimlik listeleri
├── results/                  # tüm sonuç tabloları (aşağıya bakın)
└── reports/                  # teslim edilen raporlar
```

## Çalıştırma sırası
```
pip install -r requirements.txt
python src/01_prepare_data.py       # data/raw/sajid_2021.csv gerekir
python src/02_make_splits.py
python src/test_obfuscation.py
python src/03_make_obfuscated.py
python src/04_classical.py                       # CPU; 10 tohum x raw/norm
python src/05_codebert.py --all --bccc --micro 8 --eval-bs 32   # GPU; Sajid + BCCC, 20 koşu
python src/08b_h1_analiz.py                      # birincil analiz (results/codebert/ gerekir)
# Rastgele bölme (keşfedici):
BOLME=random python src/03_make_obfuscated.py; BOLME=random python src/04_classical.py
BOLME=random python src/05_codebert.py --all --micro 8 --eval-bs 32
python src/08e_rastgele_analiz.py
# A5 ek analizleri (keşfedici):
python src/09_bicim_izi.py          # -> results/bicim_izi.csv (Tablo 5.21)
python src/09b_mindf_test.py        # -> results/mindf_h1_duyarlilik.csv (Tablo 5.20)
```
Windows PowerShell'de ortam değişkeni için `$env:BOLME="random"` yazılır ve iş bitince `Remove-Item Env:BOLME` ile temizlenir.

## Sonuç dizinleri
- `results/codebert/` — raporlanan Sajid CodeBERT sonuçları (yerel RTX 4050; `--bccc` kipinin `sajid_tekrar_*.csv` çıktılarının kopyası).
- `results/codebert_colab/` — Sajid'in ilk Colab T4 koşuları (yalnızca ortam karşılaştırması için; Bölüm 5.8.4).
- `results/codebert_bccc/` — BCCC değerlendirmesi ve Sajid tekrar dosyaları. `results/codebert_random/` — rastgele bölme.
- `results/yerel/` — yerel koşu günlükleri ve paket sürümleri.
- Koşu günlüklerinde Hugging Face Hub'a erişim uyarıları zararsızdır (model önbellekten yüklenir).

## Veri ve lisans
Sajid veri setinin Kaggle sayfasında lisans bilgisi yoktur; ham veri ve ondan türetilen metin dosyaları depoya konmaz. Kod için lisans seçimi yazara aittir (öneri: MIT).

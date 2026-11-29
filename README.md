# SQL enjeksiyonu tespitinde klasik ve dönüştürücü modellerin gizlemeye dayanıklılığı

Yağmur Avan (435868) · Danışman: Mustafa Bilgehan İmamoğlu · Bitirme Projesi (YBS), A3 aşaması

Bu depo, A3 raporunun (Bölüm 3, Yöntem) deney protokolünü yeniden üretmek için gereken kodu içerir.

## Dizin yapısı
```
.
├── README.md
├── requirements.txt          # sabit sürümler (scikit-learn 1.9.1, torch 2.14.1, transformers 5.22.1)
├── .gitignore                # ham/türetilmiş veri ve work/ dışlanır
├── data/
│   └── README.md             # indirme yönergesi (veri depoda yok)
├── src/
│   ├── common.py             # normalleştirme, exact/near/şablon/grup anahtarları
│   ├── 01_prepare_data.py    # temizleme: 30.919 -> 30.815
│   ├── 02_make_splits.py     # 10 tohum, şablon-gruplu ve rastgele bölme + sızıntı ölçümü
│   ├── obfuscation.py        # K1-K5, KB ve geçerlilik denetleyicisi
│   ├── test_obfuscation.py   # gizleme paketinin 8 ünite testi
│   ├── 03_make_obfuscated.py # gizlenmiş test kümeleri + geçerlilik özeti
│   ├── 04_classical.py       # LR / LinearSVC / RF, karakter 3-5-gram TF-IDF
│   ├── 05_codebert.py        # CodeBERT ince ayarı (GPU); --pilot, --all
│   └── 08_stats.py           # Wilcoxon (kesin), Holm(3), Hodges-Lehmann, rank-biserial r
├── notebooks/
│   └── 01_colab_codebert_pilot.ipynb   # Colab'da pilot; çıktılar saklanır
├── splits/                   # yalnızca tamsayı kimlik listeleri (grouped_/random_seed{1..10}.json)
├── results/                  # sızıntı özetleri ve model sonuç tabloları
└── reports/                  # A3 raporu (DOCX/PDF)
```

## Çalıştırma sırası
```
pip install -r requirements.txt
python src/01_prepare_data.py       # data/raw/sajid_2021.csv gerekir
python src/02_make_splits.py
python src/test_obfuscation.py
python src/03_make_obfuscated.py
python src/04_classical.py          # CPU; 10 tohum x raw/norm
python src/05_codebert.py --pilot   # GPU (Colab T4); A3 pilotu
python src/05_codebert.py --all     # A4: 20 koşu, biten koşular atlanır
python src/08_stats.py              # istatistik betiğinin kendi kendine sınaması
```

## Notebook kararı
Colab not defteri depoya `notebooks/` altında, **ince** bir sarmalayıcı olarak konur: ortam kurulumu, sürüm denetimi ve betik çağrısı. Mantık `.py` dosyalarında kalır; böylece sürüm denetimi, ünite testi ve yerel çalıştırma mümkün olur. Pilotun çıktıları (T4, sürümler, dönem süreleri, ΔF1) not defterinde saklanır, çünkü GPU koşusunun kanıtı budur. Colab'ın bulut ortamı oturumlar arasında kalıcı olmadığından teslimden önce not defteri *Tümünü çalıştır* ile yeniden üretilip çıktılı hâliyle commit edilmelidir.

## Durum (A3)
Tamamlanan: 01–04, `08_stats.py` (sentetik veriyle sınandı), CodeBERT pilotu (tohum 1, raw). `05_codebert.py --all` döngüsü ve BCCC değerlendirmesi A4'tedir; `--all` GPU'da henüz çalıştırılmamıştır.

## Veri ve lisans
Sajid veri setinin Kaggle sayfasında lisans bilgisi yoktur; ham veri ve ondan türetilen metin dosyaları depoya konmaz. Kod için lisans seçimi yazara aittir (öneri: MIT).

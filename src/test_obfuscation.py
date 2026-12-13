"""Gizleme paketinin ünite testleri. Çalıştırma: python test_obfuscation.py (ya da pytest)."""
import numpy as np
from obfuscation import *


def test_parcala_birlestir():
    s = "select 'a b' from t -- x y"
    assert birlestir(parcala(s)) == s
    assert parcala("1' and 8407 = (select 1) and 'mnbg' like 'm")[0] == ("1'", False)   # baştaki kapatıcı tırnak


def test_determinizm():
    q = "select * from users where id  =  '1' or 1 = 1 UNION select 1,version  (    )   -- 1' or 2"
    for a in AILELER:
        assert uret(a, 7, q, 1) == uret(a, 7, q, 1)


def test_korunan_degismez():
    q = "select * from users where id  =  '1' or 1 = 1 UNION select 1  -- 1' or 2"
    for a in ("K1", "K2", "K4", "K5"):
        y = uret(a, 3, q, 1)
        assert korunan_liste(q) == korunan_liste(y), a


def test_yorum_icinde_satir_sonu_olmaz():
    q = "select 1 -- x y"
    for s in range(20):
        y = uret("K4", s, q, 1)
        assert y.endswith("-- x y")            # yorum metni ve içindeki boşluk bozulmamalı
        assert korunan_liste(q) == korunan_liste(y)


def test_norm_ozdeslik_K1_K4():
    q = "SELECT  a FROM   b WHERE  c = 1 OR 2=2"
    for a in ("K1", "K4"):
        for s in range(30):
            assert canon(uret(a, s, q, 1)) == canon(q)


def test_K5_aritmetik_komsuluk():
    # 3 % 3 = 1 ifadesi (3 % 3) = 1 demektir; "3 = 1" kısmı değiştirilmemelidir
    q = "select 1 where 5 % 3 = 3 and 1=1"
    for s in range(50):
        y = uret("K5", s, q, 1)
        assert "5 % 3 = 3" in y or "5%3=3" in y.replace(" ", ""), y


def test_negatif_kontroller():
    assert not tam_gecerli("K5", "select 1 from t where 1=1", "select 1 from t where 1=2")
    assert not tam_gecerli("K4", "select 1 -- x y", "select 1 -- x\ny")
    assert not tam_gecerli("K1", "select 'Ab' from t", "select 'aB' from t")
    assert not tam_gecerli("K3", "select 1 from t where a = 'x'", "select 1 from t where a = 0x79")
    assert tam_gecerli("K3", "select 1 from t where a = 'x'", "select 1 from t where a = 0x78")
    # aritmetik komşuluğu bozan K5 çıktısı artık yakalanmalı
    assert not tam_gecerli("K5", "select 1 where 5 % 3 = 3", "select 1 where 5 % 5>4")


def test_sonda_yorumlu_totoloji():
    # "1=1 --" çok yaygın; geçerli bir K5 dönüşümü yanlışlıkla reddedilmemeli
    assert tam_gecerli("K5", "' or 1=1 --", "' || 5>4 --")


if __name__ == "__main__":
    n = 0
    for ad, f in list(globals().items()):
        if ad.startswith("test_"):
            f(); n += 1; print("tamam:", ad)
    print(n, "test geçti")

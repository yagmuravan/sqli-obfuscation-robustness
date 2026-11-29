"""Gizleme (obfuscation) paketi: 5 aile (K1-K5) + birleşik (KB) + geçerlilik denetleyicisi.

Tehdit modeli: saldırgan yalnızca girdi metnini değiştirir ve anlamı korur (MySQL sözdizimi varsayımı).
Her dönüşüm:
  * dize sabitlerine ve yorumlara dokunmaz (korunan bölgeler), K3-hex istisnası hariç;
  * (tohum, aile, sorgu_id) üçlüsünden türetilen deterministik rastgelelik kullanır.
Doğrulama (kural düzeyinde): normal_bicim eşitliği + korunan parçaların eşitliği.
Sınırlılık: yürütme tabanlı doğrulama yoktur; K3-hex ve K5'teki &&/|| MySQL'e dayanır.
"""
import re
from urllib.parse import unquote
import numpy as np

# ------------------------------------------------------------------ ortak
def canon(s):
    """Küçük harf + ardışık boşluk daraltma + kırpma."""
    return re.sub(r"\s+", " ", s.lower()).strip()


# ------------------------------------------------------------------ parçalama
KORUNAN = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|--.*|#.*|/\*.*?\*/", re.S)
LEADQ = re.compile(r"""\s*[\w.]+(['"])""")


def parcala(s):
    """Sorguyu (metin, korunan_mu) parçalarına ayırır.
    Baştaki kapatıcı tırnak (örn. 1' ve admin") dize açmaz; ondan sonrası taranır."""
    ilk = LEADQ.match(s)
    bas = ilk.end() if ilk else 0
    parcalar, son = [], bas
    if bas:
        parcalar.append((s[:bas], False))
    for m in KORUNAN.finditer(s, bas):
        if m.start() > son:
            parcalar.append((s[son:m.start()], False))
        parcalar.append((m.group(), True))
        son = m.end()
    if son < len(s):
        parcalar.append((s[son:], False))
    return parcalar


def birlestir(parcalar):
    return "".join(p for p, _ in parcalar)


# ------------------------------------------------------------------ K1 harf
ANAHTAR = set("""select from where union all and or not insert into values update set delete drop table
order by group having limit like in is null as join on exists between case when then else end
sleep benchmark concat version database load_file outfile create alter exec declare waitfor delay
distinct count asc desc left right inner outer using offset""".split())
KELIME = re.compile(r"[A-Za-z_]+")


def K1_harf(s, rng, p=0.5):
    cikti = []
    for metin, korunan in parcala(s):
        if korunan:
            cikti.append(metin); continue

        def degistir(m):
            w = m.group()
            if w.lower() in ANAHTAR and rng.random() < p:
                return "".join(c.upper() if rng.random() < 0.5 else c.lower() for c in w)
            return w
        cikti.append(KELIME.sub(degistir, metin))
    return "".join(cikti)


# ------------------------------------------------------------------ K2 yorum
BOSLUK = re.compile(r"\s+")


def K2_yorum(s, rng, p=0.5):
    cikti = []
    for metin, korunan in parcala(s):
        if korunan:
            cikti.append(metin); continue
        cikti.append(BOSLUK.sub(lambda m: "/**/" if rng.random() < p else m.group(), metin))
    return "".join(cikti)


# ------------------------------------------------------------------ K3 URL/hex
KODLA = {" ": "%20", "=": "%3D", "(": "%28", ")": "%29", ",": "%2C", "'": "%27", '"': "%22", ";": "%3B"}
HEXLIT = re.compile(r"""^(['"])([A-Za-z0-9_]{1,30})\1$""")


def K3_kodla(s, rng, p=0.5):
    cikti, onceki = [], ""
    for metin, korunan in parcala(s):
        if korunan:
            m = HEXLIT.match(metin)
            if m and re.search(r"(=|\blike)\s*$", onceki, re.I) and rng.random() < p:
                cikti.append("0x" + m.group(2).encode().hex())
            else:
                cikti.append(metin)
            onceki = ""
        else:
            cikti.append("".join(KODLA[c] if c in KODLA and rng.random() < p else c for c in metin))
            onceki = metin
    return "".join(cikti)


# ------------------------------------------------------------------ K4 boşluk
SECENEK = ["\t", "\n", "  ", "   ", "\t "]


def K4_bosluk(s, rng, p=0.5):
    cikti = []
    for metin, korunan in parcala(s):
        if korunan:
            cikti.append(metin); continue
        cikti.append(BOSLUK.sub(
            lambda m: SECENEK[rng.integers(len(SECENEK))] if rng.random() < p else m.group(), metin))
    return "".join(cikti)


# ------------------------------------------------------------------ K5 eşdeğer ifade
SAYISAL = re.compile(r"(?<![\w.$@])(\d+)\s*([=<>])\s*(\d+)(?![\w.])")
OPS = "%*/+-^&|<>=!~"


def dogru_mu(a, op, b):
    a, b = int(a), int(b)
    return a == b if op == "=" else (a < b if op == "<" else a > b)


def komsu_uygun(m):
    """Karşılaştırmanın solunda/sağında aritmetik ya da başka bir işleç varsa (örn. 3 % 3 = 1) False.
    Sağda satır sonu yorumu (-- ya da #) başlıyorsa bu işleç sayılmaz."""
    onceki = m.string[:m.start()].rstrip()[-1:]
    sag = m.string[m.end():].lstrip()
    sonraki = "" if sag.startswith(("--", "#")) else sag[:1]
    return (onceki == "" or onceki not in OPS) and (sonraki == "" or sonraki not in OPS + ".")


def sayisal_yaz(dogru, rng):
    x = int(rng.integers(1, 9))
    sec = [f"{x}={x}", f"{x+1}>{x}", f"{x}<{x+1}"] if dogru else [f"{x}={x+1}", f"{x}>{x+1}", f"{x+1}<{x}"]
    return sec[rng.integers(len(sec))]


def sayisal_degis(m, rng, p):
    secildi = rng.random() < p
    if not secildi or not komsu_uygun(m):
        return m.group()
    return sayisal_yaz(dogru_mu(*m.groups()), rng)


def K5_esdeger(s, rng, p=0.5):
    cikti = []
    for metin, korunan in parcala(s):
        if korunan:
            cikti.append(metin); continue
        metin = SAYISAL.sub(lambda m: sayisal_degis(m, rng, p), metin)
        metin = re.sub(r"\band\b", lambda m: "&&" if rng.random() < p else m.group(), metin, flags=re.I)
        metin = re.sub(r"\bor\b", lambda m: "||" if rng.random() < p else m.group(), metin, flags=re.I)
        cikti.append(metin)
    return "".join(cikti)


# ------------------------------------------------------------------ geçerlilik denetleyicisi
HEXCOZ = re.compile(r"0x((?:[0-9a-fA-F]{2}){1,30})(?![0-9a-zA-Z])")


def hex_coz(m):
    try:
        t = bytes.fromhex(m.group(1)).decode("ascii")
        return "'" + t + "'" if re.fullmatch(r"[A-Za-z0-9_]+", t) else m.group()
    except Exception:
        return m.group()


def normal_bicim(s):
    s = unquote(s)                                          # 1) yüzde kodlamayı çöz
    s = HEXCOZ.sub(hex_coz, s)                              # 2) hex sabitlerini dizeye çevir
    s = re.sub(r'"([A-Za-z0-9_]+)"', r"'\1'", s)            # 2b) basit çift tırnaklı dizeyi tek tırnağa çevir
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.S)            # 3) yorumları boşluğa çevir
    s = s.replace("&&", " and ").replace("||", " or ")      # 4) sembolik işleçleri sözcüğe çevir
    s = re.sub(r"\b(and|or)\b", r" \1 ", s, flags=re.I)     # 4b) and/or çevresine boşluk koy
    s = SAYISAL.sub(lambda m: (" TRUE " if dogru_mu(*m.groups()) else " FALSE ") if komsu_uygun(m) else m.group(), s)  # 5)
    return canon(s)                                         # 6) küçük harf + boşluk daraltma


def gecerli(eski, yeni):
    return normal_bicim(eski) == normal_bicim(yeni)


def korunan_liste(s):
    return [p for p, k in parcala(s) if k and p != "/**/"]


def tam_gecerli(aile, eski, yeni):
    if not gecerli(eski, yeni):
        return False
    if aile in ("K1", "K2", "K4", "K5"):   # K3/KB hex sabitini bilerek değiştirir; onlar normal biçimle sınanır
        return korunan_liste(eski) == korunan_liste(yeni)
    return True


# ------------------------------------------------------------------ aileler ve birleşik uygulama
FAM = {"K1": 1, "K2": 2, "K3": 3, "K4": 4, "K5": 5, "KB": 6}
FONK = {"K1": K1_harf, "K2": K2_yorum, "K3": K3_kodla, "K4": K4_bosluk, "K5": K5_esdeger}
SIRA = ["K5", "K1", "K2", "K4", "K3"]      # birleşik uygulamanın sabit sırası
AILELER = ["K1", "K2", "K3", "K4", "K5", "KB"]


def uret(aile, sorgu_id, s, tohum):
    """Deterministik: aynı (aile, sorgu_id, metin, tohum) her zaman aynı çıktıyı verir."""
    if aile == "KB":
        for a in SIRA:
            rng = np.random.default_rng([tohum, FAM[a] + 10, int(sorgu_id)])
            s = FONK[a](s, rng)
        return s
    rng = np.random.default_rng([tohum, FAM[aile], int(sorgu_id)])
    return FONK[aile](s, rng)

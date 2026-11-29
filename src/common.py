"""Ortak yardımcılar: normalleştirme ve sızıntı anahtarları.

Üç anahtar düzeyi Taqi vd. (2026b, IJSSE 16(8), Bölüm 4.1) tanımına dayanır:
  exact    : ham metin
  near     : küçük harf + boşluk daraltma + her rakam -> 0 + tırnaklı dize -> tek yer tutucu
  template : near anahtarında her alfanümerik dizi -> tek belirteç; noktalama ve işleçler korunur

canon() ise A2'de tekilleştirme için kullanılan normalleştirmedir (küçük harf + boşluk daraltma).
Not: Taqi'nin "canonicalization" adımı JSON-bilinçlidir; bu çalışmada JSON yoktur, bu yüzden yalnızca
küçük harf ve boşluk daraltma uygulanır.
"""
import re

_WS = re.compile(r"\s+")
# Tırnaklı dize sabiti: '...' veya "..." (kaçışlı tırnaklar basitçe ele alınır)
_STR = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"")
_DIGIT = re.compile(r"[0-9]")
_ALNUM_RUN = re.compile(r"[^\W_]+|_+")  # alfanümerik (ve alt çizgi) koşusu


def canon(s: str) -> str:
    """A2 tekilleştirme normu: küçük harf + ardışık boşluk daraltma + kırpma."""
    return _WS.sub(" ", s.lower()).strip()


def near_key(s: str) -> str:
    """Yakın kopya anahtarı (Taqi 2026b)."""
    t = canon(s)
    t = _STR.sub("'S'", t)      # dize sabitleri tek yer tutucu
    t = _DIGIT.sub("0", t)      # her rakam -> 0
    return t


def template_key(s: str) -> str:
    """Şablon anahtarı (Taqi 2026b): near anahtarında her alfanümerik koşu -> 'a'."""
    return _ALNUM_RUN.sub("a", near_key(s))


def n_tokens(template: str) -> int:
    """Şablondaki alfanümerik belirteç ('a') sayısı."""
    return template.count("a")


def group_key(s: str) -> str:
    """Bölme grubu anahtarı (BU ÇALIŞMADAKİ UYARLAMA).

    Taqi (2026b) şablonu aynen kullanılır; tek istisna: şablon tek belirteçliyse ('a'),
    yani sorgu tek bir sözcükten oluşuyorsa, şablon yapı taşımadığı için grup olarak
    near anahtarına (sözcüğün kendisine) düşülür. Gerekçe: Sajid'de tek sözcüklü
    zararsız sorgular tek şablonda toplanıp verinin %15,5'ini tek gruba dönüştürüyor
    (4.765 satır); bu, bölmeyi dejenere ediyor.
    """
    t = template_key(s)
    return ("N:" + near_key(s)) if n_tokens(t) < 2 else ("T:" + t)

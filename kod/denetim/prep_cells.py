import re, hashlib
# =============================================================================
# 2.1 — Stopword listesi
# =============================================================================

# --------------------------- Türkçe işlevsel kelimeler ------------------------
# Bağlaçlar, zamirler, edatlar, yaygın yardımcı fiil çekimleri, zaman ifadeleri.
# (Türkçe stopword listeleri için yaygın pratik; ayrıca çok sık geçen ve sınıf
#  ayırt ediciliği olmayan kelimeler.)
STOPWORDS_TR = set([
    "ve", "ile", "için", "bu", "bir", "de", "da", "ki", "mi", "ne", "o",
    "ben", "sen", "biz", "siz", "onlar", "gibi", "çok", "her", "hiç",
    "olan", "daha", "en", "diye", "olarak", "kadar", "sonra", "önce",
    "ama", "fakat", "ancak", "ya", "veya", "ise", "şey", "şu", "bunu",
    "şuna", "ona", "buna", "şunu", "onu",
    "nın", "nin", "nun", "nün", "un", "ın", "ün",
    "ya", "ye", "yu", "yü",
    "da", "de", "ta", "te", "dan", "den", "tan", "ten",
    "la", "le", "yla", "yle",
    "dir", "dır", "dur", "dür", "tir", "tır", "tur", "tür",
    "mı", "mi", "mu", "mü", "muş", "miş", "müş", "sa", "se",
    "çünkü", "zira", "rağmen", "göre", "beri", "dolayı",
    "üzerine", "üzere", "yana", "karşı", "doğru",
    "arasında", "itibaren", "itibariyle", "bakımından", "yönünden",
    "ayrıca", "yalnız", "sadece", "yine", "yeniden",
    "tekrar", "hep", "hiçbir", "kimi", "bazı", "tüm", "hepsi",
    "birçok", "birkaç", "birçoğu", "bazıları",
    "bunlar", "şunlar", "kendisi", "kendileri", "birisi", "birileri",
    "herkes", "kimse", "hiçbiri", "tümü", "tamamı", "hepimiz",
    "hepiniz", "bunun", "şunun", "onun",
    "olduğu", "olduğunu", "olduklarını", "olduğundan",
    "ettiği", "ettiğini", "ediyor", "edecek",
    "yaptığı", "yaptığını", "yapıyor", "yapacak",
    "aldığı", "aldığını", "alıyor", "alacak",
    "verdiği", "verdiğini", "veriyor", "verecek",
    "geldiği", "geldiğini", "geliyor", "gelecek",
    "söylediği", "söylediğini", "söylüyor", "söyleyecek",
    "ifade", "belirten", "belirtti", "açıkladı", "söyledi",
    "kaydetti", "vurguladı", "katıldı", "şöyle",
    "bugün", "yarın", "dün", "şimdi", "an", "anda",
    "yıl", "ay", "gün", "saat", "dakika", "saniye",
    "hafta", "asır", "yüzyıl",
    "var", "yok",
])

# ------------------------- Web/biçimlendirme artıkları ------------------------
# YALNIZ Türkçede karşılığı olmayan, tartışmasız artıklar. Bu korpuslarda
# neredeyse hiç görülmüyor; liste bir güvenlik ağı olarak korunuyor.
# Buraya asla Türkçede anlamı olan bir kelime EKLENMEMELİDİR.
WEB_ARTIK = set([
    # HTML/CSS/JS yapı elemanları (Türkçede karşılığı yok)
    "html", "doctype", "noscript", "iframe", "javascript", "stylesheet",
    "colspan", "rowspan", "cellspacing", "cellpadding", "valign",
    "tbody", "thead", "tfoot", "nbsp", "href", "onclick",
    "blockquote", "textarea", "placeholder", "tabindex", "readonly",
    # Alan adı / protokol artıkları (URL temizliğinden sonra kalanlar)
    "http", "https", "www", "com", "org",
])

STOPWORDS_TR = STOPWORDS_TR | WEB_ARTIK

# Ön işleme "sürüm mührü" — S3 önbelleğinin geçerliliği buna göre kontrol edilir
STOPWORD_HASH = hashlib.md5("|".join(sorted(STOPWORDS_TR)).encode("utf-8")).hexdigest()[:12]

print(f"Stopword listesi: {len(STOPWORDS_TR)} kelime "
      f"({len(STOPWORDS_TR) - len(WEB_ARTIK)} Türkçe işlevsel + {len(WEB_ARTIK)} web artığı)")
print(f"Mühür (hash) = {STOPWORD_HASH}")

_KORUNMALI = {"top", "video", "net", "alt", "meta", "role", "form", "data", "link",
              "mark", "center", "style", "class", "block", "button", "font", "code",
              "name", "value", "title", "type", "source", "object", "base", "main",
              "img", "src", "color", "left", "right", "bottom", "middle", "auto"}
_kaza = _KORUNMALI & STOPWORDS_TR
if _kaza:
    print(f"!! UYARI: şu kelimeler silinecek ama Türkçede/bağlamda anlamlı olabilir: {sorted(_kaza)}")
else:
    print("✓ Sınıf ayırt edici olabilecek kelimeler (top, video, net, alt, meta, role…) "
          "listede DEĞİL — silinmiyorlar.")

# =============================================================================
# 2.2 — S1 (temel temizlik) ve S2 (Snowball gövdeleme)
# =============================================================================
import logging
import snowballstemmer
from html import unescape
logging.getLogger("zeyrek").setLevel(logging.ERROR)

MIN_KELIME_UZUNLUK = 2


def temel_temizlik(s):
    """S1: HTML/URL/sayı temizliği + üst-veri temizliği + stopword + min uzunluk."""
    if not isinstance(s, str):
        return ""

    # 1. HTML entity çöz (&amp; → &, &nbsp; → boşluk)
    try:
        s = unescape(s)
    except Exception:
        pass

    # 2. <script> ve <style> içeriğiyle birlikte sil
    s = re.sub(r"<script[^>]*>.*?</script>", " ", s, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"<style[^>]*>.*?</style>", " ", s, flags=re.IGNORECASE | re.DOTALL)

    # 3. HTML yorum bloklarını sil
    s = re.sub(r"<!--.*?-->", " ", s, flags=re.DOTALL)

    # 4. Tüm HTML tag'leri sil
    s = re.sub(r"<[^>]+>", " ", s)

    # 5. HTML entity kalıntı temizliği
    s = re.sub(r"&[a-z]+;", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"&#\d+;", " ", s)

    # 5b. ÜST-VERİ / KÜNYE TEMİZLİĞİ (sınıf sızıntısını önler — atlanmamalı).
    #     TRT-11'de "Kaynak:" künyesi 5 kategoride %35-74, 6 kategoride %0 →
    #     model konuyu değil künye varlığını öğreniyordu. Foto kredisi ve (AA)
    #     ajans etiketi de aynı türden üst-veridir. Tüm belgelere tek tip uygulanır.
    s = re.sub(r"[Kk]aynak\s*[:：\-]\s*[^\n]{0,80}", " ", s)
    s = re.sub(r"[Ff]oto(?:ğraf)?\s*[:：]\s*[^\n]{0,80}", " ", s)
    s = re.sub(r"\(\s*[Aa][Aa]\s*\)", " ", s)

    # 6. Türkçe-bilinçli küçük harf
    #    "İ".lower() -> i + U+0307 (birleşik nokta); 9. adımdaki filtre bu noktayı
    #    silince "İstanbul" -> "stanbul" oluyordu. Önce elle eşleyip sonra lower().
    s = s.replace("İ", "i").replace("I", "ı").lower()

    # 7. URL / e-posta / sayı
    s = re.sub(r"http\S+", " ", s)
    s = re.sub(r"www\.\S+", " ", s)
    s = re.sub(r"\S+@\S+", " ", s)
    s = re.sub(r"\b[\w\-]+\.(?:com|net|org|edu|gov|info|biz|co|tv|tr)"
               r"(?:\.[a-z]{2,3})?\b", " ", s)
    s = re.sub(r"\d+", " ", s)

    # 8. Apostroflu ekler (Türkiye'nin → türkiye)
    s = re.sub(r"[''`’‘][\w]+", " ", s)

    # 9. Türkçe alfabe dışı temizlik
    #    NOT: şapkalı harfler (â, î, û) burada boşluğa dönüşür; bu nedenle S3'te
    #    lemma seçilirken şapkasız biçim tercih edilir (bkz. 2.3).
    s = re.sub(r"[^a-zçğıöşü\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    # 10. Stopword + min uzunluk
    return " ".join(w for w in s.split()
                    if w not in STOPWORDS_TR and len(w) > MIN_KELIME_UZUNLUK)


snow = snowballstemmer.stemmer("turkish")

S2_MIN_KOK = 2          # kök bu uzunluktan kısaysa yüzey biçim korunur
S2_KORUMA  = True


def snowball_stem(s):
    """S2: Snowball Türkçe gövdeleme (S1 üstüne uygulanır).

    Kök `S2_MIN_KOK` karakterden kısa çıkarsa (aşırı gövdeleme) kelimenin kendisi
    korunur — token silinmez.
    """
    out = []
    for w in s.split():
        st = snow.stemWord(w)
        if len(st) > S2_MIN_KOK:
            out.append(st)
        elif S2_KORUMA:
            out.append(w)          # aşırı gövdeleme → yüzey biçime geri dön
    return " ".join(out)


# ---- Hızlı doğrulama ----
_t1 = "İstanbul'da İnternet ve İzmir'deki İngiltere temsilciliği. Kaynak: trthaber.com"
_o1 = temel_temizlik(_t1)
print(f"S1 testi : {_t1}\n       -> {_o1}")
assert "stanbul" not in _o1.split(), "Türkçe-İ dönüşümü çalışmıyor (İstanbul -> stanbul)!"
assert "istanbul" in _o1, "Türkçe-İ dönüşümü beklenen çıktıyı vermedi!"
assert "com" not in _o1.split(), "Çıplak alan adı temizliği çalışmıyor!"
print("  ✓ Türkçe-İ dönüşümü ve çıplak alan adı temizliği doğrulandı.")

_s2test = ["yeni", "iyi", "ise", "ama", "türkiye", "başkanı", "futbolcular"]
print("\nS2 (Snowball) davranışı — aşırı gövdeleme koruması "
      f"{'AÇIK' if S2_KORUMA else 'KAPALI'}:")
for w in _s2test:
    st = snow.stemWord(w)
    son = snowball_stem(w)
    isaret = "  ← kök çok kısa, yüzey biçim korundu" if len(st) <= S2_MIN_KOK else ""
    print(f"    {w:14s} kök='{st}'  →  S2='{son}'{isaret}")

_t2 = "Türkiye'nin Ankara'daki başkenti büyük bir şehirdir."
print(f"\nHam : {_t2}")
print(f"S1  : {temel_temizlik(_t2)}")
print(f"S2  : {snowball_stem(temel_temizlik(_t2))}")
# Cell 0.4 – Ghi hàm làm sạch dùng chung ra file preprocess.py (Colab và app cùng import)
import re, string
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_PUNCT = re.compile("[" + re.escape(string.punctuation) + "]")
_SHORT = re.compile(r"\b\w{1,2}\b")
_SPACE = re.compile(r"\s+")

def clean_text(text: str) -> str:
    """Tai tao cach lam sach cua bo du lieu cosmos98 (giu nguyen 99,82% van ban goc).
    Dung chung cho notebook Colab va app.py: from preprocess import clean_text
    """
    t = str(text).lower()
    t = _URL.sub(" ", t)
    t = _MENTION.sub(" ", t)
    t = t.replace("'", "")          # can't -> cant (dau nhay ASCII bi xoa, noi lien)
    t = _PUNCT.sub(" ", t)          # dau cau ASCII khac -> khoang trang
    t = _SHORT.sub(" ", t)          # bo tu 1-2 ky tu (is, to, it, no...)
    return _SPACE.sub(" ", t).strip()

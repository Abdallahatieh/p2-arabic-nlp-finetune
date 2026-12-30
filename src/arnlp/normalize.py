"""Arabic text normalization, shared by P2 (classification) and P3 (RAG)."""

import re
import unicodedata

_DIACRITICS = re.compile("[\u064b-\u0652\u0670]")  # harakat, shadda, sukun, dagger alif
_TATWEEL = "\u0640"  # the decorative stretch: جمـــيل
_ALEFS = re.compile("[\u0622\u0623\u0625\u0671]")  # آ أ إ ٱ


def normalize_ar(text: str, *, fold_taa: bool = False) -> str:
    """Make different spellings of the same Arabic word identical."""
    text = unicodedata.normalize("NFKC", text)  # converts presentation forms
    text = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    text = _ALEFS.sub("\u0627", text)  # all alef forms -> ا
    text = text.replace("\u0649", "\u064a")  # ى -> ي
    if fold_taa:
        text = text.replace("\u0629", "\u0647")  # ة -> ه
    return re.sub(r"\s+", " ", text).strip()

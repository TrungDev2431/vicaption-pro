"""Vietnamese text normalization, compound-word segmentation, and eval tokenization."""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

# Canonical Vietnamese tone tables for open vs. closed syllables (lowercase + uppercase)
_OPEN_OLD_TO_NEW_TONE_LOWER: dict[str, str] = {
    "oà": "òa",
    "oá": "óa",
    "oả": "ỏa",
    "oã": "õa",
    "oạ": "ọa",
    "oè": "òe",
    "oé": "óe",
    "oẻ": "ỏe",
    "oẽ": "õe",
    "oẹ": "ọe",
    "uỳ": "ùy",
    "uý": "úy",
    "uỷ": "ủy",
    "uỹ": "ũy",
    "uỵ": "ụy",
}
_OPEN_OLD_TO_NEW_TONE: dict[str, str] = {
    **_OPEN_OLD_TO_NEW_TONE_LOWER,
    **{k[0].upper() + k[1:]: v[0].upper() + v[1:] for k, v in _OPEN_OLD_TO_NEW_TONE_LOWER.items()},
    **{k.upper(): v.upper() for k, v in _OPEN_OLD_TO_NEW_TONE_LOWER.items()},
}

_TONE_INDEX_O: dict[str, int] = {
    "ò": 0,
    "ó": 1,
    "ỏ": 2,
    "õ": 3,
    "ọ": 4,
    "Ò": 0,
    "Ó": 1,
    "Ỏ": 2,
    "Õ": 3,
    "Ọ": 4,
}
_TONE_INDEX_U: dict[str, int] = {
    "ù": 0,
    "ú": 1,
    "ủ": 2,
    "ũ": 3,
    "ụ": 4,
    "Ù": 0,
    "Ú": 1,
    "Ủ": 2,
    "Ũ": 3,
    "Ụ": 4,
}
_VOWEL_TONES: dict[str, tuple[str, str, str, str, str]] = {
    "a": ("à", "á", "ả", "ã", "ạ"),
    "ă": ("ằ", "ắ", "ẳ", "ẵ", "ặ"),
    "â": ("ầ", "ấ", "ẩ", "ẫ", "ậ"),
    "e": ("è", "é", "ẻ", "ẽ", "ẹ"),
    "ê": ("ề", "ế", "ể", "ễ", "ệ"),
    "i": ("ì", "í", "ỉ", "ĩ", "ị"),
    "y": ("ỳ", "ý", "ỷ", "ỹ", "ỵ"),
    "A": ("À", "Á", "Ả", "Ã", "Ạ"),
    "Ă": ("Ằ", "Ắ", "Ẳ", "Ẵ", "Ặ"),
    "Â": ("Ầ", "Ấ", "Ẩ", "Ẫ", "Ậ"),
    "E": ("È", "É", "Ẻ", "Ẽ", "Ẹ"),
    "Ê": ("Ề", "Ế", "Ể", "Ễ", "Ệ"),
    "I": ("Ì", "Í", "Ỉ", "Ĩ", "Ị"),
    "Y": ("Ỳ", "Ý", "Ỷ", "Ỹ", "Ỵ"),
}

# Vietnamese alphabetic character class (explicitly excludes underscore '_' so segmented
# compounds like 'tòa_nhà' are still recognized as open syllables before '_').
_VI_ALPHA = (
    "a-zA-Z"
    "àáảãạăằắẳẵặâầấẩẫậđ"
    "èéẻẽẹêềếểễệ"
    "ìíỉĩị"
    "òóỏõọôồốổỗộơờớởỡợ"
    "ùúủũụưừứửữự"
    "ỳýỷỹỵ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐ"
    "ÈÉẺẼẸÊỀẾỂỄỆ"
    "ÌÍỈĨỊ"
    "ÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢ"
    "ÙÚỦŨỤƯỪỨỬỮỰ"
    "ỲÝỶỸỴ"
)

_QU_MISPLACED_RE = re.compile(r"([qQ])([ùúủũụÙÚỦŨỤ])([aăâeêiyAĂÂEÊIY])")
_CLOSED_O_TONE_RE = re.compile(rf"([òóỏõọÒÓỎÕỌ])([aeăAEĂ])(?=[{_VI_ALPHA}])")
_CLOSED_UYE_TONE_RE = re.compile(r"([ùúủũụÙÚỦŨỤ])([yY])([êÊ])")
_CLOSED_UY_TONE_RE = re.compile(rf"([ùúủũụÙÚỦŨỤ])([yY])(?=[{_VI_ALPHA}])")
_OPEN_OLD_TONE_RE = re.compile(
    rf"(?<![qQ])({'|'.join(_OPEN_OLD_TO_NEW_TONE.keys())})(?![{_VI_ALPHA}])"
)
_HAS_ALPHA_RE = re.compile(rf"[{_VI_ALPHA}]")

_PUNCT_SPACE_RE = re.compile(r"([,.;:!?()\[\]\"'])")
_MULTI_SPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?)\]])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([(\[])\s+")
_EVAL_STRIP_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)

# Deterministic fallback compound lexicon for common image-captioning Vietnamese terms
_FALLBACK_COMPOUNDS: tuple[str, ...] = tuple(
    sorted(
        {
            "người đàn ông",
            "người phụ nữ",
            "đứa trẻ",
            "trẻ em",
            "em bé",
            "cầu thủ",
            "vận động viên",
            "bóng đá",
            "bóng rổ",
            "bóng chuyền",
            "bóng chày",
            "quần vợt",
            "sân cỏ",
            "sân vận động",
            "bãi biển",
            "bầu trời",
            "mặt trời",
            "mặt biển",
            "đường phố",
            "giao thông",
            "vỉa hè",
            "tòa nhà",
            "công viên",
            "nhà hàng",
            "siêu thị",
            "bàn ăn",
            "phòng khách",
            "phòng ngủ",
            "xe đạp",
            "xe máy",
            "xe buýt",
            "ô tô",
            "xe hơi",
            "xe tải",
            "tàu hỏa",
            "máy bay",
            "con chó",
            "chú chó",
            "con mèo",
            "chú mèo",
            "con ngựa",
            "con chim",
            "con voi",
            "con bò",
            "con cừu",
            "con gấu",
            "quần áo",
            "áo khoác",
            "áo phông",
            "áo sơ mi",
            "áo dài",
            "giày thể thao",
            "mũ bảo hiểm",
            "kính râm",
            "túi xách",
            "màu xanh",
            "màu đỏ",
            "màu vàng",
            "màu trắng",
            "màu đen",
            "màu cam",
            "màu nâu",
            "màu hồng",
            "xanh dương",
            "xanh lá",
            "bên trái",
            "bên phải",
            "phía trước",
            "phía sau",
            "ở giữa",
            "xung quanh",
            "cây xanh",
            "hoa lá",
            "bông hoa",
            "núi non",
            "dòng sông",
            "mặt nước",
            "cốc cà phê",
            "bát phở",
            "đĩa thức ăn",
            "bánh mì",
            "điện thoại",
            "máy tính",
            "sách vở",
            "đang chơi",
            "đang chạy",
            "đang đứng",
            "đang ngồi",
            "đang đi",
            "đang ăn",
            "đang bơi",
            "đang bay",
            "một nhóm",
            "chụp ảnh",
            "chơi đùa",
            "tham gia",
            "trận đấu",
            "cảnh đẹp",
            "hoàng hôn",
            "bình minh",
            "thành phố",
            "nông thôn",
            "cửa hàng",
            "chợ đêm",
            "biển báo",
            "đèn giao thông",
            "ván trượt",
            "tuyết trắng",
            "đồ ăn",
            "thức uống",
            "hành khách",
            "nhân viên",
            "học sinh",
            "sinh viên",
            "gia đình",
            "bạn bè",
        },
        key=lambda s: (-len(s.split()), -len(s)),
    )
)

_PYVI_CHECKED = False
_PYVI_TOKENIZE_FN = None


def _get_pyvi_tokenize():
    global _PYVI_CHECKED, _PYVI_TOKENIZE_FN
    if not _PYVI_CHECKED:
        _PYVI_CHECKED = True
        try:
            from pyvi import ViTokenizer  # type: ignore[import-untyped]

            # Smoke test to ensure pyvi works under the active Python/sklearn versions
            _ = ViTokenizer.tokenize("cầu thủ đang chơi bóng đá")
            _PYVI_TOKENIZE_FN = ViTokenizer.tokenize
        except Exception:
            _PYVI_TOKENIZE_FN = None
    return _PYVI_TOKENIZE_FN


def using_pyvi() -> bool:
    """Return True if pyvi ViTokenizer is available and functional."""
    return _get_pyvi_tokenize() is not None


def fix_vietnamese_tone_placement(text: str) -> str:
    """Fix misplaced Vietnamese tone marks on closed syllables, 'qu-' clusters, and open syllables.

    Rules enforced:
    1. 'qu' is an onset consonant cluster: tone never sits on 'u' ('qùy' -> 'quỳ', 'qủa' -> 'quả').
    2. Closed syllables ending with a coda keep tone on the nucleus vowel ('ngòai' -> 'ngoài',
       'hòan' -> 'hoàn', 'khóac' -> 'khoác', 'lọai' -> 'loại', 'khụyu' -> 'khuỵu', 'búyt' -> 'buýt').
    3. Open syllables without 'q' onset normalize consistently ('hoà' -> 'hòa', 'thuỷ' -> 'thủy'),
       including before compound underscores ('toà_nhà' -> 'tòa_nhà').
    """
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    out = _QU_MISPLACED_RE.sub(
        lambda m: (
            f"{m.group(1)}{'U' if m.group(2).isupper() else 'u'}"
            f"{_VOWEL_TONES[m.group(3)][_TONE_INDEX_U[m.group(2)]]}"
        ),
        out,
    )
    out = _CLOSED_O_TONE_RE.sub(
        lambda m: (
            f"{'O' if m.group(1).isupper() else 'o'}"
            f"{_VOWEL_TONES[m.group(2)][_TONE_INDEX_O[m.group(1)]]}"
        ),
        out,
    )
    out = _CLOSED_UYE_TONE_RE.sub(
        lambda m: (
            f"{'U' if m.group(1).isupper() else 'u'}{m.group(2)}"
            f"{_VOWEL_TONES[m.group(3)][_TONE_INDEX_U[m.group(1)]]}"
        ),
        out,
    )
    out = _CLOSED_UY_TONE_RE.sub(
        lambda m: (
            f"{'U' if m.group(1).isupper() else 'u'}"
            f"{_VOWEL_TONES[m.group(2)][_TONE_INDEX_U[m.group(1)]]}"
        ),
        out,
    )
    out = _OPEN_OLD_TONE_RE.sub(lambda m: _OPEN_OLD_TO_NEW_TONE[m.group(1)], out)
    return out


def _apply_tone_style(text: str) -> str:
    return fix_vietnamese_tone_placement(text)


def count_caption_words(text: str) -> int:
    """Count meaningful alphanumeric/Vietnamese syllable tokens in a caption."""
    if not text:
        return 0
    cleaned = _EVAL_STRIP_RE.sub(" ", unicodedata.normalize("NFC", text))
    return sum(1 for tok in cleaned.split() if _HAS_ALPHA_RE.search(tok))


def is_valid_caption(text: str, min_words: int = 3) -> bool:
    """Return True if caption has at least `min_words` alphabetic Vietnamese/Latin tokens."""
    return count_caption_words(text) >= max(1, int(min_words))


def normalize_vietnamese_text(text: str, lowercase: bool = True, keep_punct: bool = True) -> str:
    """Normalize Vietnamese text to Unicode NFC with consistent tones and spacing."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    if lowercase:
        out = out.lower()
    out = _apply_tone_style(out)
    out = out.replace("\u200b", " ").replace("\ufeff", " ").replace("\xa0", " ")
    if keep_punct:
        out = _PUNCT_SPACE_RE.sub(r" \1 ", out)
    else:
        out = _EVAL_STRIP_RE.sub(" ", out)
    out = _MULTI_SPACE_RE.sub(" ", out).strip()
    return out


def _fallback_segment(text: str) -> str:
    tokens = text.split()
    n = len(tokens)
    result: list[str] = []
    # Index fallback compounds by first syllable for O(n) greedy longest match
    index: dict[str, list[tuple[str, ...]]] = {}
    for phrase in _FALLBACK_COMPOUNDS:
        parts = tuple(phrase.split())
        index.setdefault(parts[0], []).append(parts)

    i = 0
    while i < n:
        candidates = index.get(tokens[i])
        matched = False
        if candidates:
            for parts in candidates:
                m = len(parts)
                if i + m <= n and tuple(tokens[i : i + m]) == parts:
                    result.append("_".join(parts))
                    i += m
                    matched = True
                    break
        if not matched:
            result.append(tokens[i])
            i += 1
    return " ".join(result)


def segment_vietnamese_words(text: str) -> str:
    """Segment Vietnamese compound words using pyvi, with deterministic pure-Python fallback."""
    norm = normalize_vietnamese_text(text, lowercase=True, keep_punct=True)
    if not norm:
        return ""
    pyvi_fn = _get_pyvi_tokenize()
    if pyvi_fn is not None:
        try:
            segmented = pyvi_fn(norm)
            return _MULTI_SPACE_RE.sub(" ", unicodedata.normalize("NFC", segmented)).strip()
        except Exception:
            pass
    return _fallback_segment(norm)


def detokenize_vietnamese(text: str) -> str:
    """Convert segmented or token-joined Vietnamese text back to natural readable form."""
    if not text:
        return ""
    out = fix_vietnamese_tone_placement(unicodedata.normalize("NFC", text).replace("_", " "))
    out = _MULTI_SPACE_RE.sub(" ", out).strip()
    out = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", out)
    out = _SPACE_AFTER_OPEN_RE.sub(r"\1", out)
    return out


def tokenize_for_eval(
    text: str,
    mode: Literal["syllable", "word"] = "syllable",
) -> list[str]:
    """Canonical tokenization used identically for ALL models during BLEU/CIDEr/ROUGE eval."""
    clean = detokenize_vietnamese(text)
    if mode == "word":
        seg = segment_vietnamese_words(clean)
        seg_no_punct = _EVAL_STRIP_RE.sub(" ", seg.replace("_", "XYUNDERSCOREXY"))
        seg_no_punct = _MULTI_SPACE_RE.sub(" ", seg_no_punct).strip()
        return [tok.replace("XYUNDERSCOREXY", "_") for tok in seg_no_punct.split() if tok]
    norm = normalize_vietnamese_text(clean, lowercase=True, keep_punct=False)
    return [tok for tok in norm.split() if tok]

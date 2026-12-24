"""Dual Vietnamese Tokenizers: ViWordTokenizer (pyvi/fallback) & ViSubwordTokenizer (BPE/HF)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from vicaption.contracts.interfaces import BaseTokenizer
from vicaption.contracts.types import (
    BOS_ID,
    BOS_TOKEN,
    EOS_ID,
    EOS_TOKEN,
    PAD_ID,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    UNK_ID,
    UNK_TOKEN,
)
from vicaption.utils.text_vn import (
    detokenize_vietnamese,
    normalize_vietnamese_text,
    segment_vietnamese_words,
)


class ViWordTokenizer(BaseTokenizer):
    """Word-level Vietnamese tokenizer built on compound-word segmentation."""

    def __init__(self, vocab: dict[str, int] | None = None) -> None:
        if vocab is None:
            vocab = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        self._token_to_id: dict[str, int] = dict(vocab)
        self._ensure_special_tokens()
        self._id_to_token: dict[int, str] = {i: t for t, i in self._token_to_id.items()}

    def _ensure_special_tokens(self) -> None:
        assert self._token_to_id.get(PAD_TOKEN) == PAD_ID
        assert self._token_to_id.get(BOS_TOKEN) == BOS_ID
        assert self._token_to_id.get(EOS_TOKEN) == EOS_ID
        assert self._token_to_id.get(UNK_TOKEN) == UNK_ID

    @property
    def vocab_size(self) -> int:
        return len(self._token_to_id)

    def fit(
        self,
        texts: list[str],
        min_freq: int = 1,
        max_vocab_size: int = 12000,
    ) -> ViWordTokenizer:
        counter: Counter[str] = Counter()
        for t in texts:
            seg = segment_vietnamese_words(t)
            counter.update(seg.split())

        vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        for tok, freq in counter.most_common():
            if freq < min_freq or tok in vocab:
                continue
            if len(vocab) >= max_vocab_size:
                break
            vocab[tok] = len(vocab)
        self._token_to_id = vocab
        self._id_to_token = {i: t for t, i in vocab.items()}
        return self

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: int | None = None,
    ) -> list[int]:
        seg = segment_vietnamese_words(text)
        tokens = seg.split()
        ids = [self._token_to_id.get(tok, UNK_ID) for tok in tokens]
        if add_special_tokens:
            if max_length is not None and len(ids) > max_length - 2:
                ids = ids[: max(0, max_length - 2)]
            ids = [BOS_ID, *ids, EOS_ID]
        elif max_length is not None:
            ids = ids[:max_length]
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        tokens: list[str] = []
        for idx in token_ids:
            if skip_special_tokens:
                if idx == EOS_ID:
                    break
                if idx in {PAD_ID, BOS_ID}:
                    continue
            tok = self._id_to_token.get(int(idx), UNK_TOKEN)
            if skip_special_tokens and tok == UNK_TOKEN:
                continue
            tokens.append(tok)
        return detokenize_vietnamese(" ".join(tokens))

    def id_to_token(self, token_id: int) -> str:
        tok = self._id_to_token.get(int(token_id), UNK_TOKEN)
        return tok.replace("_", " ")

    def save(self, path: str | Path) -> None:
        p = Path(path)
        if p.suffix == ".json":
            target = p
            target.parent.mkdir(parents=True, exist_ok=True)
        else:
            p.mkdir(parents=True, exist_ok=True)
            target = p / "word_vocab.json"
        payload = {"type": "vi_word", "vocab": self._token_to_id}
        with target.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> ViWordTokenizer:
        p = Path(path)
        target = p if p.suffix == ".json" else p / "word_vocab.json"
        with target.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        vocab = {str(k): int(v) for k, v in payload["vocab"].items()}
        return cls(vocab=vocab)


class ViSubwordTokenizer(BaseTokenizer):
    """Subword BPE tokenizer trained locally via `tokenizers` or wrapping HF AutoTokenizer."""

    def __init__(
        self,
        backend: str = "bpe",
        bpe_tokenizer=None,
        hf_tokenizer=None,
        requires_word_seg: bool = False,
    ) -> None:
        self.backend = backend
        self._bpe = bpe_tokenizer
        self._hf = hf_tokenizer
        self.requires_word_seg = requires_word_seg

    @classmethod
    def train_bpe(
        cls,
        texts: list[str],
        vocab_size: int = 8000,
        min_freq: int = 2,
    ) -> ViSubwordTokenizer:
        from tokenizers import Tokenizer
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel
        from tokenizers.trainers import BpeTrainer

        norm_texts = [normalize_vietnamese_text(t, lowercase=True, keep_punct=True) for t in texts]
        tok = Tokenizer(BPE(unk_token=UNK_TOKEN))
        tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tok.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_freq,
            special_tokens=list(SPECIAL_TOKENS),
        )
        tok.train_from_iterator(norm_texts, trainer=trainer)
        assert tok.token_to_id(PAD_TOKEN) == PAD_ID
        assert tok.token_to_id(BOS_TOKEN) == BOS_ID
        assert tok.token_to_id(EOS_TOKEN) == EOS_ID
        assert tok.token_to_id(UNK_TOKEN) == UNK_ID
        return cls(backend="bpe", bpe_tokenizer=tok, requires_word_seg=False)

    @classmethod
    def from_pretrained(cls, model_name_or_path: str) -> ViSubwordTokenizer:
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(model_name_or_path)
        if hf_tok.pad_token is None:
            hf_tok.pad_token = hf_tok.eos_token
        lower_name = model_name_or_path.lower()
        needs_seg = "phobert" in lower_name or "bartpho-word" in lower_name
        return cls(backend="hf", hf_tokenizer=hf_tok, requires_word_seg=needs_seg)

    @property
    def vocab_size(self) -> int:
        if self.backend == "bpe":
            return int(self._bpe.get_vocab_size())
        return int(len(self._hf))

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: int | None = None,
    ) -> list[int]:
        clean = normalize_vietnamese_text(text, lowercase=True, keep_punct=True)
        if self.requires_word_seg:
            clean = segment_vietnamese_words(clean)
        if self.backend == "bpe":
            ids = list(self._bpe.encode(clean).ids)
            if add_special_tokens:
                if max_length is not None and len(ids) > max_length - 2:
                    ids = ids[: max(0, max_length - 2)]
                ids = [BOS_ID, *ids, EOS_ID]
            elif max_length is not None:
                ids = ids[:max_length]
            return ids
        ids = list(
            self._hf.encode(
                clean,
                add_special_tokens=add_special_tokens,
                truncation=max_length is not None,
                max_length=max_length,
            )
        )
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        if self.backend == "bpe":
            cleaned: list[int] = []
            for idx in token_ids:
                if skip_special_tokens:
                    if idx == EOS_ID:
                        break
                    if idx in {PAD_ID, BOS_ID, UNK_ID}:
                        continue
                cleaned.append(int(idx))
            return detokenize_vietnamese(self._bpe.decode(cleaned, skip_special_tokens=False))
        return detokenize_vietnamese(
            self._hf.decode(token_ids, skip_special_tokens=skip_special_tokens)
        )

    def id_to_token(self, token_id: int) -> str:
        if self.backend == "bpe":
            tok = self._bpe.id_to_token(int(token_id))
            if tok is None:
                return UNK_TOKEN
            return self._bpe.decode([int(token_id)], skip_special_tokens=False).strip() or tok
        return self._hf.decode([int(token_id)], skip_special_tokens=False).strip() or str(token_id)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        meta = {"type": "vi_subword", "backend": self.backend, "requires_word_seg": self.requires_word_seg}
        with (p / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        if self.backend == "bpe":
            self._bpe.save(str(p / "tokenizer.json"))
        else:
            self._hf.save_pretrained(str(p))

    @classmethod
    def load(cls, path: str | Path) -> ViSubwordTokenizer:
        p = Path(path)
        meta_path = p / "meta.json"
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            backend = meta.get("backend", "bpe")
            requires_word_seg = bool(meta.get("requires_word_seg", False))
        else:
            backend = "bpe" if (p / "tokenizer.json").exists() else "hf"
            requires_word_seg = False

        if backend == "bpe":
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(p / "tokenizer.json"))
            return cls(backend="bpe", bpe_tokenizer=tok, requires_word_seg=requires_word_seg)
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(str(p))
        return cls(backend="hf", hf_tokenizer=hf_tok, requires_word_seg=requires_word_seg)


def load_tokenizer(path: str | Path) -> BaseTokenizer:
    """Auto-detect and load either ViWordTokenizer or ViSubwordTokenizer."""
    p = Path(path)
    if p.suffix == ".json" or (p / "word_vocab.json").exists():
        return ViWordTokenizer.load(p)
    return ViSubwordTokenizer.load(p)

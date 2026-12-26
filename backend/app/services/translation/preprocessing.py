"""IndicTrans2 language mapping and preprocessing utilities.

Uses ``IndicTransToolkit.processor.IndicProcessor`` when available (e.g. on
Linux/macOS where prebuilt wheels exist). On Windows without MSVC Build Tools,
falls back transparently to a pure-Python equivalent built on the same
underlying libraries (``indic-nlp-library-itt``, ``sacremoses``, and ``regex``)
matching the official IndicTrans2 preprocessing/postprocessing contract.
"""

from __future__ import annotations

from queue import Queue
import re as stdlib_re
import unicodedata
from typing import Literal

LanguageCode = Literal["en", "ne"]
ModelDirection = Literal["en-indic", "indic-en"]

# FLORES-200 language tags verified in checkpoint tokenization_indictrans.py
FLORES_TAGS: dict[str, str] = {
    "en": "eng_Latn",
    "ne": "npi_Deva",
}

FLORES_TO_ISO: dict[str, str] = {
    "eng_Latn": "en",
    "npi_Deva": "ne",
}

DIRECTION_MAP: dict[tuple[str, str], ModelDirection] = {
    ("en", "ne"): "en-indic",
    ("ne", "en"): "indic-en",
}

_DEVANAGARI_DIGITS_MAP = str.maketrans("०१२३४५६७८९", "0123456789")


def resolve_direction(source_language: str, target_language: str) -> ModelDirection:
    """Validate and resolve the IndicTrans2 checkpoint direction."""
    if source_language not in FLORES_TAGS:
        raise ValueError(f"Unsupported source language: '{source_language}'.")
    if target_language not in FLORES_TAGS:
        raise ValueError(f"Unsupported target language: '{target_language}'.")
    if source_language == target_language:
        raise ValueError("source_language and target_language must be different.")

    direction = DIRECTION_MAP.get((source_language, target_language))
    if direction is None:
        raise ValueError(
            f"Unsupported translation direction: '{source_language}' -> '{target_language}'."
        )
    return direction


def get_flores_tag(language: str) -> str:
    """Return the FLORES-200 language tag used by IndicTrans2."""
    if language not in FLORES_TAGS:
        raise ValueError(f"Unsupported language code: '{language}'.")
    return FLORES_TAGS[language]


_SENTENCE_BOUNDARY_RE = stdlib_re.compile(r"(?<=[.!?।])\s+")
_LONG_LINE_CHAR_THRESHOLD = 280


def normalize_input_text(text: str) -> str:
    """Apply safe Unicode NFC and whitespace normalization without altering meaning."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ")
    return normalized.strip()


def split_paragraph_sentences(
    paragraph: str,
    max_chunk_chars: int = _LONG_LINE_CHAR_THRESHOLD,
) -> list[str]:
    """Split only long single-line paragraphs at sentence boundaries to avoid 256-token truncation."""
    cleaned = paragraph.strip()
    if not cleaned or len(cleaned) <= max_chunk_chars:
        return [cleaned] if cleaned else []

    sentences = [s.strip() for s in _SENTENCE_BOUNDARY_RE.split(cleaned) if s.strip()]
    if len(sentences) <= 1:
        return [cleaned]

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if not current:
            current = sentence
        elif len(current) + 1 + len(sentence) <= max_chunk_chars:
            current = f"{current} {sentence}"
        else:
            chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def split_text_segments(text: str) -> list[str]:
    """Split input text into clean non-empty lines while preserving order."""
    return [line.strip() for line in normalize_input_text(text).splitlines() if line.strip()]


def build_translation_batches(
    text: str,
    max_chunk_chars: int = _LONG_LINE_CHAR_THRESHOLD,
) -> tuple[list[str], list[int]]:
    """Return flattened sentence chunks and chunk counts per original paragraph."""
    paragraphs = split_text_segments(text)
    chunks: list[str] = []
    counts: list[int] = []
    for paragraph in paragraphs:
        para_chunks = split_paragraph_sentences(paragraph, max_chunk_chars=max_chunk_chars)
        if para_chunks:
            chunks.extend(para_chunks)
            counts.append(len(para_chunks))
    return chunks, counts


def reassemble_paragraphs(translations: list[str], counts: list[int]) -> str:
    """Rejoin sentence chunks back into their original paragraph structure."""
    paragraphs: list[str] = []
    cursor = 0
    for count in counts:
        group = [t.strip() for t in translations[cursor : cursor + count] if t.strip()]
        cursor += count
        if group:
            paragraphs.append(" ".join(group))
    return "\n".join(paragraphs).strip()


class PurePythonIndicProcessor:
    """Pure-Python equivalent of IndicTransToolkit's IndicProcessor for EN <-> NE."""

    def __init__(self, inference: bool = True) -> None:
        import regex as re
        from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
        from indicnlp.tokenize import indic_detokenize, indic_tokenize
        from indicnlp.transliterate.unicode_transliterate import (
            UnicodeIndicTransliterator,
        )
        from sacremoses import MosesDetokenizer, MosesPunctNormalizer, MosesTokenizer

        self.inference = inference
        self._re = re
        self._indic_tokenize = indic_tokenize
        self._indic_detokenize = indic_detokenize
        self._normalizer_factory = IndicNormalizerFactory()
        self._en_tok = MosesTokenizer(lang="en")
        self._en_normalizer = MosesPunctNormalizer()
        self._en_detok = MosesDetokenizer(lang="en")
        self._xliterator = UnicodeIndicTransliterator()
        self._placeholder_maps: Queue[dict[str, str]] = Queue()

        self._multispace_re = re.compile(r"[ ]{2,}")
        self._digit_space_percent_re = re.compile(r"(\d) %")
        self._double_quot_punc_re = re.compile(r'"([,\.]+)')
        self._digit_nbsp_digit_re = re.compile(r"(\d)\u00a0(\d)")
        self._end_bracket_space_punc_re = re.compile(r"\) ([\.!:?;,])")

        self._url_re = re.compile(
            r"\b(?<![\w/.])(?:(?:https?|ftp)://)?(?:(?:[\w-]+\.)+(?!\.))(?:[\w/\-?#&=%.]+)+(?!\.\w+)\b"
        )
        self._numeral_re = re.compile(
            r"(?<!\d)(?:\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|~?\d+\.?\d*\s?%?\s?-?\s?~?\d+\.?\d*\s?%|~?\d+%|\d+[-\/.,:']\d+[-\/.,:'+]\d+(?:\.\d+)?|\d+[-\/.:'+]\d+(?:\.\d+)?)(?!\d)"
        )
        self._short_time_re = re.compile(r"^\d{1,2}:\d{2}$")
        self._url_scheme_re = re.compile(r"^(?:https?|ftp)://", re.IGNORECASE)
        self._ascii_letter_re = re.compile(r"[A-Za-z]")
        self._email_re = re.compile(
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
        )
        self._other_re = re.compile(r"[A-Za-z0-9]*[#|@]\w+")

        self._punc_replacements = [
            (re.compile(r"\r"), ""),
            (re.compile(r"\(\s*"), "("),
            (re.compile(r"\s*\)"), ")"),
            (re.compile(r"\s:\s?"), ":"),
            (re.compile(r"\s;\s?"), ";"),
            (re.compile(r"[`´‘‚’]"), "'"),
            (re.compile(r"[„“”«»]"), '"'),
            (re.compile(r"[–—]"), "-"),
            (re.compile(r"\.\.\."), "..."),
            (re.compile(r"\u00a0%"), "%"),
            (re.compile(r"nº\u00a0"), "nº "),
            (re.compile(r"\u00a0ºC"), " ºC"),
            (re.compile(r"\u00a0[?!;]"), lambda m: m.group(0).strip()),
            (re.compile(r",\u00a0"), ", "),
        ]
        self._indic_failure_cases = (
            "आईडी",
            "आई . डी . ",
            "आई . डी .",
            "आई. डी. ",
            "आई. डी.",
            "आय. डी. ",
            "आय. डी.",
            "आइ. डी. ",
            "आइ. डी.",
            "ऐटि",
            "आयडी",
            "ऐडि",
            "आइडि",
        )

    def _punc_norm(self, text: str) -> str:
        for pattern, repl in self._punc_replacements:
            text = pattern.sub(repl, text)
        text = self._multispace_re.sub(" ", text)
        text = self._end_bracket_space_punc_re.sub(r")\1", text)
        text = self._digit_space_percent_re.sub(r"\1%", text)
        text = self._double_quot_punc_re.sub(r'\1"', text)
        text = self._digit_nbsp_digit_re.sub(r"\1.\2", text)
        return text.strip()

    def _wrap_with_placeholders(self, text: str) -> str:
        serial_no = 1
        entity_map: dict[str, str] = {}
        patterns = (self._email_re, self._url_re, self._numeral_re, self._other_re)

        for pattern in patterns:
            for match in sorted(set(pattern.findall(text)), key=len, reverse=True):
                if pattern is self._url_re:
                    if len(match.replace(".", "")) < 4:
                        continue
                    # Do not treat pure decimal/version numbers (e.g. '848.86' inside '8,848.86'
                    # or '49.99') as URLs; let _numeral_re protect them intact.
                    if not self._url_scheme_re.search(match) and not self._ascii_letter_re.search(match):
                        continue
                if pattern is self._numeral_re:
                    compact_len = len(match.replace(" ", "").replace(".", "").replace(":", ""))
                    if compact_len < 4 and not self._short_time_re.match(match):
                        continue

                placeholder = f"<ID{serial_no}>"
                for variant in (
                    f"<ID{serial_no}>",
                    f"< ID{serial_no} >",
                    f"[ID{serial_no}]",
                    f"[ ID{serial_no} ]",
                    f"[ID {serial_no}]",
                    f"<ID{serial_no}]",
                    f"< ID{serial_no}]",
                    f"<ID{serial_no} ]",
                    f"<id{serial_no}>",
                    f"< id{serial_no} >",
                    f"[id{serial_no}]",
                    f"[ id{serial_no} ]",
                    f"[id {serial_no}]",
                    f"<id{serial_no}]",
                    f"< id{serial_no}]",
                    f"<id{serial_no} ]",
                ):
                    entity_map[variant] = match

                for indic_case in self._indic_failure_cases:
                    for variant in (
                        f"<{indic_case}{serial_no}>",
                        f"< {indic_case}{serial_no} >",
                        f"< {indic_case} {serial_no} >",
                        f"<{indic_case} {serial_no}]",
                        f"< {indic_case} {serial_no} ]",
                        f"[{indic_case}{serial_no}]",
                        f"[{indic_case} {serial_no}]",
                        f"[ {indic_case}{serial_no} ]",
                        f"[ {indic_case} {serial_no} ]",
                        f"{indic_case} {serial_no}",
                        f"{indic_case}{serial_no}",
                    ):
                        entity_map[variant] = match

                text = text.replace(match, placeholder)
                serial_no += 1

        text = self._re.sub(r"\s+", " ", text).replace(">/", ">").replace("]/", "]")
        self._placeholder_maps.put(entity_map)
        return text

    def _preprocess_one(
        self,
        sentence: str,
        src_lang: str,
        tgt_lang: str,
        normalizer,
    ) -> str:
        iso_lang = FLORES_TO_ISO.get(src_lang, "hi")
        script_part = src_lang.split("_")[1]
        do_transliterate = script_part not in {"Arab", "Aran", "Olck", "Mtei", "Latn"}

        sent = self._punc_norm(sentence)
        sent = sent.translate(_DEVANAGARI_DIGITS_MAP)
        if self.inference:
            sent = self._wrap_with_placeholders(sent)

        if iso_lang == "en":
            normed = self._en_normalizer.normalize(sent.strip())
            processed = " ".join(self._en_tok.tokenize(normed, escape=False))
        else:
            normed = normalizer.normalize(sent.strip())
            tokens = self._indic_tokenize.trivial_tokenize(normed, iso_lang)
            joined = " ".join(tokens)
            if do_transliterate:
                processed = self._xliterator.transliterate(joined, iso_lang, "hi")
                processed = processed.replace(" ् ", "्")
            else:
                processed = joined

        return f"{src_lang} {tgt_lang} {processed.strip()}"

    def reset_state(self) -> None:
        """Discard any pending entity placeholder maps from aborted batches."""
        while not self._placeholder_maps.empty():
            self._placeholder_maps.get_nowait()

    def _get_safe_normalizer(self, iso_code: str):
        normalizer = self._normalizer_factory.get_normalizer(iso_code)
        # Work around indic-nlp-library-itt's double-escaped visarga_pattern bug
        # (r'([\\u0900-\\u097f]):' -> r'\\1\u0903'), which corrupts ASCII '0-9:', 'f:',
        # and 'u:' (e.g. '3:00' -> '\1ः00') instead of matching Devanagari letters.
        visarga_pat = getattr(normalizer, "visarga_pattern", None)
        if visarga_pat is not None and visarga_pat.pattern == r"([\\u0900-\\u097f]):":
            normalizer.visarga_pattern = self._re.compile(r"(?!x)x")
        return normalizer

    def preprocess_batch(
        self,
        batch: list[str],
        src_lang: str,
        tgt_lang: str,
    ) -> list[str]:
        self.reset_state()
        normalizer = None
        if src_lang != "eng_Latn":
            iso_code = FLORES_TO_ISO.get(src_lang, "hi")
            normalizer = self._get_safe_normalizer(iso_code)
        return [self._preprocess_one(s, src_lang, tgt_lang, normalizer) for s in batch]

    def postprocess_batch(
        self,
        sents: list[str],
        lang: str,
        num_return_sequences: int = 1,
    ) -> list[str]:
        iso_lang = FLORES_TO_ISO.get(lang, "hi")
        num_inputs = max(1, len(sents) // max(1, num_return_sequences))
        placeholder_maps: list[dict[str, str]] = []
        for _ in range(num_inputs):
            placeholder_maps.append(
                self._placeholder_maps.get()
                if not self._placeholder_maps.empty()
                else {}
            )

        results: list[str] = []
        for idx, sent in enumerate(sents):
            map_idx = min(idx // max(1, num_return_sequences), len(placeholder_maps) - 1)
            entity_map = placeholder_maps[map_idx]
            for key, value in sorted(
                entity_map.items(), key=lambda pair: len(pair[0]), reverse=True
            ):
                sent = sent.replace(key, value)

            if lang == "eng_Latn":
                results.append(self._en_detok.detokenize(sent.split(" ")))
            else:
                xlated = self._xliterator.transliterate(sent, "hi", iso_lang)
                results.append(self._indic_detokenize.trivial_detokenize(xlated, iso_lang))

        while not self._placeholder_maps.empty():
            self._placeholder_maps.get_nowait()
        return results


class IndicTextPreprocessor:
    """Lazy wrapper selecting IndicTransToolkit if installed, else pure-Python fallback."""

    def __init__(self) -> None:
        self._processor = None
        self.backend_name: str = "uninitialized"

    def _get_processor(self):
        if self._processor is None:
            try:
                from IndicTransToolkit.processor import IndicProcessor

                self._processor = IndicProcessor(inference=True)
                self.backend_name = "IndicTransToolkit"
            except ImportError:
                self._processor = PurePythonIndicProcessor(inference=True)
                self.backend_name = "pure-python-indic-processor"
        return self._processor

    def reset_placeholder_state(self) -> None:
        if self._processor is not None and hasattr(self._processor, "reset_state"):
            self._processor.reset_state()

    def preprocess(
        self,
        sentences: list[str],
        source_language: str,
        target_language: str,
    ) -> list[str]:
        src_tag = get_flores_tag(source_language)
        tgt_tag = get_flores_tag(target_language)
        processor = self._get_processor()
        return processor.preprocess_batch(
            sentences,
            src_lang=src_tag,
            tgt_lang=tgt_tag,
        )

    def postprocess(
        self,
        decoded_sentences: list[str],
        target_language: str,
        num_return_sequences: int = 1,
    ) -> list[str]:
        tgt_tag = get_flores_tag(target_language)
        processor = self._get_processor()
        return [
            item.strip()
            for item in processor.postprocess_batch(
                decoded_sentences,
                lang=tgt_tag,
                num_return_sequences=num_return_sequences,
            )
        ]

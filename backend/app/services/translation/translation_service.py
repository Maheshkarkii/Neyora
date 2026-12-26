"""Translation orchestration service built on local IndicTrans2 checkpoints."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from app.core.config import get_settings
from app.services.translation.model_loader import (
    IndicTransModelLoader,
    ModelLoadError,
    ModelUnavailableError,
)
from app.services.translation.preprocessing import (
    IndicTextPreprocessor,
    build_translation_batches,
    reassemble_paragraphs,
    resolve_direction,
)


class TranslationError(RuntimeError):
    """Base error for translation operations."""


class TranslationValidationError(TranslationError):
    """Raised for invalid text or unsupported language directions."""


class TranslationInferenceError(TranslationError):
    """Raised when preprocessing, tokenization, or generation fails."""


class TranslationService:
    """Translates text between English and Nepali using local IndicTrans2 models."""

    def __init__(
        self,
        model_loader: IndicTransModelLoader,
        preprocessor: IndicTextPreprocessor | None = None,
        num_beams: int = 5,
        max_length: int = 256,
        max_input_chars: int = 2000,
    ) -> None:
        self._loader = model_loader
        self._preprocessor = preprocessor or IndicTextPreprocessor()
        self._num_beams = num_beams
        self._max_length = max_length
        self._max_input_chars = max_input_chars

    @property
    def device(self) -> str:
        return self._loader.device

    def get_health_status(self) -> dict[str, Any]:
        return {
            "device": self._loader.device,
            "models": self._loader.get_status(),
        }

    def translate_with_alternatives(
        self,
        text: str,
        source_language: str,
        target_language: str,
        include_alternatives: bool = False,
        max_alternatives: int = 3,
    ) -> tuple[str, list[str]]:
        if text is None or not text.strip():
            raise TranslationValidationError("Input text must not be empty.")

        cleaned_text = text.strip()
        if len(cleaned_text) > self._max_input_chars:
            raise TranslationValidationError(
                f"Input text exceeds maximum length of {self._max_input_chars} characters."
            )

        try:
            direction = resolve_direction(source_language, target_language)
        except ValueError as exc:
            raise TranslationValidationError(str(exc)) from exc

        segments, paragraph_counts = build_translation_batches(cleaned_text)
        if not segments:
            raise TranslationValidationError("Input text must not be empty.")

        # Return genuine beam-search alternatives only for single-segment input
        # so multi-paragraph translation remains fast and cleanly aligned.
        return_sequences = (
            min(max(1, max_alternatives), self._num_beams)
            if include_alternatives and len(segments) == 1
            else 1
        )

        # Serialize model loading, tokenizer mode switches, and CPU generation.
        with self._loader.lock:
            try:
                bundle = self._loader.load(direction)
            except (ModelUnavailableError, ModelLoadError):
                raise

            try:
                import torch

                preprocessed = self._preprocessor.preprocess(
                    segments,
                    source_language=source_language,
                    target_language=target_language,
                )

                inputs = bundle.tokenizer(
                    preprocessed,
                    truncation=True,
                    padding="longest",
                    return_tensors="pt",
                    return_attention_mask=True,
                )
                inputs = {key: value.to(bundle.device) for key, value in inputs.items()}

                with torch.no_grad():
                    generated_tokens = bundle.model.generate(
                        **inputs,
                        use_cache=True,
                        min_length=0,
                        max_length=self._max_length,
                        num_beams=self._num_beams,
                        num_return_sequences=return_sequences,
                    )

                decoded = bundle.tokenizer.batch_decode(
                    generated_tokens,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                )
                try:
                    translations = self._preprocessor.postprocess(
                        decoded,
                        target_language=target_language,
                        num_return_sequences=return_sequences,
                    )
                except TypeError:
                    # Compatibility for test doubles implementing the older 2-arg signature.
                    translations = self._preprocessor.postprocess(
                        decoded,
                        target_language=target_language,
                    )
            except Exception as exc:
                if hasattr(self._preprocessor, "reset_placeholder_state"):
                    self._preprocessor.reset_placeholder_state()
                raise TranslationInferenceError(
                    f"Translation inference failed for '{direction}': {exc}"
                ) from exc

        if return_sequences > 1 and translations:
            primary = translations[0].strip()
            seen = {primary}
            alternatives: list[str] = []
            for candidate in translations[1:]:
                clean_candidate = candidate.strip()
                if clean_candidate and clean_candidate not in seen:
                    seen.add(clean_candidate)
                    alternatives.append(clean_candidate)
            return primary, alternatives

        return reassemble_paragraphs(translations, paragraph_counts), []

    def translate(
        self,
        text: str,
        source_language: str,
        target_language: str,
    ) -> str:
        primary, _ = self.translate_with_alternatives(
            text=text,
            source_language=source_language,
            target_language=target_language,
            include_alternatives=False,
        )
        return primary


@lru_cache
def get_translation_service() -> TranslationService:
    settings = get_settings()
    loader = IndicTransModelLoader(
        en_indic_path=settings.indictrans_en_indic_path,
        indic_en_path=settings.indictrans_indic_en_path,
        device=settings.translation_device,
        keep_both_models_loaded=settings.keep_both_models_loaded,
    )
    return TranslationService(
        model_loader=loader,
        num_beams=settings.translation_num_beams,
        max_length=settings.translation_max_length,
        max_input_chars=settings.translation_max_input_chars,
    )

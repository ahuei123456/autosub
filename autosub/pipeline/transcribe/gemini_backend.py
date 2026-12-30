"""Gemini Transcribe 1 backend (Gemini API, Interactions endpoint).

Uses verbatim mode with word-level timestamps. Requires ``GEMINI_API_KEY``
or ``GOOGLE_API_KEY``.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from autosub.core.schemas import TranscribedWord, TranscriptionSegment

logger = logging.getLogger(__name__)

MODEL = "gemini-transcribe-1"
MAX_CHUNK_SECONDS = 8 * 60 * 60
MAX_VOCABULARY_TERMS = 1_000
SEGMENT_GAP_SECONDS = 1.0
_RETRYABLE_MARKERS = (
    "503",
    "429",
    "service_unavailable",
    "resource_exhausted",
    "unavailable",
    "timed out",
    "timeout",
)
_MAX_ATTEMPTS = 5
_FILE_POLL_SECONDS = 2.0
_FILE_POLL_TIMEOUT = 300.0
# A blocking create() can hang indefinitely under load, so requests run in
# background mode and are polled with bounded per-call timeouts.
_CREATE_TIMEOUT = 60.0
_GET_TIMEOUT = 30.0
_INTERACTION_POLL_SECONDS = 10.0
_INTERACTION_DEADLINE = 30 * 60.0
_PENDING_STATUSES = {"queued", "in_progress"}
_OFFSET_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)s\s*$")


def _make_client() -> Any:
    from google import genai

    return genai.Client(http_options={"api_version": "v1beta"})


def parse_offset(value: Any) -> float | None:
    """Parse a duration like ``"1.250s"`` into seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = _OFFSET_RE.match(str(value))
    if not match:
        return None
    return float(match.group(1))


def _as_dict(response: Any) -> dict[str, Any]:
    if isinstance(response, dict):
        return response
    return response.model_dump(mode="json", exclude_none=True)


def extract_words(response: Any, offset_seconds: float = 0.0) -> list[TranscribedWord]:
    """Collect ``word_info`` annotations from an interaction response."""
    data = _as_dict(response)
    words: list[TranscribedWord] = []
    skipped = 0
    for step in data.get("steps") or []:
        for content in step.get("content") or []:
            for annotation in content.get("annotations") or []:
                if annotation.get("type") != "word_info":
                    continue
                text = str(annotation.get("text") or "").strip()
                start = parse_offset(annotation.get("start_offset"))
                end = parse_offset(annotation.get("end_offset"))
                if not text or start is None:
                    skipped += 1
                    continue
                if end is None or end < start:
                    end = start
                words.append(
                    TranscribedWord(
                        word=text,
                        start_time=start + offset_seconds,
                        end_time=end + offset_seconds,
                        speaker=annotation.get("speaker") or None,
                    )
                )
    if skipped:
        logger.warning("Skipped %d Gemini word annotation(s) without timing.", skipped)
    return words


def group_segments(
    words: Sequence[TranscribedWord], gap_seconds: float = SEGMENT_GAP_SECONDS
) -> list[TranscriptionSegment]:
    """Group consecutive words into segments on pauses or speaker changes."""
    segments: list[TranscriptionSegment] = []
    current: list[TranscribedWord] = []

    def flush() -> None:
        if not current:
            return
        speakers = {word.speaker for word in current if word.speaker}
        segments.append(
            TranscriptionSegment(
                text="".join(word.word for word in current),
                start_time=current[0].start_time,
                end_time=current[-1].end_time,
                words=list(current),
                speaker=next(iter(speakers)) if len(speakers) == 1 else None,
                kind="result",
            )
        )
        current.clear()

    for word in words:
        if current and (
            word.start_time - current[-1].end_time > gap_seconds
            or word.speaker != current[-1].speaker
        ):
            flush()
        current.append(word)
    flush()
    return segments


def _is_retryable(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in _RETRYABLE_MARKERS)


def _with_retries(call: Callable[[], Any], what: str) -> Any:
    delay = 10.0
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            return call()
        except Exception as exc:
            if attempt == _MAX_ATTEMPTS or not _is_retryable(exc):
                raise
            logger.warning(
                "%s failed (attempt %d/%d): %s; retrying in %.0fs",
                what,
                attempt,
                _MAX_ATTEMPTS,
                str(exc)[:200],
                delay,
            )
            time.sleep(delay)
            delay *= 2
    raise AssertionError("unreachable")


def _wait_until_active(client: Any, uploaded: Any) -> Any:
    deadline = time.monotonic() + _FILE_POLL_TIMEOUT
    current = uploaded
    while True:
        state = str(getattr(current, "state", "") or "")
        if state.endswith("ACTIVE") or not state or state.endswith("UNSPECIFIED"):
            return current
        if state.endswith("FAILED"):
            raise RuntimeError(f"Gemini file processing failed for {uploaded.name}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"Gemini file {uploaded.name} never became ACTIVE")
        time.sleep(_FILE_POLL_SECONDS)
        current = client.files.get(name=uploaded.name)


def _status(interaction: Any) -> str:
    # The SDK may return an enum (InteractionStatus.COMPLETED) or a plain string.
    return str(getattr(interaction, "status", "") or "").split(".")[-1].lower()


def _error_summary(interaction: Any) -> str:
    errors = _as_dict(interaction).get("errors") or []
    parts = [f"{e.get('code', '?')}: {e.get('message', '')}".strip() for e in errors]
    return "; ".join(parts) or "no error details"


def _wait_for_interaction(client: Any, interaction: Any, label: str) -> Any:
    deadline = time.monotonic() + _INTERACTION_DEADLINE
    current = interaction
    while _status(current) in _PENDING_STATUSES:
        if time.monotonic() > deadline:
            try:
                client.interactions.cancel(interaction.id)
            except Exception as exc:
                logger.warning(
                    "Could not cancel interaction %s: %s", interaction.id, exc
                )
            raise TimeoutError(
                f"Gemini transcription of {label} did not finish within "
                f"{_INTERACTION_DEADLINE / 60:.0f} minutes"
            )
        time.sleep(_INTERACTION_POLL_SECONDS)
        current = _with_retries(
            lambda: client.interactions.get(interaction.id, timeout=_GET_TIMEOUT),
            "Gemini status check",
        )
    return current


def build_transcription_config(
    language_code: str | None, diarize: bool, vocabulary: list[str] | None = None
) -> dict[str, Any]:
    mode: dict[str, Any] = {"type": "verbatim", "timestamp_granularities": ["word"]}
    if diarize:
        mode["diarization_mode"] = "speaker"
    config: dict[str, Any] = {"mode": mode}
    if language_code:
        config["language_codes"] = [language_code]
    if vocabulary:
        if len(vocabulary) > MAX_VOCABULARY_TERMS:
            raise ValueError(
                f"{MODEL} accepts at most {MAX_VOCABULARY_TERMS} vocabulary terms, "
                f"got {len(vocabulary)}."
            )
        config["custom_vocabulary"] = vocabulary
    return config


def transcribe_file(
    audio_path: Path,
    *,
    language_code: str | None = "ja-JP",
    diarize: bool = False,
    vocabulary: list[str] | None = None,
    offset_seconds: float = 0.0,
    client: Any | None = None,
) -> tuple[list[TranscribedWord], list[TranscriptionSegment]]:
    """Transcribe up to 8 hours with word timings, or 15 minutes with diarization."""
    config = build_transcription_config(language_code, diarize, vocabulary)
    client = client or _make_client()
    logger.info("Uploading %s to the Gemini Files API...", audio_path.name)
    uploaded = _with_retries(
        lambda: client.files.upload(file=str(audio_path)), "Gemini file upload"
    )
    try:
        uploaded = _wait_until_active(client, uploaded)
        logger.info("Requesting %s transcription for %s...", MODEL, audio_path.name)

        def submit_and_wait() -> Any:
            created = client.interactions.create(
                model=MODEL,
                background=True,
                input=[
                    {
                        "type": "audio",
                        "uri": uploaded.uri,
                        "mime_type": uploaded.mime_type,
                    }
                ],
                generation_config={"transcription_config": config},
                timeout=_CREATE_TIMEOUT,
            )
            finished = _wait_for_interaction(client, created, audio_path.name)
            status = _status(finished)
            if status != "completed":
                # Capacity errors surface here as a failed interaction rather
                # than an HTTP error; the message keeps the code so
                # _with_retries can tell whether to resubmit.
                raise RuntimeError(
                    f"Gemini transcription of {audio_path.name} ended with status "
                    f"{status!r}: {_error_summary(finished)}"
                )
            return finished

        response = _with_retries(submit_and_wait, "Gemini transcription")
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception as exc:  # cleanup only; the file expires in 48h anyway
            logger.warning("Could not delete Gemini file %s: %s", uploaded.name, exc)

    words = extract_words(response, offset_seconds)
    if not words:
        raise RuntimeError(
            f"Gemini transcription returned no word timestamps for {audio_path.name}."
        )
    return words, group_segments(words)

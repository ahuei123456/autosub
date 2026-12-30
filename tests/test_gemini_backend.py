from pathlib import Path
from types import SimpleNamespace

import pytest

from autosub.core.schemas import TranscribedWord
from autosub.pipeline.transcribe import gemini_backend
from autosub.pipeline.transcribe import main as transcribe_main


def _word(text, start, end, speaker=None):
    annotation = {
        "type": "word_info",
        "text": text,
        "start_offset": start,
        "end_offset": end,
    }
    if speaker:
        annotation["speaker"] = speaker
    return annotation


def _response(*annotations, status="completed"):
    return {
        "status": status,
        "steps": [
            {
                "type": "model_output",
                "content": [
                    {"type": "text", "text": "x", "annotations": list(annotations)}
                ],
            }
        ],
    }


class FakeFiles:
    def __init__(self):
        self.deleted = []

    def upload(self, file):
        return SimpleNamespace(
            name="files/abc",
            uri="https://x/files/abc",
            mime_type="audio/ogg",
            state="ACTIVE",
        )

    def get(self, name):
        return SimpleNamespace(name=name, state="ACTIVE")

    def delete(self, name):
        self.deleted.append(name)


def _interaction(item, interaction_id):
    return SimpleNamespace(
        id=interaction_id, status=item["status"], model_dump=lambda **_: item
    )


class FakeClient:
    """Background-mode fake: create() returns in_progress, get() the outcome.

    Each entry in *responses* is consumed by one create(): an Exception is
    raised from create() itself, a dict is what the following get() returns.
    """

    def __init__(self, responses, pending_polls=1):
        self.files = FakeFiles()
        self._responses = list(responses)
        self._pending_polls = pending_polls
        self._current = None
        self._polls_left = 0
        self.requests = []
        self.cancelled = []
        self.interactions = SimpleNamespace(
            create=self._create, get=self._get, cancel=self.cancelled.append
        )

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        self._current = item
        self._polls_left = self._pending_polls
        return _interaction({"status": "in_progress"}, f"int-{len(self.requests)}")

    def _get(self, interaction_id, timeout=None):
        if self._polls_left > 0:
            self._polls_left -= 1
            return _interaction({"status": "in_progress"}, interaction_id)
        return _interaction(self._current, interaction_id)


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(gemini_backend.time, "sleep", lambda _: None)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0.100s", 0.1),
        ("12s", 12.0),
        (" 3.5s ", 3.5),
        (1.25, 1.25),
        (None, None),
        ("bad", None),
    ],
)
def test_parse_offset(value, expected):
    assert gemini_backend.parse_offset(value) == expected


def test_extract_words_applies_offset_and_fixes_reversed_end():
    response = _response(
        _word("こんにちは", "0.100s", "0.900s", "spk_1"),
        _word("世界", "1.000s", "0.500s"),
        {"type": "word_info", "text": "untimed"},
        {"type": "citation", "text": "ignored"},
    )

    words = gemini_backend.extract_words(response, offset_seconds=60.0)

    assert [w.word for w in words] == ["こんにちは", "世界"]
    assert words[0].start_time == pytest.approx(60.1)
    assert words[0].end_time == pytest.approx(60.9)
    assert words[0].speaker == "spk_1"
    assert words[1].end_time == words[1].start_time


def test_group_segments_splits_on_pause_and_speaker_change():
    words = [
        TranscribedWord(word="あ", start_time=0.0, end_time=0.4, speaker="spk_1"),
        TranscribedWord(word="い", start_time=0.5, end_time=0.9, speaker="spk_1"),
        TranscribedWord(word="う", start_time=3.0, end_time=3.4, speaker="spk_1"),
        TranscribedWord(word="え", start_time=3.5, end_time=3.9, speaker="spk_2"),
    ]

    segments = gemini_backend.group_segments(words)

    assert [s.text for s in segments] == ["あい", "う", "え"]
    assert segments[0].start_time == 0.0 and segments[0].end_time == 0.9
    assert [s.speaker for s in segments] == ["spk_1", "spk_1", "spk_2"]


def test_build_transcription_config():
    assert gemini_backend.build_transcription_config("ja-JP", diarize=False) == {
        "mode": {"type": "verbatim", "timestamp_granularities": ["word"]},
        "language_codes": ["ja-JP"],
    }
    config = gemini_backend.build_transcription_config(None, diarize=True)
    assert config["mode"]["diarization_mode"] == "speaker"
    assert "language_codes" not in config


def test_vocabulary_limit():
    terms = [f"term-{i}" for i in range(1000)]
    config = gemini_backend.build_transcription_config(None, True, terms)
    assert config["custom_vocabulary"] == terms
    assert config["mode"]["diarization_mode"] == "speaker"
    with pytest.raises(ValueError, match="at most 1000 vocabulary terms"):
        gemini_backend.build_transcription_config(None, False, [*terms, "extra"])


def test_transcribe_file_retries_503_and_deletes_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(gemini_backend.time, "sleep", lambda _: None)
    client = FakeClient(
        [
            RuntimeError("Error code: 503 - service_unavailable"),
            _response(_word("はい", "0.2s", "0.6s")),
        ]
    )

    words, segments = gemini_backend.transcribe_file(
        tmp_path / "a.opus", offset_seconds=10.0, client=client
    )

    assert [w.start_time for w in words] == [pytest.approx(10.2)]
    assert segments[0].text == "はい"
    assert len(client.requests) == 2
    request = client.requests[0]
    assert request["model"] == "gemini-transcribe-1"
    assert request["input"] == [
        {"type": "audio", "uri": "https://x/files/abc", "mime_type": "audio/ogg"}
    ]
    assert request["background"] is True
    assert request["timeout"] == gemini_backend._CREATE_TIMEOUT
    assert client.files.deleted == ["files/abc"]


def test_transcribe_file_resubmits_resource_exhausted_interactions(tmp_path):
    exhausted = {
        "status": "failed",
        "errors": [{"code": "RESOURCE_EXHAUSTED", "message": "try later"}],
    }
    client = FakeClient([exhausted, _response(_word("はい", "0s", "1s"))])

    words, _ = gemini_backend.transcribe_file(tmp_path / "a.opus", client=client)

    assert [w.word for w in words] == ["はい"]
    assert len(client.requests) == 2


def test_transcribe_file_reports_error_details_when_retries_run_out(tmp_path):
    exhausted = {
        "status": "failed",
        "errors": [{"code": "RESOURCE_EXHAUSTED", "message": "try later"}],
    }
    client = FakeClient([exhausted] * gemini_backend._MAX_ATTEMPTS)

    with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED: try later"):
        gemini_backend.transcribe_file(tmp_path / "a.opus", client=client)

    assert len(client.requests) == gemini_backend._MAX_ATTEMPTS
    assert client.files.deleted == ["files/abc"]


def test_transcribe_file_cancels_after_deadline(tmp_path, monkeypatch):
    clock = iter(range(0, 10**6, 600))
    monkeypatch.setattr(gemini_backend.time, "monotonic", lambda: next(clock))
    client = FakeClient([_response(_word("a", "0s", "1s"))], pending_polls=10**6)

    with pytest.raises(TimeoutError, match="did not finish"):
        gemini_backend.transcribe_file(tmp_path / "a.opus", client=client)

    assert client.cancelled == ["int-1"]
    assert len(client.requests) == 1
    assert client.files.deleted == ["files/abc"]


def test_transcribe_file_does_not_retry_client_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(gemini_backend.time, "sleep", lambda _: None)
    client = FakeClient([RuntimeError("Error code: 400 - invalid_request")])

    with pytest.raises(RuntimeError, match="400"):
        gemini_backend.transcribe_file(tmp_path / "a.opus", client=client)

    assert len(client.requests) == 1
    assert client.files.deleted == ["files/abc"]


def test_transcribe_file_rejects_empty_or_incomplete_responses(tmp_path):
    with pytest.raises(RuntimeError, match="no word timestamps"):
        gemini_backend.transcribe_file(
            tmp_path / "a.opus", client=FakeClient([_response()])
        )
    with pytest.raises(RuntimeError, match="status"):
        gemini_backend.transcribe_file(
            tmp_path / "a.opus",
            client=FakeClient([_response(_word("a", "0s", "1s"), status="failed")]),
        )


def test_default_transcribes_eight_hours_in_one_request(tmp_path, monkeypatch):
    audio_path = tmp_path / "audio.opus"
    client = FakeClient([_response(_word("鈴原希実", "0.1s", "1s"))])
    monkeypatch.setattr(transcribe_main, "PROJECT_ID", None)
    monkeypatch.setattr(transcribe_main, "GCS_BUCKET", None)
    monkeypatch.setattr(gemini_backend, "_make_client", lambda: client)
    monkeypatch.setattr(
        transcribe_main.audio, "extract_audio", lambda *a, **kw: audio_path
    )
    monkeypatch.setattr(transcribe_main.audio, "get_audio_duration", lambda p: 8 * 3600)

    result = transcribe_main.transcribe(
        tmp_path / "video.mp4",
        tmp_path / "transcript.json",
        vocabulary=["鈴原希実"],
        start_time="00:01:00",
    )

    assert len(client.requests) == 1
    request = client.requests[0]
    assert request["model"] == "gemini-transcribe-1"
    assert request["generation_config"]["transcription_config"] == {
        "mode": {"type": "verbatim", "timestamp_granularities": ["word"]},
        "language_codes": ["ja-JP"],
        "custom_vocabulary": ["鈴原希実"],
    }
    assert result.words[0].start_time == pytest.approx(60.1)
    assert result.metadata is not None
    assert result.metadata.backend == "gemini"
    assert result.metadata.model == "gemini-transcribe-1"


def test_transcribe_gemini_chunks_and_offsets_without_gcs(tmp_path, monkeypatch):
    video_path = tmp_path / "video.mp4"
    video_path.write_text("fake", encoding="utf-8")
    output_path = tmp_path / "transcript.json"
    extract_calls = []

    def fake_extract_audio(path, start_time=None, end_time=None, opus=False):
        extract_calls.append(opus)
        audio_path = tmp_path / "audio.opus"
        audio_path.write_text("fake", encoding="utf-8")
        return audio_path

    monkeypatch.setattr(transcribe_main, "PROJECT_ID", None)
    monkeypatch.setattr(transcribe_main.audio, "extract_audio", fake_extract_audio)
    monkeypatch.setattr(transcribe_main.audio, "get_audio_duration", lambda p: 9 * 3600)
    monkeypatch.setattr(
        transcribe_main.audio,
        "split_audio",
        lambda path, seconds, out_dir: [
            (Path(out_dir) / "c0.opus", 0.0),
            (Path(out_dir) / "c1.opus", float(seconds)),
        ],
    )
    monkeypatch.setattr(
        transcribe_main.gcs,
        "upload_to_gcs",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no GCS for gemini")),
    )
    monkeypatch.setattr(gemini_backend, "_make_client", lambda: object())

    def fake_transcribe_file(
        path, *, language_code, vocabulary, offset_seconds, client
    ):
        assert vocabulary == ["鈴原希実"]
        word = TranscribedWord(
            word=path.stem,
            start_time=offset_seconds + 1.0,
            end_time=offset_seconds + 2.0,
        )
        return [word], gemini_backend.group_segments([word])

    monkeypatch.setattr(gemini_backend, "transcribe_file", fake_transcribe_file)

    result = transcribe_main.transcribe(
        video_path,
        output_path,
        start_time="00:00:30",
        transcription_backend="gemini",
        vocabulary=["鈴原希実"],
    )

    assert extract_calls == [True]
    assert [w.word for w in result.words] == ["c0", "c1"]
    assert [w.start_time for w in result.words] == [
        31.0,
        30.0 + (8 * 3600 - 60) + 1.0,
    ]
    assert result.metadata is not None
    assert result.metadata.backend == "gemini"
    assert result.metadata.model == "gemini-transcribe-1"
    assert output_path.exists()

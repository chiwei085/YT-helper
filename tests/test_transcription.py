import shutil
import subprocess
from threading import Event

import numpy as np
import pytest

from yt_helper import transcription
from yt_helper.transcription import (
    SAMPLE_RATE,
    Segment,
    TranscriptionError,
    format_segments,
    parse_vtt,
    segments_from_text,
    transcribe_pcm,
)

# --- output -----------------------------------------------------------------


def test_format_txt_marks_estimated_times():
    segments = [Segment(0.0, "a"), Segment(12.34, "b", approx=True)]
    assert format_segments(segments) == "[0.0s] a\n[~12.3s] b\n"


def test_format_srt_fills_missing_end_from_next_start():
    text = format_segments([Segment(1.5, "a"), Segment(3723.25, "b", 3725.0)], "srt")
    assert text == (
        "1\n00:00:01,500 --> 01:02:03,250\na\n\n2\n01:02:03,250 --> 01:02:05,000\nb\n"
    )


# --- reading segmentation ---------------------------------------------------


def test_aligned_text_keeps_mixed_language_and_punctuation():
    tokens = [
        ("今天", 0.2, 0.6),
        ("我们", 0.6, 0.9),
        ("讨论", 0.9, 1.3),
        ("OpenAI", 1.4, 1.9),
        ("很", 2.1, 2.2),
        ("好", 2.2, 2.4),
    ]
    segments = segments_from_text("今天我们讨论 OpenAI。很好！", tokens, 100.0, 110.0)
    assert segments == [
        Segment(100.2, "今天我们讨论 OpenAI。", 101.9),
        Segment(102.1, "很好！", 102.4),
    ]


def test_a_pause_starts_a_new_line():
    tokens = [("hello", 0.0, 0.4), ("there", 0.5, 0.9), ("again", 3.0, 3.4)]
    segments = segments_from_text("hello there again", tokens, 0.0, 10.0)
    assert [(s.start, s.text) for s in segments] == [
        (0.0, "hello there"),
        (3.0, "again"),
    ]


def test_text_without_alignment_gets_estimated_times():
    segments = segments_from_text("First part. Second part.", None, 10.0, 20.0)
    assert [s.text for s in segments] == ["First part.", "Second part."]
    assert all(s.approx for s in segments)
    assert segments[0].start == 10.0 and 10.0 < segments[1].start < 20.0


def test_long_lines_break_between_words_and_keep_numbers_whole():
    text = "this sentence is quite a bit longer than the limit allows and pi is 3.14 ok"
    parts = [s.text for s in segments_from_text(text, None, 0.0, 1.0)]
    assert " ".join(parts) == text
    assert all(len(part) <= transcription.DEFAULT_SEGMENT_MAX_CHARS for part in parts)
    assert any("3.14" in part for part in parts)


def test_trailing_punctuation_stays_with_its_text():
    text = "Never gonna tell a lie and hurt you. Wait... what?!"
    parts = [s.text for s in segments_from_text(text, None, 0.0, 1.0)]
    assert parts == ["Never gonna tell a lie and hurt you.", "Wait...", "what?!"]


def test_parse_vtt_strips_markup_and_rolling_repeats():
    vtt = (
        "WEBVTT\nKind: captions\n\n"
        "00:00:01.000 --> 00:00:03.000 align:start\nhello <c>world</c>\n\n"
        "00:00:03.000 --> 00:00:05.000\nhello world\nnext &amp; line\n\n"
        "01:00:00.500 --> 01:00:02.000\nlate\n"
    )
    assert parse_vtt(vtt, "manual") == [
        Segment(1.0, "hello world", 3.0, "manual"),
        Segment(3.0, "next & line", 5.0, "manual"),
        Segment(3600.5, "late", 3602.0, "manual"),
    ]


# --- units and pipeline -----------------------------------------------------


def noise(seconds, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(seconds * SAMPLE_RATE)) * 0.1).astype(np.float32)


def blocks(samples, size=SAMPLE_RATE):
    return [samples[i : i + size] for i in range(0, len(samples), size)]


def test_units_are_gapless_bounded_and_deterministic():
    audio = noise(400)
    first = list(transcription._units(blocks(audio)))
    second = list(transcription._units(blocks(audio, size=7919)))  # other arrival
    assert [u[:2] for u in first] == [
        (0, 0),
        (1, len(first[0][2])),
        (2, len(first[0][2]) + len(first[1][2])),
    ]
    assert all(len(u[2]) <= 175 * SAMPLE_RATE for u in first)
    # The samples themselves: nothing dropped, repeated, or altered.
    assert np.array_equal(np.concatenate([u[2] for u in first]), audio)
    assert np.array_equal(np.concatenate([u[2] for u in second]), audio)
    assert [len(u[2]) for u in first] == [len(u[2]) for u in second]


class FakeRecognizer:
    def __init__(self, monkeypatch, oom_above=None):
        self.batches = []  # batch sizes that succeeded
        self.attempts = []  # every batch size tried, including failures
        self.oom_above = oom_above
        monkeypatch.setattr(transcription, "_get_asr_model", lambda: (None, "CUDA"))
        monkeypatch.setattr(transcription, "_allocated_memory", lambda: 0)
        monkeypatch.setattr(transcription, "_batch_limit_from_memory", lambda _b: 4)
        monkeypatch.setattr(transcription, "_free_accelerator_memory", lambda: None)
        monkeypatch.setattr(transcription, "_clear_asr_model", lambda: None)
        monkeypatch.setattr(transcription, "_recognize", self)

    def __call__(self, wavs, align):
        self.attempts.append(len(wavs))
        if self.oom_above is not None and len(wavs) > self.oom_above:
            raise type("OutOfMemoryError", (RuntimeError,), {})("CUDA out of memory")
        self.batches.append(len(wavs))
        return [
            {
                "text": f"unit of {len(w) // SAMPLE_RATE}s.",
                "language": "English",
                "tokens": None,
            }
            for w in wavs
        ]


def test_pipeline_places_units_on_the_original_timeline(monkeypatch):
    recognizer = FakeRecognizer(monkeypatch)
    progress = []
    segments, language, device = transcribe_pcm(
        blocks(noise(400)), offset=1000.0, on_segments=lambda s: progress.append(len(s))
    )
    assert recognizer.batches[0] == 1  # first result as early as possible
    assert sum(recognizer.batches) == 3
    assert segments[0].start == 1000.0
    assert 1165.0 <= segments[1].start <= 1175.0
    assert (language, device) == ("English", "CUDA")
    assert progress[0] == 1 and progress[-1] == 3


def test_saved_units_are_not_recognised_again(monkeypatch, tmp_path):
    audio = blocks(noise(400))
    first = FakeRecognizer(monkeypatch)
    expected, _, _ = transcribe_pcm(audio, unit_dir=tmp_path)
    assert sum(first.batches) == 3

    (tmp_path / "0001.json").unlink()  # as if the run had died on unit 1
    second = FakeRecognizer(monkeypatch)
    again, _, device = transcribe_pcm(audio, unit_dir=tmp_path)
    assert sum(second.batches) == 1
    assert again == expected

    third = FakeRecognizer(monkeypatch)
    _, _, device = transcribe_pcm(audio, unit_dir=tmp_path)
    assert third.batches == [] and device is None  # no model needed at all


def test_out_of_memory_retries_the_batch_in_smaller_pieces(monkeypatch):
    recognizer = FakeRecognizer(monkeypatch, oom_above=1)
    wavs = [noise(1, seed) for seed in range(4)]
    results = transcription._recognize_shrinking(wavs, align=True)
    # The whole batch is tried first and only halved after running out of memory.
    assert recognizer.attempts == [4, 2, 1, 1, 2, 1, 1]
    assert recognizer.batches == [1, 1, 1, 1]
    assert len(results) == 4


def test_a_batch_that_fits_is_not_split(monkeypatch):
    recognizer = FakeRecognizer(monkeypatch, oom_above=4)
    transcription._recognize_shrinking([noise(1)] * 4, align=True)
    assert recognizer.attempts == [4]


def test_out_of_memory_on_a_single_unit_is_an_error(monkeypatch):
    FakeRecognizer(monkeypatch, oom_above=0)
    with pytest.raises(TranscriptionError, match="out of memory"):
        transcribe_pcm(blocks(noise(5)))


def test_silence_is_skipped_and_all_silence_is_an_error(monkeypatch):
    recognizer = FakeRecognizer(monkeypatch)
    with pytest.raises(TranscriptionError, match="did not return any"):
        transcribe_pcm(blocks(np.zeros(SAMPLE_RATE * 5, dtype=np.float32)))
    assert recognizer.batches == []


def test_source_errors_keep_their_type(monkeypatch):
    FakeRecognizer(monkeypatch)

    class DownloadFailed(RuntimeError):
        pass

    def failing():
        yield noise(1)
        raise DownloadFailed("403")

    with pytest.raises(DownloadFailed):
        transcribe_pcm(failing())


class FakeItem:
    def __init__(self, text, start, end):
        self.text, self.start_time, self.end_time = text, start, end


class FakeModel:
    def transcribe(self, audio, language):
        assert language is None  # automatic detection keeps code-switching
        return [
            type("R", (), {"text": " hello  world ", "language": "English"})()
            for _ in audio
        ]


def test_recognize_aligns_separately_and_survives_alignment_failure(monkeypatch):
    monkeypatch.setattr(transcription, "_get_asr_model", lambda: (FakeModel(), "CPU"))

    class Aligner:
        def align(self, audio, text, language):
            assert text == ["hello world"] and language == ["English"]
            return [[FakeItem("hello", 0.1, 0.4), FakeItem("world", 0.5, 0.9)]]

    monkeypatch.setattr(transcription, "_get_aligner", Aligner)
    assert transcription._recognize([noise(1)], align=True) == [
        {
            "text": "hello world",
            "language": "English",
            "tokens": [["hello", 0.1, 0.4], ["world", 0.5, 0.9]],
        }
    ]

    def no_aligner():
        raise ValueError("unsupported language")

    monkeypatch.setattr(transcription, "_get_aligner", no_aligner)
    kept = transcription._recognize([noise(1)], align=True)
    assert kept[0]["text"] == "hello world" and kept[0]["tokens"] is None

    loads = []  # a raised error would be swallowed like any alignment failure

    def record_load():
        loads.append(1)
        return Aligner()

    monkeypatch.setattr(transcription, "_get_aligner", record_load)
    assert transcription._recognize([noise(1)], align=False)[0]["tokens"] is None
    assert loads == []
    assert transcription._recognize([noise(1)], align=True)[0]["tokens"] is not None
    assert loads == [1]  # the recorder does see a load when one happens


# --- decoding ---------------------------------------------------------------


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_decode_pcm_reads_arriving_bytes_and_trims(tmp_path):
    source = tmp_path / "tone.m4a"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=d=30",
            "-movflags",
            "frag_keyframe+empty_moov",
            str(source),
        ],
        check=True,
    )
    data = source.read_bytes()
    pieces = [data[i : i + 4096] for i in range(0, len(data), 4096)]

    # Samples must come out while the source is still arriving: the second
    # half of the input is held back until the first samples have been seen.
    first_samples_seen = Event()
    waited_in_vain = []

    def arriving():
        yield from pieces[: len(pieces) // 2]
        if not first_samples_seen.wait(timeout=20):
            waited_in_vain.append(True)
        yield from pieces[len(pieces) // 2 :]

    blocks_out = []
    for block in transcription.decode_pcm(arriving()):
        blocks_out.append(block)
        first_samples_seen.set()
    whole = np.concatenate(blocks_out)
    assert not waited_in_vain, "no samples until the whole input had arrived"
    assert abs(len(whole) / SAMPLE_RATE - 30.0) < 0.1 and whole.dtype == np.float32
    assert 0.05 < float(np.sqrt(np.mean(np.square(whole)))) < 0.2  # a tone, not silence

    part = np.concatenate(
        list(transcription.decode_pcm(source, skip=1.0, duration=2.0))
    )
    assert abs(len(part) / SAMPLE_RATE - 2.0) < 0.1

    with pytest.raises(TranscriptionError, match="decode"):
        list(transcription.decode_pcm(iter([b"not media"])))

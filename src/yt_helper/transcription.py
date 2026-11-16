"""Speech recognition as resumable work units on one shared timeline.

Recognition, alignment and reading segmentation are separate steps: text
survives an alignment failure (marked approximate), and every unit result is
saved so a later failure never repeats finished work.
"""

import gc
import html
import json
import re
import subprocess
from collections.abc import Callable, Iterable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Any

DEFAULT_ASR_MODEL = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_FORCED_ALIGNER_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"
DEFAULT_SEGMENT_MAX_CHARS = 36
SEGMENT_BREAK_PUNCTUATION = frozenset("\u3002\uff0c\u3001\uff01\uff1f\uff1b\uff1a,.!?;")
SAMPLE_RATE = 16000
# The aligner accepts 180 s; a unit is cut at a quiet point within 5 s of this.
UNIT_SECONDS = 170.0
# A silence this long between aligned tokens starts a new reading line.
PAUSE_SECONDS = 0.8
# Units quieter than this (RMS) are skipped instead of risking hallucinated text.
SILENCE_RMS = 1e-4
MAX_BATCH_UNITS = 8


class TranscriptionError(RuntimeError):
    """Raised when transcription cannot be completed."""


@dataclass(frozen=True)
class Segment:
    """Text placed on the original media timeline."""

    start: float
    text: str
    end: float | None = None
    source: str = "asr"
    approx: bool = False  # the time is an estimate, not an alignment


@dataclass(frozen=True)
class TranscriptionResult:
    """Represents a completed transcription job."""

    output_path: Path
    source: str
    device_label: str | None = None
    language: str | None = None


# --- output -----------------------------------------------------------------


def _format_timestamp(seconds: float) -> str:
    return f"{seconds:.1f}s"


def _srt_time(seconds: float) -> str:
    millis = round(max(seconds, 0.0) * 1000)
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_segments(segments: list[Segment], fmt: str = "txt") -> str:
    """Render segments as `[12.3s] text` lines or SRT; `~` marks estimated times."""
    if fmt == "srt":
        blocks = []
        for index, segment in enumerate(segments):
            following = segments[index + 1].start if index + 1 < len(segments) else None
            end = segment.end
            if end is None or end <= segment.start:
                end = segment.start + 2.0 if following is None else following
            blocks.append(
                f"{index + 1}\n{_srt_time(segment.start)} --> {_srt_time(end)}\n"
                f"{segment.text}\n"
            )
        return "\n".join(blocks)

    return "".join(
        f"[{'~' if segment.approx else ''}{_format_timestamp(segment.start)}] "
        f"{segment.text}\n"
        for segment in segments
    )


def write_segments(segments: list[Segment], output_path: Path, fmt: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(format_segments(segments, fmt), encoding="utf-8")


def parse_vtt(text: str, source: str) -> list[Segment]:
    """Parse WebVTT cues, dropping markup and the repeats of rolling captions."""
    cue_time = re.compile(
        r"(?:(\d+):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*"
        r"(?:(\d+):)?(\d{2}):(\d{2})[.,](\d{3})"
    )
    segments: list[Segment] = []
    times: tuple[float, float] | None = None
    last_line = ""
    for raw_line in [*text.splitlines(), ""]:
        match = cue_time.search(raw_line)
        if match:
            h1, m1, s1, ms1, h2, m2, s2, ms2 = (int(g or 0) for g in match.groups())
            times = (
                h1 * 3600 + m1 * 60 + s1 + ms1 / 1000,
                h2 * 3600 + m2 * 60 + s2 + ms2 / 1000,
            )
            continue
        line = " ".join(html.unescape(re.sub(r"<[^>]+>", "", raw_line)).split())
        if not line:
            times = None
        elif times is not None and line != last_line:
            segments.append(Segment(times[0], line, times[1], source))
            last_line = line
    return segments


# --- reading segmentation ---------------------------------------------------


def _split_text_with_offsets(
    text: str,
    breaks: frozenset[int] = frozenset(),
) -> list[tuple[int, int, str]]:
    """Split at punctuation, length, and the given character offsets (pauses)."""
    parts: list[tuple[int, int, str]] = []
    part_start = 0

    def flush(raw_start: int, raw_part: str) -> None:
        clean_part = raw_part.strip()
        if not clean_part:
            return
        clean_start = raw_start + len(raw_part) - len(raw_part.lstrip())
        parts.append((clean_start, clean_start + len(clean_part), clean_part))

    for index, char in enumerate(text):
        if index in breaks and index > part_start:
            flush(part_start, text[part_start:index])
            part_start = index
        following = text[index + 1 : index + 2]
        if following in SEGMENT_BREAK_PUNCTUATION and following:
            continue  # trailing punctuation stays with its text
        if char in SEGMENT_BREAK_PUNCTUATION:
            if (
                char in ".,"
                and text[index - 1 : index].isdigit()
                and following.isdigit()
            ):
                continue  # 3.14, 1,000
            end = index + 1
        elif index - part_start + 1 < DEFAULT_SEGMENT_MAX_CHARS:
            continue
        else:
            # Too long: break at the last space so words stay whole.
            space = text.rfind(" ", part_start, index + 1)
            end = space if space > part_start else index + 1
        flush(part_start, text[part_start:end])
        part_start = end

    flush(part_start, text[part_start:])
    return parts


def _locate_aligned_tokens(
    text: str,
    tokens: Iterable[tuple[str, float, float]],
) -> list[tuple[int, float, float]]:
    """Map aligned tokens onto character offsets: (offset, start, end)."""
    positions: list[tuple[int, float, float]] = []
    search_text = text.casefold()
    search_start = 0
    for token, start_time, end_time in tokens:
        token = str(token).strip()
        if not token:
            continue

        position = search_text.find(token.casefold(), search_start)
        if position < 0:
            continue

        positions.append((position, float(start_time), float(end_time)))
        search_start = position + len(token)

    return positions


def segments_from_text(
    text: str,
    tokens: Iterable[tuple[str, float, float]] | None,
    start: float,
    end: float,
) -> list[Segment]:
    """Turn one unit's text into reading lines on the original timeline.

    Token times are relative to the unit. Without tokens the times are
    interpolated by character position and flagged approximate; alignment only
    locates the given text and is never evidence that the text is correct.
    """
    text = " ".join(text.split())
    if not text:
        return []

    aligned = _locate_aligned_tokens(text, tokens or ())
    if not aligned:
        return [
            Segment(
                start=start + (end - start) * part_start / len(text),
                end=start + (end - start) * part_end / len(text),
                text=part_text,
                approx=True,
            )
            for part_start, part_end, part_text in _split_text_with_offsets(text)
        ]

    breaks = frozenset(
        position
        for (position, token_start, _), (_, _, previous_end) in zip(
            aligned[1:], aligned, strict=False
        )
        if token_start - previous_end >= PAUSE_SECONDS
    )
    segments: list[Segment] = []
    previous_start = aligned[0][1]
    for part_start, part_end, part_text in _split_text_with_offsets(text, breaks):
        inside = [item for item in aligned if part_start <= item[0] < part_end]
        if inside:
            previous_start = inside[0][1]
        segments.append(
            Segment(
                start=start + previous_start,
                end=start + inside[-1][2] if inside else None,
                text=part_text,
            )
        )
    return segments


# --- decoding ---------------------------------------------------------------


def decode_pcm(
    source: Path | Iterable[bytes],
    skip: float = 0.0,
    duration: float | None = None,
) -> Iterator[Any]:
    """Decode a file, or bytes that are still arriving, to 16 kHz mono float32.

    No WAV is written: the model only needs samples.
    """
    import numpy as np

    piped = not isinstance(source, Path)
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i"]
    command.append("pipe:0" if piped else str(source))
    if skip > 0:
        command += ["-ss", f"{skip:.3f}"]
    if duration is not None:
        command += ["-t", f"{duration:.3f}"]
    command += ["-vn", "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"]

    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE if piped else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise TranscriptionError("ffmpeg is required to decode audio.") from exc

    feed_errors: list[BaseException] = []

    def feed() -> None:
        try:
            for data in source:  # type: ignore[union-attr]
                process.stdin.write(data)  # type: ignore[union-attr]
        except BrokenPipeError:
            pass  # ffmpeg stopped reading (e.g. -t reached); not a source error
        except BaseException as exc:
            feed_errors.append(exc)
        finally:
            with suppress(OSError):
                process.stdin.close()  # type: ignore[union-attr]

    if piped:
        Thread(target=feed, daemon=True).start()

    try:
        while block := process.stdout.read(SAMPLE_RATE * 4):  # type: ignore[union-attr]
            yield np.frombuffer(block[: len(block) // 4 * 4], dtype=np.float32)
        error_output = process.stderr.read().decode(errors="replace").strip()  # type: ignore[union-attr]
        return_code = process.wait()
    finally:
        process.kill()

    if feed_errors:
        raise feed_errors[0]
    if return_code != 0:
        raise TranscriptionError(
            f"ffmpeg could not decode the audio: {error_output[-300:]}"
        )


def _units(pcm: Iterable[Any]) -> Iterator[tuple[int, int, Any]]:
    """Cut a sample stream into (index, start_sample, samples) work units.

    Cuts depend only on the audio, so a re-run produces the same units and can
    reuse saved results.
    """
    import numpy as np
    from qwen_asr.inference.utils import split_audio_into_chunks

    limit = int((UNIT_SECONDS + 5) * SAMPLE_RATE)
    buffer = np.zeros(0, dtype=np.float32)
    start = 0
    index = 0
    for block in pcm:
        buffer = np.concatenate((buffer, block))
        while len(buffer) > limit:
            head = split_audio_into_chunks(buffer[:limit], SAMPLE_RATE, UNIT_SECONDS)[
                0
            ][0]
            yield index, start, head
            index += 1
            start += len(head)
            buffer = buffer[len(head) :]

    if len(buffer):
        yield index, start, buffer


# --- models -----------------------------------------------------------------


def _resolve_device() -> tuple[str, Any, str]:
    import torch

    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda:0", dtype, "CUDA"
    return "cpu", torch.float32, "CPU"


def _clear_asr_model() -> None:
    import torch

    _get_asr_model.cache_clear()
    _get_aligner.cache_clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@cache
def _get_asr_model() -> tuple[Any, str]:
    from qwen_asr import Qwen3ASRModel

    device_map, torch_dtype, device_label = _resolve_device()
    model = Qwen3ASRModel.from_pretrained(
        DEFAULT_ASR_MODEL,
        dtype=torch_dtype,
        device_map=device_map,
        # Batches are sized by _transcribe_units, not by the wrapper.
        max_inference_batch_size=MAX_BATCH_UNITS,
        max_new_tokens=2048,
    )
    return model, device_label


@cache
def _get_aligner() -> Any:
    """Loaded only when timestamps are wanted."""
    from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForcedAligner

    device_map, torch_dtype, _ = _resolve_device()
    return Qwen3ForcedAligner.from_pretrained(
        DEFAULT_FORCED_ALIGNER_MODEL,
        dtype=torch_dtype,
        device_map=device_map,
    )


def _format_exception_message(exc: BaseException) -> str:
    return str(exc).strip() or exc.__class__.__name__


def _is_out_of_memory(exc: BaseException) -> bool:
    return type(exc).__name__ == "OutOfMemoryError"


def _free_accelerator_memory() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _recognize(wavs: list[Any], align: bool) -> list[dict[str, Any]]:
    """Recognize a batch, then align it; alignment failure keeps the text."""
    model, _ = _get_asr_model()
    results = model.transcribe(
        audio=[(wav, SAMPLE_RATE) for wav in wavs],
        language=None,  # automatic, so code-switching survives
    )
    if not isinstance(results, list) or len(results) != len(wavs):
        raise TranscriptionError("The Qwen ASR model returned an unexpected result.")

    outputs: list[dict[str, Any]] = [
        {
            "text": " ".join(str(getattr(result, "text", "")).split()),
            "language": str(getattr(result, "language", "")).strip(),
            "tokens": None,
        }
        for result in results
    ]
    voiced = [index for index, output in enumerate(outputs) if output["text"]]
    if not align or not voiced:
        return outputs

    try:
        aligned = _get_aligner().align(
            audio=[(wavs[index], SAMPLE_RATE) for index in voiced],
            text=[outputs[index]["text"] for index in voiced],
            language=[
                outputs[index]["language"].split(",")[0] or "English"
                for index in voiced
            ],
        )
    except Exception as exc:
        if _is_out_of_memory(exc):
            raise
        return outputs  # text stays; times will be marked approximate

    for index, items in zip(voiced, aligned, strict=True):
        outputs[index]["tokens"] = [
            [str(item.text), float(item.start_time), float(item.end_time)]
            for item in items
        ]
    return outputs


def _recognize_shrinking(wavs: list[Any], align: bool) -> list[dict[str, Any]]:
    """On out-of-memory, retry the same units in smaller batches."""
    try:
        return _recognize(wavs, align)
    except Exception as exc:
        if not _is_out_of_memory(exc) or len(wavs) == 1:
            raise
        _free_accelerator_memory()
        middle = len(wavs) // 2
        return _recognize_shrinking(wavs[:middle], align) + _recognize_shrinking(
            wavs[middle:], align
        )


def _batch_limit_from_memory(baseline: int) -> int:
    """Size later batches from the measured peak of the first single unit."""
    import torch

    if not torch.cuda.is_available():
        return 1
    per_unit = torch.cuda.max_memory_allocated() - baseline
    free, _ = torch.cuda.mem_get_info()
    if per_unit <= 0:
        return 1
    return max(1, min(MAX_BATCH_UNITS, int(free * 0.8 / per_unit)))


def _allocated_memory() -> int:
    import torch

    if not torch.cuda.is_available():
        return 0
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda.memory_allocated()


# --- pipeline ---------------------------------------------------------------


def transcribe_pcm(
    pcm: Iterable[Any],
    *,
    offset: float = 0.0,
    unit_dir: Path | None = None,
    align: bool = True,
    on_segments: Callable[[list[Segment]], None] | None = None,
) -> tuple[list[Segment], str | None, str | None]:
    """Transcribe a sample stream unit by unit while it is still arriving.

    `offset` is where the stream starts on the original timeline. Unit results
    are saved to `unit_dir` and reused when the same audio is seen again.
    Returns (segments, languages, device label or None if nothing ran).
    """
    import numpy as np

    queue: Queue[Any] = Queue(maxsize=MAX_BATCH_UNITS)

    def produce() -> None:
        try:
            for unit in _units(pcm):
                queue.put(unit)
            queue.put(None)
        except BaseException as exc:
            queue.put(exc)

    Thread(target=produce, daemon=True).start()
    if unit_dir is not None:
        unit_dir.mkdir(parents=True, exist_ok=True)

    segments: list[Segment] = []
    languages: list[str] = []
    device_label: str | None = None
    batch_limit = 1  # the first batch is one unit: earliest possible result
    measured = False
    finished = False
    while not finished:
        batch = [queue.get()]
        while len(batch) < batch_limit and batch[-1] is not None:
            try:
                batch.append(queue.get_nowait())
            except Empty:
                break
        for item in batch:
            if isinstance(item, BaseException):
                if isinstance(item, RuntimeError):
                    raise item  # download errors keep their own type
                raise TranscriptionError(_format_exception_message(item)) from item
        if batch[-1] is None:
            finished = True
            batch.pop()

        outputs: dict[int, dict[str, Any]] = {}
        pending: list[tuple[int, Any]] = []
        for index, _, wav in batch:
            saved = unit_dir / f"{index:04d}.json" if unit_dir is not None else None
            if saved is not None and saved.is_file():
                data = json.loads(saved.read_text(encoding="utf-8"))
                if data.get("samples") == len(wav):
                    outputs[index] = data
                    continue
            if float(np.sqrt(np.mean(np.square(wav)))) < SILENCE_RMS:
                outputs[index] = {"text": "", "language": "", "tokens": None}
                continue
            pending.append((index, wav))

        if pending:
            try:
                _, device_label = _get_asr_model()
                baseline = 0 if measured else _allocated_memory()
                results = _recognize_shrinking(
                    [
                        # Sub-second tails are padded: the models reject them.
                        np.pad(wav, (0, max(0, SAMPLE_RATE - len(wav))))
                        for _, wav in pending
                    ],
                    align,
                )
                if not measured:
                    batch_limit = _batch_limit_from_memory(baseline)
                    measured = True
            except TranscriptionError:
                raise
            except Exception as exc:
                if _is_out_of_memory(exc):
                    _clear_asr_model()
                raise TranscriptionError(_format_exception_message(exc)) from exc

            for (index, wav), result in zip(pending, results, strict=True):
                outputs[index] = result
                if unit_dir is not None:
                    (unit_dir / f"{index:04d}.json").write_text(
                        json.dumps({**result, "samples": len(wav)}, ensure_ascii=False),
                        encoding="utf-8",
                    )

        for index, start_sample, wav in batch:
            output = outputs[index]
            unit_start = offset + start_sample / SAMPLE_RATE
            segments += segments_from_text(
                output["text"],
                output.get("tokens"),
                unit_start,
                unit_start + len(wav) / SAMPLE_RATE,
            )
            languages += [
                name for name in output.get("language", "").split(",") if name
            ]
        if on_segments is not None and batch:
            on_segments(segments)

    if not segments:
        raise TranscriptionError("The model did not return any transcription text.")

    return segments, ", ".join(dict.fromkeys(languages)) or None, device_label


def transcribe_media(
    input_path: Path,
    output_path: Path | None = None,
    *,
    fmt: str = "txt",
    align: bool = True,
) -> TranscriptionResult:
    """Transcribe a local media file into a timestamped transcript."""
    resolved_input_path = input_path.expanduser().resolve()
    if not resolved_input_path.is_file():
        raise TranscriptionError(
            f"Input media file was not found: {resolved_input_path}"
        )

    resolved_output_path = (
        output_path.expanduser().resolve()
        if output_path is not None
        else resolved_input_path.with_suffix(f".{fmt}")
    )
    segments, language, device_label = transcribe_pcm(
        decode_pcm(resolved_input_path),
        align=align,
    )
    write_segments(segments, resolved_output_path, fmt)

    return TranscriptionResult(
        output_path=resolved_output_path,
        source="qwen",
        device_label=device_label,
        language=language,
    )

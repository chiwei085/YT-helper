"""Source-agnostic transfer: verified byte ranges, saved chunks, fMP4 index, ffmpeg.

Media identity is stable; the URL that grants access is not. Callers pass a
`resolve(refresh)` callback so an expired URL is replaced without discarding
chunks that were already verified and saved.
"""

import gzip
import json
import os
import struct
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from threading import Event, Lock
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from yt_helper.downloader import VideoDownloadError

# Below the size where YouTube starts pacing a single response.
CHUNK_BYTES = 4 * 1024 * 1024
# ponytail: fixed concurrency; adapt from measured throughput/error rate if
# rate limiting or slow links show up in the stats.
WORKERS = 4
ATTEMPTS = 5

Resolve = Callable[[bool], tuple[str, dict[str, str]]]
Span = tuple[int, int]

# Set by the caller when the user interrupts: worker threads never see Ctrl-C
# themselves, so they check this before starting another chunk.
cancelled = Event()

# requests / bytes fetched / bytes reused from an earlier run
stats: Counter[str] = Counter()


class ContentUnavailable(VideoDownloadError):  # noqa: N818
    """The media does not exist (removed, private, bad id)."""


class AccessDenied(VideoDownloadError):  # noqa: N818
    """The media exists but this session may not have it."""


class AccessExpired(VideoDownloadError):  # noqa: N818
    """A granted URL stopped working; fresh access info may fix it."""


class ChallengeRequired(VideoDownloadError):  # noqa: N818
    """Only challenge-protected URLs were offered."""


class TransferError(VideoDownloadError):
    """The network or server failed to deliver the requested bytes."""


def http_request(
    url: str,
    *,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    byte_range: Span | None = None,
) -> bytes:
    """One HTTP exchange; a byte range is verified, never assumed."""
    request_headers = dict(headers or {})
    if byte_range is not None:
        request_headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    stats["requests"] += 1
    try:
        with urlopen(
            Request(url, data=data, headers=request_headers),
            timeout=30,
        ) as response:
            if byte_range is not None:
                expected = f"bytes {byte_range[0]}-{byte_range[1]}/"
                content_range = response.headers.get("Content-Range") or ""
                if response.status != 206 or not content_range.startswith(expected):
                    raise TransferError("The server ignored the requested byte range.")
            body = response.read()
            # Some servers compress even when not asked to.
            if (
                byte_range is None
                and response.headers.get("Content-Encoding") == "gzip"
            ):
                body = gzip.decompress(body)
    except HTTPError as exc:
        if exc.code in {403, 410}:
            raise AccessExpired(f"The source rejected the request ({exc}).") from exc
        raise TransferError(f"The source answered with an error ({exc}).") from exc
    except (URLError, HTTPException, OSError, EOFError) as exc:
        raise TransferError(f"The network request failed ({exc}).") from exc

    if byte_range is not None and len(body) != byte_range[1] - byte_range[0] + 1:
        raise TransferError("The response was cut short.")
    stats["bytes"] += len(body)
    return body


def remote_size(url: str, headers: dict[str, str]) -> int:
    """Total size of a remote file, from a one-byte range request."""
    stats["requests"] += 1
    try:
        with urlopen(
            Request(url, headers={**headers, "Range": "bytes=0-0"}),
            timeout=30,
        ) as response:
            return int((response.headers.get("Content-Range") or "").rsplit("/", 1)[1])
    except HTTPError as exc:
        if exc.code in {403, 410}:
            raise AccessExpired(f"The source rejected the request ({exc}).") from exc
        raise TransferError(f"The source answered with an error ({exc}).") from exc
    except (URLError, HTTPException, OSError, IndexError, ValueError) as exc:
        raise TransferError(f"The stream size could not be read ({exc}).") from exc


class _Job:
    """A destination file assembled from source byte spans, chunk by chunk."""

    def __init__(
        self,
        dest: Path,
        spans: list[Span],
        resolve: Resolve,
        identity: str,
    ) -> None:
        self.dest = dest
        self.part = dest.with_name(f"{dest.name}.part")
        self.state_path = dest.with_name(f"{dest.name}.state.json")
        self.resolve = resolve
        self.identity = identity
        self.lock = Lock()
        self.access: tuple[str, dict[str, str]] | None = None
        self.generation = 0

        # (offset in dest, first source byte, last source byte)
        self.chunks: list[tuple[int, int, int]] = []
        offset = 0
        for first, last in spans:
            for chunk_first in range(first, last + 1, CHUNK_BYTES):
                chunk_last = min(chunk_first + CHUNK_BYTES - 1, last)
                self.chunks.append((offset, chunk_first, chunk_last))
                offset += chunk_last - chunk_first + 1
        self.total = offset

        self.done: set[int] = set()
        if self.part.is_file() and self.state_path.is_file():
            try:
                state = json.loads(self.state_path.read_text(encoding="utf-8"))
            except ValueError:
                state = {}
            # Saved chunks count only if they belong to this exact stream.
            if state.get("identity") == identity:
                self.done = set(state.get("done", ()))
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.part.open("r+b" if self.done else "wb")
        stats["reused"] += sum(
            last - first + 1
            for index, (_, first, last) in enumerate(self.chunks)
            if index in self.done
        )

    def read_saved(self, index: int) -> bytes:
        offset, first, last = self.chunks[index]
        with self.lock:
            self.file.seek(offset)
            return self.file.read(last - first + 1)

    def fetch(self, index: int) -> bytes:
        offset, first, last = self.chunks[index]
        for attempt in range(ATTEMPTS):
            with self.lock:
                if self.access is None:
                    self.access = self.resolve(False)
                (url, headers), generation = self.access, self.generation
            try:
                data = http_request(url, headers=headers, byte_range=(first, last))
                break
            except AccessExpired:
                if attempt == ATTEMPTS - 1:
                    raise
                with self.lock:
                    # Refresh once per expiry, not once per waiting worker.
                    if generation == self.generation:
                        self.access = self.resolve(True)
                        self.generation += 1
            except TransferError:
                if attempt == ATTEMPTS - 1:
                    raise
                time.sleep(2**attempt)

        with self.lock:
            self.file.seek(offset)
            self.file.write(data)
            self.file.flush()
            self.done.add(index)
            self.state_path.write_text(
                json.dumps({"identity": self.identity, "done": sorted(self.done)}),
                encoding="utf-8",
            )
        return data

    def close(self) -> None:
        self.file.close()
        if len(self.done) == len(self.chunks):
            os.replace(self.part, self.dest)
            self.state_path.unlink(missing_ok=True)


def download(
    dest: Path,
    spans: list[Span],
    resolve: Resolve,
    identity: str,
    on_bytes: Callable[[int], None] | None = None,
) -> Path:
    """Fetch the spans into `dest`, resuming from chunks saved earlier."""
    if dest.is_file():
        stats["reused"] += dest.stat().st_size
        if on_bytes is not None:
            on_bytes(dest.stat().st_size)
        return dest

    job = _Job(dest, spans, resolve, identity)
    try:
        if on_bytes is not None:
            on_bytes(sum(len(job.read_saved(index)) for index in job.done))

        def work(index: int) -> None:
            if cancelled.is_set():
                raise TransferError("The download was interrupted.")
            data = job.fetch(index)
            if on_bytes is not None:
                on_bytes(len(data))

        missing = [index for index in range(len(job.chunks)) if index not in job.done]
        pool = ThreadPoolExecutor(WORKERS)
        try:
            list(pool.map(work, missing))
        finally:
            # On failure or interrupt, drop queued chunks; finished ones stay saved.
            pool.shutdown(wait=True, cancel_futures=True)
    finally:
        job.close()
    return dest


def stream(
    dest: Path,
    spans: list[Span],
    resolve: Resolve,
    identity: str,
) -> Iterator[bytes]:
    """Like `download`, but in order, yielding bytes as soon as they exist.

    Lets a decoder start on the first chunk instead of the finished file.
    """
    job = _Job(dest, spans, resolve, identity)
    try:
        for index in range(len(job.chunks)):
            yield job.read_saved(index) if index in job.done else job.fetch(index)
    finally:
        job.close()


# --- fragmented MP4 index ---------------------------------------------------


def parse_sidx(head: bytes) -> list[tuple[float, float, int, int]]:
    """Read the segment index: (start s, end s, first byte, last byte) each.

    A time range is not a byte range; this index is what maps one to the other.
    """
    box = head.find(b"sidx") - 4
    if box < 0:
        raise TransferError("The stream has no segment index.")
    size, version = struct.unpack_from(">I4xB", head, box)
    cursor = box + 12
    _, timescale = struct.unpack_from(">II", head, cursor)
    cursor += 8
    layout = ">QQ" if version else ">II"
    earliest, first_offset = struct.unpack_from(layout, head, cursor)
    cursor += struct.calcsize(layout)
    (count,) = struct.unpack_from(">2xH", head, cursor)
    cursor += 4

    segments = []
    ticks = earliest
    byte = box + size + first_offset
    for _ in range(count):
        reference, duration = struct.unpack_from(">II", head, cursor)
        cursor += 12
        length = reference & 0x7FFFFFFF
        segments.append(
            (
                ticks / timescale,
                (ticks + duration) / timescale,
                byte,
                byte + length - 1,
            )
        )
        ticks += duration
        byte += length
    return segments


def spans_for_time(
    segments: list[tuple[float, float, int, int]],
    index_end: int,
    start: float,
    end: float,
) -> tuple[float, float, list[Span]]:
    """Byte spans (header + whole segments) covering [start, end).

    Returns the covered time range, which is wider than requested because a
    segment can only be decoded from its beginning.
    """
    wanted = [
        segment for segment in segments if segment[1] > start and segment[0] < end
    ]
    if not wanted:
        raise VideoDownloadError("The requested time range is outside the media.")
    return (
        wanted[0][0],
        wanted[-1][1],
        [(0, index_end), (wanted[0][2], wanted[-1][3])],
    )


# --- ffmpeg -----------------------------------------------------------------


def run_ffmpeg(arguments: list[str]) -> None:
    try:
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", *arguments],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise VideoDownloadError(
            "ffmpeg is required to assemble the output. Install ffmpeg and "
            "run the command again."
        ) from exc
    if result.returncode != 0:
        raise VideoDownloadError(
            f"ffmpeg could not assemble the output: {result.stderr.strip()[-400:]}"
        )


def probe(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type:format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise VideoDownloadError(
            f"The output file is not readable media: {result.stderr.strip()[-300:]}"
        )
    return json.loads(result.stdout)


def verify_product(
    path: Path,
    *,
    video: bool,
    audio: bool,
    duration: float | None,
) -> None:
    """Check the finished file itself: tracks present/absent, time covered."""
    info = probe(path)
    kinds = {stream.get("codec_type") for stream in info.get("streams", ())}
    if ("video" in kinds) != video or ("audio" in kinds) != audio:
        raise VideoDownloadError(
            f"The output has tracks {sorted(kinds)}, expected "
            f"video={video} audio={audio}: {path}"
        )
    actual = float(info.get("format", {}).get("duration") or 0.0)
    if duration and abs(actual - duration) > max(2.0, duration * 0.02):
        raise VideoDownloadError(
            f"The output covers {actual:.1f}s, expected about {duration:.1f}s: {path}"
        )

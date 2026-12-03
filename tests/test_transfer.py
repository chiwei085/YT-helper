import gzip
import shutil
import subprocess
from itertools import pairwise
from pathlib import Path

import pytest

from yt_helper import transfer
from yt_helper.downloader import VideoDownloadError
from yt_helper.transfer import AccessExpired, TransferError

FIXTURES = Path(__file__).parent / "fixtures"
SOURCE = bytes(range(256)) * 2  # 512 bytes of "remote media"


class FakeServer:
    """Serves SOURCE by range; can fail chosen requests."""

    def __init__(self, monkeypatch, failures=None):
        self.requests = []
        self.failures = failures or {}
        monkeypatch.setattr(transfer, "CHUNK_BYTES", 100)
        monkeypatch.setattr(transfer, "WORKERS", 1)
        monkeypatch.setattr(transfer, "ATTEMPTS", 2)
        monkeypatch.setattr(transfer.time, "sleep", lambda _s: None)
        monkeypatch.setattr(transfer, "http_request", self.request)

    def request(self, url, *, headers=None, byte_range=None, data=None):
        self.requests.append((url, byte_range))
        failure = self.failures.get((url, byte_range[0]))
        if failure is not None:
            raise failure
        return SOURCE[byte_range[0] : byte_range[1] + 1]


def resolver(log):
    def resolve(refresh):
        log.append(refresh)
        return f"url-{sum(log)}", {}

    return resolve


def test_download_assembles_spans_and_cleans_up(tmp_path, monkeypatch):
    FakeServer(monkeypatch)
    dest = tmp_path / "a.bin"
    transfer.download(dest, [(0, 49), (300, 511)], resolver([]), "id")
    assert dest.read_bytes() == SOURCE[:50] + SOURCE[300:]
    assert not list(tmp_path.glob("*.part")) and not list(tmp_path.glob("*.json"))


def test_failed_download_keeps_finished_chunks_for_the_next_run(tmp_path, monkeypatch):
    dest = tmp_path / "a.bin"
    broken = FakeServer(monkeypatch, {("url-0", 300): TransferError("down")})
    with pytest.raises(TransferError):
        transfer.download(dest, [(0, 511)], resolver([]), "id")
    assert not dest.exists()

    healthy = FakeServer(monkeypatch)
    transfer.download(dest, [(0, 511)], resolver([]), "id")
    assert dest.read_bytes() == SOURCE
    done_first = {r[1][0] for r in broken.requests} - {300}
    assert {r[1][0] for r in healthy.requests}.isdisjoint(done_first)
    assert transfer.stats["reused"] == 100 * len(done_first)


def test_saved_chunks_of_another_stream_are_not_reused(tmp_path, monkeypatch):
    dest = tmp_path / "a.bin"
    FakeServer(monkeypatch, {("url-0", 300): TransferError("down")})
    with pytest.raises(TransferError):
        transfer.download(dest, [(0, 511)], resolver([]), "old-version")

    server = FakeServer(monkeypatch)
    transfer.download(dest, [(0, 511)], resolver([]), "new-version")
    assert len(server.requests) == 6  # everything fetched again


def test_expired_url_is_refreshed_without_losing_progress(tmp_path, monkeypatch):
    server = FakeServer(monkeypatch, {("url-0", 200): AccessExpired("403")})
    log = []
    dest = tmp_path / "a.bin"
    transfer.download(dest, [(0, 511)], resolver(log), "id")
    assert dest.read_bytes() == SOURCE
    assert log == [False, True]  # one refresh
    assert [r for r in server.requests if r[1][0] < 200] == [
        ("url-0", (0, 99)),
        ("url-0", (100, 199)),
    ]


def test_interrupt_stops_queued_chunks_and_keeps_finished_ones(tmp_path, monkeypatch):
    dest = tmp_path / "a.bin"
    server = FakeServer(monkeypatch, {("url-0", 200): KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        transfer.download(dest, [(0, 511)], resolver([]), "id")
    started = [r[1][0] for r in server.requests]
    # The worker may have begun one more chunk before the queue was dropped,
    # but the rest of the file is not fetched.
    assert started[:3] == [0, 100, 200] and len(started) < 6
    saved = set(started) - {200}

    # A caller that was interrupted elsewhere stops every job the same way.
    transfer.cancelled.set()
    idle = FakeServer(monkeypatch)
    with pytest.raises(TransferError, match="interrupted"):
        transfer.download(dest, [(0, 511)], resolver([]), "id")
    assert idle.requests == []

    transfer.cancelled.clear()
    resumed = FakeServer(monkeypatch)
    transfer.download(dest, [(0, 511)], resolver([]), "id")
    assert dest.read_bytes() == SOURCE
    assert {r[1][0] for r in resumed.requests} == {0, 100, 200, 300, 400, 500} - saved


def test_stream_yields_in_order_and_resumes_from_saved_bytes(tmp_path, monkeypatch):
    dest = tmp_path / "a.bin"
    FakeServer(monkeypatch)
    chunks = transfer.stream(dest, [(0, 511)], resolver([]), "id")
    assert next(chunks) == SOURCE[:100]  # usable before the download is done
    chunks.close()
    assert not dest.exists()

    server = FakeServer(monkeypatch)
    assert b"".join(transfer.stream(dest, [(0, 511)], resolver([]), "id")) == SOURCE
    assert dest.read_bytes() == SOURCE
    assert (("url-0", (0, 99))) not in server.requests


class FakeResponse:
    def __init__(self, status, content_range, body):
        self.status = status
        self.headers = {"Content-Range": content_range}
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


@pytest.mark.parametrize(
    ("response", "problem"),
    [
        (FakeResponse(200, None, b"x" * 10), "ignored"),  # whole file sent
        (FakeResponse(206, "bytes 0-9/100", b"x" * 10), "ignored"),  # wrong range
        (FakeResponse(206, "bytes 5-14/100", b"x" * 4), "cut short"),
    ],
)
def test_range_response_is_verified(monkeypatch, response, problem):
    monkeypatch.setattr(transfer, "urlopen", lambda *_a, **_k: response)
    with pytest.raises(TransferError, match=problem):
        transfer.http_request("https://media.invalid/x", byte_range=(5, 14))


def test_parse_sidx_maps_time_to_bytes_on_recorded_header():
    head = (FIXTURES / "audio_head.mp4").read_bytes()
    segments = transfer.parse_sidx(head)
    assert len(segments) == 22
    assert segments[0][2] == len(head)  # media starts right after the index
    assert segments[0][0] == 0.0 and segments[0][1] == pytest.approx(9.98, abs=0.01)
    assert all(a[1] == b[0] and a[3] + 1 == b[2] for a, b in pairwise(segments))

    start, end, spans = transfer.spans_for_time(segments, len(head) - 1, 60, 85)
    assert start == pytest.approx(59.91, abs=0.01) and end == pytest.approx(
        89.86, abs=0.01
    )
    assert spans == [(0, len(head) - 1), (segments[6][2], segments[8][3])]

    with pytest.raises(VideoDownloadError):
        transfer.spans_for_time(segments, len(head) - 1, 900, 950)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_verify_product_checks_tracks_and_duration(tmp_path):
    audio = tmp_path / "tone.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=3", str(audio)],
        check=True,
    )
    transfer.verify_product(audio, video=False, audio=True, duration=3.0)
    with pytest.raises(VideoDownloadError, match="tracks"):
        transfer.verify_product(audio, video=True, audio=True, duration=3.0)
    with pytest.raises(VideoDownloadError, match="covers"):
        transfer.verify_product(audio, video=False, audio=True, duration=60.0)


class GzipResponse:
    status = 200
    headers = {"Content-Encoding": "gzip"}  # noqa: RUF012

    def read(self):
        return gzip.compress(b"<html>page</html>")

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_unrequested_gzip_is_decoded(monkeypatch):
    monkeypatch.setattr(transfer, "urlopen", lambda *_a, **_k: GzipResponse())
    assert transfer.http_request("https://site.invalid/page") == b"<html>page</html>"

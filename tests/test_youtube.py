import json
from pathlib import Path

import pytest

from yt_helper import transfer, youtube
from yt_helper.transcription import Segment, TranscriptionError
from yt_helper.transfer import AccessDenied, ContentUnavailable, TransferError
from yt_helper.youtube import CaptionTrack

FIXTURES = Path(__file__).parent / "fixtures"

# --- URL intent -------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("90", 90),
        ("1:30", 90),
        ("1h2m3s", 3723),
    ],
)
def test_parse_time(text, seconds):
    assert youtube.parse_time(text) == seconds


def test_parse_time_rejects_garbage():
    with pytest.raises(ValueError, match="Not a time"):
        youtube.parse_time("soon")


def test_parse_target_keeps_video_playlist_and_time_apart():
    target = youtube.parse_target(
        "https://www.youtube.com/watch?v=abc123&list=PLxyz&t=1m30s&si=share"
    )
    assert (target.video_id, target.playlist_id, target.start) == (
        "abc123",
        "PLxyz",
        90,
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://youtu.be/abc123",
        "https://www.youtube.com/shorts/abc123",
    ],
)
def test_parse_target_video_forms(url):
    target = youtube.parse_target(url)
    assert target.video_id == "abc123" and target.playlist_id is None


def test_parse_target_playlist_and_foreign_urls():
    playlist = youtube.parse_target("https://www.youtube.com/playlist?list=PLxyz")
    assert (playlist.video_id, playlist.playlist_id) == (None, "PLxyz")
    foreign = youtube.parse_target("https://vimeo.com/123?list=PLxyz#frag")
    assert (foreign.video_id, foreign.playlist_id) == (None, None)
    assert foreign.url == "https://vimeo.com/123?list=PLxyz"


# --- recorded player response -----------------------------------------------


def test_parse_video_from_recorded_response(video):
    assert video.title.startswith("Rick Astley")
    assert video.duration == 213
    assert video.uploader == "Rick Astley"
    assert len(video.streams) == 27  # the challenge-protected one is dropped
    assert all(s.url and s.size and s.index_end for s in video.streams)
    assert {s.codec for s in video.streams} == {"avc1", "av01", "vp9", "mp4a", "opus"}
    assert [(t.language, t.kind) for t in video.captions[:2]] == [
        ("en", "manual"),
        ("en", "auto"),
    ]
    assert video.expires_at == 1000.0 + 21540 - 600


# --- format selection -------------------------------------------------------


def test_plan_full_video_copies_into_the_container(video):
    mp4 = youtube.make_plan(video, "video", "mp4")
    assert (mp4.video.height, mp4.video.codec, mp4.audio.codec) == (
        2160,
        "av01",
        "mp4a",
    )
    assert mp4.copy_video and mp4.copy_audio
    assert mp4.download_bytes == mp4.video.size + mp4.audio.size

    webm = youtube.make_plan(video, "video", "webm")
    assert (webm.video.height, webm.video.container, webm.audio.codec) == (
        2160,
        "webm",
        "opus",
    )
    assert webm.copy_video and webm.copy_audio


def test_plan_visual_only_has_no_audio_stream(video):
    plan = youtube.make_plan(video, "visual", "mp4")
    assert plan.audio is None and plan.video.kind == "video"


def test_plan_audio_copies_m4a_and_reencodes_wav(video):
    m4a = youtube.make_plan(video, "audio", "m4a")
    assert m4a.video is None and m4a.audio.itag == 140 and m4a.copy_audio
    wav = youtube.make_plan(video, "audio", "wav")
    assert not wav.copy_audio


def test_plan_asr_takes_the_smallest_adequate_indexed_audio(video):
    audio = youtube.make_plan(video, "asr", "m4a", indexed=True).audio
    assert audio.itag == 139 and audio.container == "mp4"
    full_quality = youtube.make_plan(video, "audio", "m4a").audio
    assert audio.size < full_quality.size / 2


def test_plan_for_time_ranges_only_uses_indexed_mp4(video):
    plan = youtube.make_plan(video, "video", "webm", indexed=True)
    assert plan.video.container == "mp4" and plan.audio.container == "mp4"
    assert plan.copy_video  # av01 fits webm
    assert not plan.copy_audio  # mp4a does not


def test_plan_prefers_original_audio_over_dubs(video):
    import dataclasses

    dub = dataclasses.replace(
        next(s for s in video.streams if s.itag == 140),
        bitrate=999_000,
        is_original=False,
        language="de",
    )
    dubbed = dataclasses.replace(video, streams=(*video.streams, dub))
    assert youtube.make_plan(dubbed, "audio", "m4a").audio.is_original


# --- captions ---------------------------------------------------------------


def test_pick_caption_prefers_manual_track_in_the_spoken_language(video):
    assert youtube.pick_caption(video.captions).language == "en"
    assert youtube.pick_caption(video.captions).kind == "manual"
    assert youtube.pick_caption(video.captions, "ja").language == "ja"
    assert youtube.pick_caption(video.captions, "pt").language == "pt-BR"
    assert youtube.pick_caption(video.captions, "fr") is None


def test_pick_caption_uses_auto_track_only_when_allowed():
    tracks = (CaptionTrack("en", "auto", "English (auto)", "u"),)
    assert youtube.pick_caption(tracks) is None
    assert youtube.pick_caption(tracks, allow_auto=True).kind == "auto"


def test_parse_json3_drops_rolling_repeats_and_overlaps():
    raw = json.dumps(
        {
            "events": [
                {"tStartMs": 0, "dDurationMs": 1000},  # window setup, no text
                {
                    "tStartMs": 1000,
                    "dDurationMs": 5000,
                    "segs": [{"utf8": "hello"}, {"utf8": " world"}],
                },
                {
                    "tStartMs": 3000,
                    "dDurationMs": 2000,
                    "aAppend": 1,
                    "segs": [{"utf8": "\n"}],
                },
                {
                    "tStartMs": 4000,
                    "dDurationMs": 3000,
                    "segs": [{"utf8": "second\nline"}],
                },
            ]
        }
    ).encode()
    assert youtube.parse_json3(raw, "auto captions (en)") == [
        Segment(1.0, "hello world", 4.0, "auto captions (en)"),
        Segment(4.0, "second line", 7.0, "auto captions (en)"),
    ]
    with pytest.raises(TransferError):
        youtube.parse_json3(b"<html>", "x")


def test_caption_gaps_finds_long_uncaptioned_stretches():
    segments = [Segment(5, "a", 10), Segment(12, "b", 20), Segment(70, "c", 80)]
    assert youtube.caption_gaps(segments, 0, 200) == [(20, 70), (80, 200)]


# --- route memory -----------------------------------------------------------


def test_route_failure_is_scoped_to_its_video_and_expires(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(youtube.time, "time", lambda: now[0])
    first = youtube._route_order("A")[0]
    youtube._record_route(first, "A", "media", ok=False)
    youtube._record_route(first, "A", "player", ok=True)  # does not clear it

    assert youtube._route_order("A")[-1] == first
    assert youtube._route_order("B")[-1] != first or len(youtube._CLIENTS) == 1

    now[0] += youtube._ROUTE_AVOID_WINDOW + 1
    assert youtube._route_order("A")[-1] != first

    youtube._record_route(first, "A", "media", ok=False)
    youtube._record_route(first, "A", "media", ok=True)  # delivered media clears it
    assert first not in youtube._route_order("A")[-1:] or len(youtube._CLIENTS) == 1


def fake_innertube(responses, calls):
    def innertube(endpoint, body, context, client_id):
        calls.append((endpoint, context["clientName"], body))
        response = (
            responses[len(calls) - 1] if isinstance(responses, list) else responses
        )
        return response(body) if callable(response) else response

    return innertube


REFUSED = {"playabilityStatus": {"status": "LOGIN_REQUIRED", "reason": "Sign in"}}


def test_fetch_video_tries_next_client_and_reuses_the_response(
    monkeypatch, player_response
):
    calls = []
    monkeypatch.setattr(
        youtube, "_innertube", fake_innertube([REFUSED, player_response], calls)
    )
    first, second = list(youtube._CLIENTS)[:2]

    video = youtube.fetch_video("dQw4w9WgXcQ")
    assert video.client == second and len(calls) == 2

    assert youtube.fetch_video("dQw4w9WgXcQ") is video  # same process
    youtube._videos.clear()
    assert youtube.fetch_video("dQw4w9WgXcQ").title == video.title  # later command
    assert len(calls) == 2  # title, captions, formats: all from one response
    assert youtube._route_order("dQw4w9WgXcQ")[-1] == first


def test_fetch_video_refresh_replaces_access_and_avoids_the_failed_client(
    monkeypatch, player_response
):
    calls = []
    monkeypatch.setattr(youtube, "_innertube", fake_innertube(player_response, calls))
    used = youtube.fetch_video("dQw4w9WgXcQ").client
    refreshed = youtube.fetch_video("dQw4w9WgXcQ", refresh=True)
    assert len(calls) == 2 and refreshed.client != used


def test_fetch_video_expired_response_is_not_reused(monkeypatch, player_response):
    calls = []
    monkeypatch.setattr(youtube, "_innertube", fake_innertube(player_response, calls))
    youtube.fetch_video("dQw4w9WgXcQ")
    real_time = youtube.time.time()
    monkeypatch.setattr(youtube.time, "time", lambda: real_time + 7 * 3600)
    youtube.fetch_video("dQw4w9WgXcQ")
    assert len(calls) == 2


def test_fetch_video_tells_missing_content_from_refused_access(monkeypatch):
    monkeypatch.setattr(youtube, "_innertube", fake_innertube(REFUSED, []))
    with pytest.raises(AccessDenied, match="Sign in"):
        youtube.fetch_video("x")

    gone = {"playabilityStatus": {"status": "ERROR", "reason": "Video unavailable"}}
    monkeypatch.setattr(youtube, "_innertube", fake_innertube(gone, []))
    with pytest.raises(ContentUnavailable, match="unavailable"):
        youtube.fetch_video("y")


# --- playlists --------------------------------------------------------------


def test_playlist_yields_first_page_before_requesting_the_next(monkeypatch):
    pages = json.loads((FIXTURES / "playlist.json").read_text(encoding="utf-8"))
    calls = []
    monkeypatch.setattr(
        youtube,
        "_innertube",
        fake_innertube([pages["first"], pages["second"], pages["last"]], calls),
    )
    title, items = youtube.open_playlist("PLxyz")
    assert title == "Uploads from YouTube"
    assert calls[0][2] == {"browseId": "VLPLxyz"}

    first_page = [next(items) for _ in range(3)]
    assert len(calls) == 1  # work can start now
    rest = list(items)
    assert calls[1][2] == {"continuation": "TOKEN-2"}
    assert [item.position for item in first_page + rest] == [1, 2, 3, 4, 5]
    assert len({item.video_id for item in first_page + rest}) == 5

    snapshot = json.loads(
        (youtube.CACHE_DIR / "playlists" / "PLxyz.json").read_text(encoding="utf-8")
    )
    assert [item["video_id"] for item in snapshot["items"]] == [
        item.video_id for item in first_page + rest
    ]


def test_missing_playlist_is_content_unavailable(monkeypatch):
    monkeypatch.setattr(youtube, "_innertube", fake_innertube({"alerts": []}, []))
    with pytest.raises(ContentUnavailable):
        youtube.open_playlist("PLnope")


# --- transcription orchestration --------------------------------------------


@pytest.fixture
def transcribing(monkeypatch, video):
    """Captions and recognition replaced by scripted results."""
    state = {"captions": [], "asr_calls": []}

    def asr(_video, start, end, *, align, on_segments=None):
        state["asr_calls"].append((start, end))
        if state.get("asr_silent"):
            raise TranscriptionError("nothing")
        return [Segment((start or 0) + 1, "recognised")], "English", "CUDA"

    monkeypatch.setattr(youtube, "fetch_video", lambda _id, refresh=False: video)
    monkeypatch.setattr(youtube, "fetch_caption", lambda _v, _t: state["captions"])
    monkeypatch.setattr(youtube, "_asr_segments", asr)
    return state


def test_transcribe_uses_good_captions_as_parsed_segments(transcribing, tmp_path):
    transcribing["captions"] = [
        Segment(1.4, "one", 100, "manual captions (en)"),
        Segment(110, "two", 205, "manual captions (en)"),
    ]
    result = youtube.transcribe("dQw4w9WgXcQ", tmp_path)
    assert result.source == "manual captions (en)" and result.language == "en"
    assert (
        result.output_path.read_text(encoding="utf-8") == "[1.4s] one\n[110.0s] two\n"
    )
    assert transcribing["asr_calls"] == []


def test_transcribe_falls_back_to_speech_when_captions_are_thin(transcribing, tmp_path):
    transcribing["captions"] = [Segment(1, "intro only", 20, "manual captions (en)")]
    messages = []
    result = youtube.transcribe("dQw4w9WgXcQ", tmp_path, notify=messages.append)
    assert result.source == "qwen" and transcribing["asr_calls"] == [(None, None)]
    assert any("Captions span only" in message for message in messages)


def test_transcribe_caption_failure_falls_back_to_speech(
    transcribing, tmp_path, monkeypatch
):
    def broken(_video, _track):
        raise TransferError("403")

    monkeypatch.setattr(youtube, "fetch_caption", broken)
    assert youtube.transcribe("dQw4w9WgXcQ", tmp_path).source == "qwen"


def test_transcribe_fill_gaps_recognises_only_the_uncaptioned_part(
    transcribing, tmp_path
):
    transcribing["captions"] = [
        Segment(0, "start", 50, "manual captions (en)"),
        Segment(150, "end", 213, "manual captions (en)"),
    ]
    result = youtube.transcribe("dQw4w9WgXcQ", tmp_path, fill_gaps=True)
    assert transcribing["asr_calls"] == [(50, 150)]
    assert result.output_path.read_text(encoding="utf-8").splitlines() == [
        "[0.0s] start",
        "[51.0s] recognised",
        "[150.0s] end",
    ]
    assert "qwen for gaps" in result.source


def test_transcribe_range_clips_captions_and_names_the_file(transcribing, tmp_path):
    transcribing["captions"] = [
        Segment(float(t), f"line {t}", t + 9.0, "manual captions (en)")
        for t in range(0, 200, 10)
    ]
    result = youtube.transcribe("dQw4w9WgXcQ", tmp_path, start=60, end=90, fmt="srt")
    assert result.output_path.name.endswith("[60-90s].srt")
    text = result.output_path.read_text(encoding="utf-8")
    assert "line 60" in text and "line 80" in text and "line 90" not in text
    assert "00:01:00,000 --> 00:01:09,000" in text


# --- visitor id from the watch page -----------------------------------------


@pytest.fixture
def watch_page(monkeypatch):
    """Restores the real _visitor_data and serves a watch page for it."""
    monkeypatch.undo()
    pages = []

    def http_request(url, *, headers=None, data=None, byte_range=None):
        pages.append(url)
        return b'<script>ytcfg.set({"VISITOR_DATA":"abc\\u003d\\u003d"})</script>'

    monkeypatch.setattr(transfer, "http_request", http_request)
    return pages


def test_visitor_id_is_read_once_and_reused_across_videos(
    watch_page, monkeypatch, tmp_path
):
    monkeypatch.setattr(youtube, "CACHE_DIR", tmp_path)
    assert youtube._visitor_data("A") == ("abc==", False)
    assert youtube._visitor_data("B") == ("abc==", True)
    assert watch_page == ["https://www.youtube.com/watch?v=A"]
    assert youtube._visitor_data("B", fresh=True) == ("abc==", False)

    real_time = youtube.time.time()
    monkeypatch.setattr(
        youtube.time, "time", lambda: real_time + youtube._VISITOR_TTL + 1
    )
    assert youtube._visitor_data("C") == ("abc==", False)
    assert len(watch_page) == 3


def test_missing_watch_page_does_not_block_the_request(monkeypatch, tmp_path):
    def down(url, **_kwargs):
        raise TransferError("offline")

    monkeypatch.undo()
    monkeypatch.setattr(youtube, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(transfer, "http_request", down)
    assert youtube._visitor_data("A") == (None, False)


def test_player_request_carries_the_visitor_id(monkeypatch, player_response, tmp_path):
    sent = []

    def http_request(url, *, headers=None, data=None, byte_range=None):
        sent.append((headers, json.loads(data)))
        return json.dumps(player_response).encode()

    monkeypatch.setattr(
        youtube, "_visitor_data", lambda _id, fresh=False: ("abc==", True)
    )
    monkeypatch.setattr(transfer, "http_request", http_request)
    youtube.fetch_video("dQw4w9WgXcQ")
    headers, body = sent[0]
    assert headers["X-Goog-Visitor-Id"] == "abc=="
    assert body["context"]["client"]["visitorData"] == "abc=="


def test_stale_visitor_id_is_replaced_once_when_every_client_refuses(
    monkeypatch, player_response
):
    asked = []

    def visitor(_id, fresh=False):
        asked.append(fresh)
        return ("new" if fresh else "old"), not fresh

    def innertube(endpoint, body, context, client_id):
        return player_response if context["visitorData"] == "new" else REFUSED

    monkeypatch.setattr(youtube, "_visitor_data", visitor)
    monkeypatch.setattr(youtube, "_innertube", innertube)
    assert youtube.fetch_video("dQw4w9WgXcQ").title.startswith("Rick")
    assert asked == [False, True]

    youtube._videos.clear()
    monkeypatch.setattr(youtube, "_innertube", lambda *_a: REFUSED)
    asked.clear()
    with pytest.raises(AccessDenied):
        youtube.fetch_video("other")
    assert asked == [False, True]  # asked again once, then gave up

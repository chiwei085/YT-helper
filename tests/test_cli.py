from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from yt_helper import youtube
from yt_helper.cli import (
    _analyze_url_target,
    _clean_url,
    _queue_batch_url,
    _resolve_output_dir,
    app,
)
from yt_helper.downloader import (
    AudioFormat,
    MediaFormatInfo,
    MediaInfo,
    SubtitleDownloadResult,
    VideoDownloadError,
    VideoFormat,
)
from yt_helper.transcription import TranscriptionError, TranscriptionResult
from yt_helper.transfer import AccessDenied, ContentUnavailable
from yt_helper.youtube import PlaylistItem

runner = CliRunner()
VIDEO = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
PLAYLIST = "https://www.youtube.com/playlist?list=PLxyz"

# --- small helpers ----------------------------------------------------------


def test_resolve_output_dir_defaults_to_user_downloads():
    result = _resolve_output_dir(None)
    assert result == (Path.home() / "Downloads" / "yt-helper").resolve()


def test_resolve_output_dir_uses_provided_path(tmp_path):
    assert _resolve_output_dir(tmp_path) == tmp_path.resolve()


@pytest.mark.parametrize(
    "pasted",
    [
        "https://www.youtube.com/watch\\?v\\=dQw4w9WgXcQ",
        "  <https://www.youtube.com/watch?v=dQw4w9WgXcQ>  ",
        '"https://www.youtube.com/watch?v=dQw4w9WgXcQ"',
        "www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ​",
    ],
)
def test_analyze_url_target_normalizes_pasted_urls(pasted):
    assert _analyze_url_target(pasted).canonical_url == VIDEO


def test_clean_url_leaves_a_clean_url_alone():
    assert _clean_url(VIDEO) == VIDEO


# --- URL intent -------------------------------------------------------------


def test_playlist_url_is_a_playlist():
    target = _analyze_url_target(PLAYLIST)
    assert target.is_playlist and target.dedupe_key == "youtube-playlist:PLxyz"


def test_video_inside_a_playlist_is_that_video_unless_asked():
    url = f"{VIDEO}&list=PLxyz&t=90"
    target = _analyze_url_target(url)
    assert not target.is_playlist
    assert (target.video_id, target.playlist_id, target.start) == (
        "dQw4w9WgXcQ",
        "PLxyz",
        90,
    )
    assert target.canonical_url == VIDEO

    whole = _analyze_url_target(url, whole_playlist=True)
    assert whole.is_playlist and whole.canonical_url == PLAYLIST


def test_all_video_url_forms_share_one_identity():
    keys = {
        _analyze_url_target(url).dedupe_key
        for url in (
            "https://youtu.be/dQw4w9WgXcQ",
            VIDEO,
            "https://m.youtube.com/watch?v=dQw4w9WgXcQ&feature=share",
            "https://www.youtube.com/shorts/dQw4w9WgXcQ",
            "https://www.youtube.com/embed/dQw4w9WgXcQ",
        )
    }
    assert keys == {"youtube:dQw4w9WgXcQ"}


def test_other_sites_pass_through_without_fragment():
    target = _analyze_url_target("https://vimeo.com/123456789#t=10")
    assert target.canonical_url == "https://vimeo.com/123456789"
    assert target.video_id is None and not target.is_playlist


def test_queue_skips_the_same_video_in_another_url_form():
    urls: list[str] = []
    seen: set[str] = set()
    _queue_batch_url("https://youtu.be/dQw4w9WgXcQ", urls, seen)
    _queue_batch_url(f"{VIDEO}&list=PLxyz", urls, seen)
    _queue_batch_url(PLAYLIST, urls, seen)
    assert urls == [VIDEO, PLAYLIST]


# --- info -------------------------------------------------------------------


def test_info_youtube_previews_the_plans_that_commands_execute(video):
    with patch.object(youtube, "fetch_video", return_value=video):
        result = runner.invoke(app, ["info", VIDEO])
    assert result.exit_code == 0
    assert "Captions: en (manual), en (auto)" in result.output
    plan = youtube.make_plan(video, "video", "mp4")
    assert f"{plan.download_bytes / 1048576:.1f} MiB | copy" in result.output
    assert "transcribe (speech recognition): mp4a 48kbps" in result.output


def test_info_other_site_uses_yt_dlp():
    media = MediaInfo(
        title="Clip",
        duration_seconds=65,
        uploader="Someone",
        subtitles_available=False,
        estimated_size_bytes=1048576,
        formats=(MediaFormatInfo("1", "mp4", "720p", 1048576),),
    )
    with patch("yt_helper.cli.fetch_media_info", return_value=media) as fetch:
        result = runner.invoke(app, ["info", "https://vimeo.com/1"])
    assert result.exit_code == 0 and "Title: Clip" in result.output
    fetch.assert_called_once_with("https://vimeo.com/1")


def test_info_failure_exits_non_zero():
    with (
        patch.object(youtube, "fetch_video", side_effect=ContentUnavailable("gone")),
        patch("yt_helper.cli.fetch_media_info") as fallback,
    ):
        result = runner.invoke(app, ["info", VIDEO])
    assert result.exit_code == 1 and "gone" in result.output
    fallback.assert_not_called()


# --- download ---------------------------------------------------------------


def test_download_youtube_uses_own_path(tmp_path):
    with patch.object(youtube, "download", return_value=tmp_path / "v.mp4") as own:
        result = runner.invoke(
            app, ["download", "-o", str(tmp_path), f"{VIDEO}&list=PLxyz"]
        )
    assert result.exit_code == 0, result.output
    own.assert_called_once_with(
        "dQw4w9WgXcQ", tmp_path.resolve(), "video", "mp4", start=None, end=None
    )
    assert "pass --playlist" in result.output


@pytest.mark.parametrize(
    ("arguments", "purpose", "container"),
    [
        (["-m", "audio", "-f", "m4a"], "audio", "m4a"),
        (["-m", "visual-only", "-v", "webm"], "visual", "webm"),
    ],
)
def test_download_modes_map_to_purposes(tmp_path, arguments, purpose, container):
    with patch.object(youtube, "download", return_value=None) as own:
        result = runner.invoke(
            app, ["download", "-o", str(tmp_path), *arguments, VIDEO]
        )
    assert result.exit_code == 0, result.output
    assert own.call_args.args[2:] == (purpose, container)


def test_download_time_range_is_parsed_and_passed(tmp_path):
    with patch.object(youtube, "download", return_value=None) as own:
        result = runner.invoke(
            app,
            [
                "download",
                "-o",
                str(tmp_path),
                "--start",
                "1:00",
                "--end",
                "1m20s",
                VIDEO,
            ],
        )
    assert result.exit_code == 0, result.output
    assert own.call_args.kwargs == {"start": 60.0, "end": 80.0}


def test_download_rejects_a_backwards_range(tmp_path):
    result = runner.invoke(app, ["download", "--start", "90", "--end", "30", VIDEO])
    assert result.exit_code != 0 and "--end must be later" in result.output


def test_download_falls_back_to_yt_dlp_when_access_is_refused(tmp_path):
    with (
        patch.object(youtube, "download", side_effect=AccessDenied("not a bot")),
        patch(
            "yt_helper.cli.download_video", return_value=tmp_path / "v.mp4"
        ) as legacy,
    ):
        result = runner.invoke(app, ["download", "-o", str(tmp_path), VIDEO])
    assert result.exit_code == 0, result.output
    legacy.assert_called_once_with(
        VIDEO, tmp_path.resolve(), video_format=VideoFormat.MP4, is_playlist=False
    )
    assert "trying yt-dlp" in result.output


def test_download_does_not_fall_back_for_missing_content_or_ranges(tmp_path):
    with (
        patch.object(youtube, "download", side_effect=ContentUnavailable("removed")),
        patch("yt_helper.cli.download_video") as legacy,
    ):
        result = runner.invoke(app, ["download", "-o", str(tmp_path), VIDEO])
    assert result.exit_code == 1 and "removed" in result.output
    legacy.assert_not_called()

    with (
        patch.object(youtube, "download", side_effect=AccessDenied("no")),
        patch("yt_helper.cli.download_video") as legacy,
    ):
        result = runner.invoke(app, ["download", "--start", "10", VIDEO])
    assert result.exit_code == 1
    legacy.assert_not_called()


def test_download_other_site_goes_to_yt_dlp(tmp_path):
    with (
        patch.object(youtube, "download") as own,
        patch("yt_helper.cli.download_audio", return_value=None) as legacy,
    ):
        result = runner.invoke(
            app, ["download", "-m", "audio", "-o", str(tmp_path), "https://vimeo.com/1"]
        )
    assert result.exit_code == 0, result.output
    own.assert_not_called()
    legacy.assert_called_once_with(
        "https://vimeo.com/1",
        tmp_path.resolve(),
        audio_format=AudioFormat.WAV,
        is_playlist=False,
    )


def playlist_of(*video_ids, unavailable=()):
    items = [
        PlaylistItem(video_id, f"Title {video_id}", index, video_id not in unavailable)
        for index, video_id in enumerate(video_ids, start=1)
    ]
    return patch.object(youtube, "open_playlist", return_value=("My list", iter(items)))


def test_download_playlist_continues_past_failures_and_skips_repeats(tmp_path):
    def download(video_id, *_args, **_kwargs):
        if video_id == "bad":
            raise ContentUnavailable("removed")
        return tmp_path / f"{video_id}.mp4"

    with (
        playlist_of("a", "bad", "a", "gone", "b", unavailable={"gone"}),
        patch.object(youtube, "download", side_effect=download) as own,
    ):
        result = runner.invoke(app, ["download", "-o", str(tmp_path), PLAYLIST])
    assert result.exit_code == 0, result.output
    assert [call.args[0] for call in own.call_args_list] == ["a", "bad", "b"]
    assert "Successful: 2" in result.output and "Failed: 2" in result.output
    assert "Already processed" in result.output and "Unavailable" in result.output


def test_download_playlist_listing_failure_falls_back_to_yt_dlp(tmp_path):
    with (
        patch.object(
            youtube, "open_playlist", side_effect=VideoDownloadError("layout")
        ),
        patch("yt_helper.cli.download_video", return_value=None) as legacy,
    ):
        result = runner.invoke(app, ["download", "-o", str(tmp_path), PLAYLIST])
    assert result.exit_code == 0, result.output
    legacy.assert_called_once_with(
        PLAYLIST, tmp_path.resolve(), video_format=VideoFormat.MP4, is_playlist=True
    )


def test_batch_processes_a_video_once_across_urls_and_playlists(tmp_path):
    with (
        patch(
            "yt_helper.cli._collect_batch_urls",
            return_value=[PLAYLIST, "https://youtu.be/b", "https://youtu.be/c"],
        ),
        playlist_of("a", "b"),
        patch.object(youtube, "download", return_value=None) as own,
    ):
        result = runner.invoke(app, ["batch", "-o", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert [call.args[0] for call in own.call_args_list] == ["a", "b", "c"]


# --- transcribe -------------------------------------------------------------


def test_transcribe_passes_options_to_own_path(tmp_path):
    done = TranscriptionResult(tmp_path / "t.srt", "qwen", "CUDA", "English")
    with patch.object(youtube, "transcribe", return_value=done) as own:
        result = runner.invoke(
            app,
            [
                "transcribe",
                "-d",
                str(tmp_path),
                "--start",
                "10",
                "--end",
                "70",
                "--lang",
                "zh-TW",
                "--captions",
                "auto",
                "--format",
                "srt",
                "--no-align",
                "--fill-gaps",
                VIDEO,
            ],
        )
    assert result.exit_code == 0, result.output
    assert own.call_args.args == ("dQw4w9WgXcQ", tmp_path.resolve(), None)
    options = dict(own.call_args.kwargs)
    options.pop("notify")
    assert options == {
        "start": 10.0,
        "end": 70.0,
        "language": "zh-TW",
        "captions": "auto",
        "fmt": "srt",
        "align": False,
        "fill_gaps": True,
    }
    assert "Source: qwen" in result.output and "Accelerator: CUDA" in result.output


def test_transcribe_fallback_parses_subtitles_instead_of_copying_vtt(tmp_path):
    def subtitles(_url, scratch, _language):
        scratch.mkdir(parents=True, exist_ok=True)
        path = scratch / "Clip [1].en.vtt"
        path.write_text("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nhi <b>there</b>\n")
        return SubtitleDownloadResult(path, "en", "vtt")

    with patch("yt_helper.cli.download_native_subtitles", side_effect=subtitles):
        result = runner.invoke(
            app, ["transcribe", "-d", str(tmp_path), "https://vimeo.com/1"]
        )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "Clip [1].txt").read_text() == "[1.0s] hi there\n"


def test_transcribe_fallback_keeps_audio_when_recognition_fails(tmp_path):
    audio = tmp_path / "kept.webm"

    def fake_audio(_url, scratch, audio_format):
        assert audio_format is None  # source audio, no WAV conversion
        audio.write_bytes(b"audio")
        return audio

    with (
        patch("yt_helper.cli.download_native_subtitles", return_value=None),
        patch("yt_helper.cli.download_audio", side_effect=fake_audio),
        patch("yt_helper.cli.transcribe_media", side_effect=TranscriptionError("oom")),
    ):
        result = runner.invoke(
            app, ["transcribe", "-d", str(tmp_path), "https://vimeo.com/1"]
        )
    assert result.exit_code == 1 and "oom" in result.output
    assert audio.exists()


def test_transcribe_playlist_continues_on_error(tmp_path):
    def transcribe(video_id, output_dir, _output_path, **_options):
        if video_id == "bad":
            raise TranscriptionError("no speech")
        return TranscriptionResult(output_dir / f"{video_id}.txt", "qwen")

    with (
        playlist_of("a", "bad", "b"),
        patch.object(youtube, "transcribe", side_effect=transcribe),
    ):
        result = runner.invoke(app, ["transcribe", "-d", str(tmp_path), PLAYLIST])
    assert result.exit_code == 0, result.output
    assert "Successful: 2" in result.output and "Failed: 1" in result.output


def test_transcribe_playlist_rejects_single_output_path(tmp_path):
    result = runner.invoke(app, ["transcribe", "-o", str(tmp_path / "x.txt"), PLAYLIST])
    assert result.exit_code != 0 and "--output cannot be used" in result.output


# --- cache ------------------------------------------------------------------


def test_cache_reports_and_clears():
    (youtube.CACHE_DIR / "v").mkdir(parents=True)
    (youtube.CACHE_DIR / "v" / "audio.mp4").write_bytes(b"x" * 2048)
    assert "0.0 MiB" in runner.invoke(app, ["cache"]).output
    assert "Cleared" in runner.invoke(app, ["cache", "--clear"]).output
    assert not youtube.CACHE_DIR.exists()


# --- BiliBili ---------------------------------------------------------------

BILIBILI = "https://www.bilibili.com/video/BV1xx411c7mD"


def test_bilibili_video_uses_the_own_path_with_ranges(tmp_path):
    with patch.object(youtube, "download", return_value=None) as own:
        result = runner.invoke(
            app, ["download", "-o", str(tmp_path), "--start", "60", f"{BILIBILI}/?p=2"]
        )
    assert result.exit_code == 0, result.output
    assert own.call_args.args[0] == "bilibili-BV1xx411c7mD-p2"
    assert own.call_args.kwargs == {"start": 60.0, "end": None}


def test_bilibili_falls_back_to_yt_dlp_with_its_own_url(tmp_path):
    with (
        patch.object(youtube, "download", side_effect=AccessDenied("risk control")),
        patch("yt_helper.cli.download_video", return_value=None) as legacy,
    ):
        result = runner.invoke(
            app, ["download", "-o", str(tmp_path), f"{BILIBILI}?p=2"]
        )
    assert result.exit_code == 0, result.output
    assert legacy.call_args.args[0] == f"{BILIBILI}?p=2"


def test_bilibili_playlist_flag_processes_every_part(tmp_path):
    items = [
        PlaylistItem("bilibili-BV1xx411c7mD", "Intro", 1),
        PlaylistItem("bilibili-BV1xx411c7mD-p2", "Main", 2),
    ]
    with (
        patch.object(
            youtube, "open_playlist", return_value=("Series", iter(items))
        ) as listing,
        patch.object(
            youtube,
            "transcribe",
            return_value=TranscriptionResult(tmp_path / "t.txt", "qwen"),
        ) as own,
    ):
        result = runner.invoke(
            app, ["transcribe", "-d", str(tmp_path), "--playlist", BILIBILI]
        )
    assert result.exit_code == 0, result.output
    listing.assert_called_once_with("bilibili-BV1xx411c7mD")
    assert [call.args[0] for call in own.call_args_list] == [
        item.video_id for item in items
    ]

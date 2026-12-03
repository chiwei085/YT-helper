import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from yt_helper import transfer, youtube
from yt_helper.downloader import (
    AudioFormat,
    MediaInfo,
    VideoDownloadError,
    VideoFormat,
    download_audio,
    download_native_subtitles,
    download_video,
    download_video_only,
    fetch_media_info,
    fetch_playlist_info,
)
from yt_helper.transcription import (
    TranscriptionError,
    TranscriptionResult,
    parse_vtt,
    transcribe_media,
    write_segments,
)


class DownloadMode(StrEnum):
    """Supported download output modes."""

    FULL_VIDEO = "full-video"
    VISUAL_ONLY = "visual-only"
    AUDIO = "audio"


class CaptionPolicy(StrEnum):
    """Which source captions may stand in for speech recognition."""

    MANUAL = "manual"
    AUTO = "auto"
    NONE = "none"


class TranscriptFormat(StrEnum):
    TXT = "txt"
    SRT = "srt"


@dataclass(frozen=True)
class UrlTarget:
    """What a URL identifies and the scope this command will work on."""

    canonical_url: str
    dedupe_key: str
    is_playlist: bool
    video_id: str | None = None
    playlist_id: str | None = None
    start: float | None = None


app = typer.Typer(
    add_completion=False,
    help="Download media with a guided CLI.",
    no_args_is_help=False,
    rich_markup_mode="rich",
)

DEFAULT_OUTPUT_DIR = Path.home() / "Downloads" / "yt-helper"

ModeOption = Annotated[
    DownloadMode,
    typer.Option(
        "--mode",
        "-m",
        case_sensitive=False,
        help="Choose whether to download full video, visual-only, or audio.",
    ),
]
OutputDirOption = Annotated[
    Path | None,
    typer.Option(
        "--output-dir",
        "-o",
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=False,
        help=(
            "Directory where downloaded files will be saved. "
            "Defaults to ~/Downloads/yt-helper"
        ),
    ),
]
AudioFormatOption = Annotated[
    AudioFormat,
    typer.Option(
        "--audio-format",
        "-f",
        case_sensitive=False,
        help="Audio format used when --mode audio is selected.",
    ),
]
VideoFormatOption = Annotated[
    VideoFormat,
    typer.Option(
        "--video-format",
        "-v",
        case_sensitive=False,
        help=(
            "Video container used when --mode full-video or visual-only is selected."
        ),
    ),
]
PlaylistOption = Annotated[
    bool,
    typer.Option(
        "--playlist",
        help=(
            "When the URL names both a video and a playlist, process the whole "
            "playlist instead of that one video."
        ),
    ),
]
StartOption = Annotated[
    str | None,
    typer.Option(
        "--start",
        help="Start of the time range (90, 1:30, 1h2m3s). YouTube and BiliBili.",
    ),
]
EndOption = Annotated[
    str | None,
    typer.Option("--end", help="End of the time range. YouTube and BiliBili."),
]


def _resolve_output_dir(output_dir: Path | None) -> Path:
    return (output_dir or DEFAULT_OUTPUT_DIR).expanduser().resolve()


def _clean_url(url: str) -> str:
    """Normalize a pasted URL: shell escapes, wrapping punctuation, bare hostnames."""
    # Shells escape "?" and "=" on paste; browsers and chat apps add wrappers.
    cleaned = url.strip().strip("<>\"'").replace("\\", "")
    # Drops stray whitespace and zero-width characters from rich-text copies.
    cleaned = "".join(
        char for char in cleaned if char.isprintable() and not char.isspace()
    )
    if cleaned and "://" not in cleaned:
        cleaned = f"https://{cleaned}"

    return cleaned


def _prompt_for_video_url(initial_value: str | None = None) -> str:
    if initial_value and _clean_url(initial_value):
        return _clean_url(initial_value)

    typer.echo()
    typer.secho("No video URL was provided.", fg=typer.colors.YELLOW, bold=True)
    typer.echo("Paste a video URL below to start the download.")
    typer.echo("Examples: https://www.youtube.com/watch?v=... or https://youtu.be/...")
    typer.echo()

    while True:
        url = _clean_url(typer.prompt("Video URL", prompt_suffix=": "))
        if url.startswith(("http://", "https://")):
            return url

        typer.secho(
            "Please enter a valid URL that starts with http:// or https://.",
            fg=typer.colors.RED,
        )


def _analyze_url_target(url: str, *, whole_playlist: bool = False) -> UrlTarget:
    """Decide the work scope. A video inside a playlist is that video unless
    the whole playlist is asked for."""
    target = youtube.parse_target(_clean_url(url))
    if target.playlist_id and (whole_playlist or not target.video_id):
        return UrlTarget(
            canonical_url=target.playlist_url,
            dedupe_key=f"youtube-playlist:{target.playlist_id}",
            is_playlist=True,
            playlist_id=target.playlist_id,
        )
    if target.video_id:
        return UrlTarget(
            canonical_url=target.video_url,
            dedupe_key=(
                target.video_id
                if target.video_id.startswith(youtube.BILIBILI_PREFIX)
                else f"youtube:{target.video_id}"
            ),
            is_playlist=False,
            video_id=target.video_id,
            playlist_id=target.playlist_id,
            start=target.start,
        )
    return UrlTarget(
        canonical_url=target.url,
        dedupe_key=target.url,
        is_playlist=False,
    )


def _parse_range(
    start: str | None, end: str | None
) -> tuple[float | None, float | None]:
    try:
        start_seconds = youtube.parse_time(start) if start else None
        end_seconds = youtube.parse_time(end) if end else None
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if (
        start_seconds is not None
        and end_seconds is not None
        and end_seconds <= start_seconds
    ):
        raise typer.BadParameter("--end must be later than --start.")
    return start_seconds, end_seconds


def _render_target(target: UrlTarget, ranged: bool) -> None:
    typer.echo(f"Source URL: {target.canonical_url}")
    if target.is_playlist:
        typer.echo("Detected target type: playlist")
    elif target.playlist_id:
        typer.echo(
            "Pass --playlist to process every part or the collection of this video."
            if target.playlist_id.startswith(youtube.BILIBILI_PREFIX)
            else "The link is part of a playlist; pass --playlist to process it all."
        )
    if target.start and not ranged:
        typer.echo(
            f"The link points at {target.start:.0f}s; pass --start to cut from there."
        )


def _warn(message: str) -> None:
    typer.secho(message, fg=typer.colors.YELLOW)


def _render_stats(started: float) -> None:
    stats = transfer.stats
    if not stats["requests"]:
        return
    typer.echo(
        f"Stats: {time.monotonic() - started:.1f}s elapsed | "
        f"{stats['requests']} requests | "
        f"{stats['bytes'] / 1048576:.1f} MiB fetched | "
        f"{stats['reused'] / 1048576:.1f} MiB reused"
    )


def _queue_batch_url(url: str, urls: list[str], seen_urls: set[str]) -> None:
    target = _analyze_url_target(url)
    if target.dedupe_key in seen_urls:
        _warn(f"Skipping duplicate URL: {target.canonical_url}")
        return

    seen_urls.add(target.dedupe_key)
    urls.append(target.canonical_url)
    typer.secho(
        f"Queued URL #{len(urls)}: {target.canonical_url}",
        fg=typer.colors.GREEN,
    )


def _collect_batch_urls(initial_url: str | None = None) -> list[str]:
    urls: list[str] = []
    seen_urls: set[str] = set()

    typer.echo()
    typer.secho("Batch input mode", fg=typer.colors.CYAN, bold=True)
    typer.echo("Add video URLs one by one, then stop to begin batch downloading.")
    typer.echo()

    first_url = _prompt_for_video_url(initial_url)
    _queue_batch_url(first_url, urls, seen_urls)

    while typer.confirm("Continue adding another URL?", default=True):
        next_url = _prompt_for_video_url()
        _queue_batch_url(next_url, urls, seen_urls)

    return urls


def _handle_download_error(exc: VideoDownloadError) -> NoReturn:
    typer.echo()
    typer.secho("Download failed.", fg=typer.colors.RED, bold=True)
    typer.echo(str(exc))
    raise typer.Exit(code=1) from exc


def _handle_transcription_error(exc: TranscriptionError) -> NoReturn:
    typer.echo()
    typer.secho("Transcription failed.", fg=typer.colors.RED, bold=True)
    typer.echo(str(exc))
    raise typer.Exit(code=1) from exc


# --- one video or URL -------------------------------------------------------


def _download_with_yt_dlp(
    url: str,
    output_dir: Path,
    mode: DownloadMode,
    audio_format: AudioFormat,
    video_format: VideoFormat,
    *,
    is_playlist: bool = False,
) -> Path | None:
    if mode is DownloadMode.AUDIO:
        return download_audio(
            url, output_dir, audio_format=audio_format, is_playlist=is_playlist
        )
    downloader = (
        download_video if mode is DownloadMode.FULL_VIDEO else download_video_only
    )
    return downloader(
        url, output_dir, video_format=video_format, is_playlist=is_playlist
    )


def _with_fallback[T](
    own: Callable[[], T],
    fallback: Callable[[], T],
    *,
    ranged: bool,
) -> T:
    """Run the own path; hand over to yt-dlp when it cannot serve.

    Missing content is final, and time ranges exist only on the own path.
    """
    try:
        return own()
    except youtube.ContentUnavailable:
        raise
    except VideoDownloadError as exc:
        if ranged:
            raise
        _warn(f"The own path could not serve this ({exc}); trying yt-dlp.")
        return fallback()


_PURPOSES = {
    DownloadMode.FULL_VIDEO: "video",
    DownloadMode.VISUAL_ONLY: "visual",
    DownloadMode.AUDIO: "audio",
}


def _download_one(
    target: UrlTarget,
    output_dir: Path,
    mode: DownloadMode,
    audio_format: AudioFormat,
    video_format: VideoFormat,
    start: float | None = None,
    end: float | None = None,
) -> Path | None:
    ranged = start is not None or end is not None

    def with_yt_dlp() -> Path | None:
        return _download_with_yt_dlp(
            target.canonical_url, output_dir, mode, audio_format, video_format
        )

    if target.video_id is None:
        if ranged:
            raise VideoDownloadError(
                "Time ranges are only supported for YouTube and BiliBili."
            )
        return with_yt_dlp()

    container = (audio_format if mode is DownloadMode.AUDIO else video_format).value
    return _with_fallback(
        lambda: youtube.download(
            target.video_id,
            output_dir,
            _PURPOSES[mode],
            container,
            start=start,
            end=end,
        ),
        with_yt_dlp,
        ranged=ranged,
    )


@dataclass(frozen=True)
class _TranscribeOptions:
    start: float | None = None
    end: float | None = None
    language: str | None = None
    captions: CaptionPolicy = CaptionPolicy.MANUAL
    fmt: TranscriptFormat = TranscriptFormat.TXT
    align: bool = True
    fill_gaps: bool = False


def _transcribe_with_yt_dlp(
    url: str,
    output_dir: Path,
    output_path: Path | None,
    options: _TranscribeOptions,
) -> TranscriptionResult:
    """yt-dlp path: source subtitles parsed into segments, else recognition."""
    fmt = options.fmt.value
    scratch = youtube.CACHE_DIR / "yt-dlp"
    native_subtitles = (
        None
        if options.captions is CaptionPolicy.NONE
        else download_native_subtitles(url, scratch, options.language)
    )
    if native_subtitles is not None:
        subtitle_path = native_subtitles.output_path
        segments = parse_vtt(
            subtitle_path.read_text(encoding="utf-8"),
            f"manual captions ({native_subtitles.language})",
        )
        subtitle_path.unlink(missing_ok=True)
        if segments:
            # "Title [id].en.vtt" -> "Title [id].txt"
            stem = Path(subtitle_path.stem).stem
            destination = output_path or output_dir / f"{stem}.{fmt}"
            write_segments(segments, destination, fmt)
            return TranscriptionResult(
                output_path=destination,
                source="native subtitles",
                language=native_subtitles.language,
            )

    # Kept outside a temp dir: a failed recognition must not cost the download.
    downloaded_audio = download_audio(url, scratch, audio_format=None)
    if downloaded_audio is None:
        raise TranscriptionError(
            "Audio download completed, but no audio file path was returned."
        )
    result = transcribe_media(
        downloaded_audio,
        output_path=output_path or output_dir / f"{downloaded_audio.stem}.{fmt}",
        fmt=fmt,
        align=options.align,
    )
    downloaded_audio.unlink(missing_ok=True)
    return result


def _transcribe_one(
    target: UrlTarget,
    output_dir: Path,
    output_path: Path | None,
    options: _TranscribeOptions,
) -> TranscriptionResult:
    ranged = options.start is not None or options.end is not None

    def with_yt_dlp() -> TranscriptionResult:
        return _transcribe_with_yt_dlp(
            target.canonical_url, output_dir, output_path, options
        )

    if target.video_id is None:
        if ranged:
            raise VideoDownloadError(
                "Time ranges are only supported for YouTube and BiliBili."
            )
        return with_yt_dlp()

    return _with_fallback(
        lambda: youtube.transcribe(
            target.video_id,
            output_dir,
            output_path,
            start=options.start,
            end=options.end,
            language=options.language,
            captions=options.captions.value,
            fmt=options.fmt.value,
            align=options.align,
            fill_gaps=options.fill_gaps,
            notify=typer.echo,
        ),
        with_yt_dlp,
        ranged=ranged,
    )


# --- playlists --------------------------------------------------------------


def _run_playlist[T](
    playlist_id: str,
    work: Callable[[UrlTarget], T],
    report: Callable[[T], None],
    seen: set[str],
) -> tuple[int, int] | None:
    """Work through a playlist as its pages arrive.

    Returns (succeeded, failed), or None when the playlist could not be
    listed by the own path. `seen` carries video ids across playlists so a
    video shared by several lists is processed once.
    """
    try:
        title, items = youtube.open_playlist(playlist_id)
    except youtube.ContentUnavailable:
        raise
    except VideoDownloadError as exc:
        _warn(f"Own playlist listing failed ({exc}); trying yt-dlp.")
        return None

    typer.echo(f"Playlist: {title}")
    typer.echo()
    succeeded = failed = 0
    for item in items:
        typer.secho(f"[{item.position}] {item.title}", fg=typer.colors.CYAN, bold=True)
        if not item.available:
            failed += 1
            typer.echo("Unavailable; skipped.")
            continue
        if item.video_id in seen:
            typer.echo("Already processed in this session; skipped.")
            continue
        seen.add(item.video_id)
        try:
            result = work(
                _analyze_url_target(
                    youtube.Target(url="", video_id=item.video_id).video_url
                )
            )
        except (VideoDownloadError, TranscriptionError) as exc:
            failed += 1
            typer.secho("Failed.", fg=typer.colors.RED, bold=True)
            typer.echo(str(exc))
            typer.echo()
            continue

        succeeded += 1
        typer.secho("Completed.", fg=typer.colors.GREEN, bold=True)
        report(result)
        typer.echo()

    typer.secho("Playlist finished.", fg=typer.colors.GREEN, bold=True)
    typer.echo(f"Successful: {succeeded}")
    typer.echo(f"Failed: {failed}")
    return succeeded, failed


def _report_download(output_dir: Path) -> Callable[[Path | None], None]:
    def report(path: Path | None) -> None:
        typer.echo(
            f"Saved to: {path}" if path else f"Files were saved in: {output_dir}"
        )

    return report


def _download_target(
    target: UrlTarget,
    output_dir: Path,
    mode: DownloadMode,
    audio_format: AudioFormat,
    video_format: VideoFormat,
    seen: set[str],
    start: float | None = None,
    end: float | None = None,
) -> bool:
    """Download a video or a whole playlist; True if anything succeeded."""
    report = _report_download(output_dir)
    if not target.is_playlist:
        report(
            _download_one(
                target, output_dir, mode, audio_format, video_format, start, end
            )
        )
        return True

    counts = _run_playlist(
        target.playlist_id or "",
        lambda item: _download_one(
            item, output_dir, mode, audio_format, video_format, start, end
        ),
        report,
        seen,
    )
    if counts is None:
        report(
            _download_with_yt_dlp(
                target.canonical_url,
                output_dir,
                mode,
                audio_format,
                video_format,
                is_playlist=True,
            )
        )
        return True
    return counts[0] > 0


# --- info -------------------------------------------------------------------


def _format_filesize_mib(size_bytes: int | None) -> str:
    if size_bytes is None:
        return "Unknown"

    return f"{size_bytes / (1024 * 1024):.1f} MiB"


def _format_duration_for_info(duration_seconds: int | None) -> str:
    if duration_seconds is None:
        return "Unknown"

    hours, remainder = divmod(duration_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"

    return f"{minutes:02d}:{seconds:02d}"


def _render_media_info(info: MediaInfo, source_url: str) -> None:
    typer.echo()
    typer.secho("yt-helper", fg=typer.colors.CYAN, bold=True)
    typer.echo("Fetched media information.")
    typer.echo(f"Source URL: {source_url}")
    typer.echo(f"Title: {info.title}")
    typer.echo(f"Duration: {_format_duration_for_info(info.duration_seconds)}")
    typer.echo(f"Uploader / channel: {info.uploader or 'Unknown'}")
    typer.echo(f"Subtitles available: {'Yes' if info.subtitles_available else 'No'}")
    typer.echo(f"Estimated size: {_format_filesize_mib(info.estimated_size_bytes)}")
    typer.echo()
    typer.secho("Available formats", fg=typer.colors.CYAN, bold=True)
    if not info.formats:
        typer.echo("No format details were returned by yt-dlp.")
        return

    for format_info in info.formats:
        typer.echo(
            f"- {format_info.format_id} | .{format_info.extension} | "
            f"{format_info.description} | "
            f"{_format_filesize_mib(format_info.filesize_bytes)}"
        )


# What each command would fetch with its default options.
_INFO_PLANS = (
    ("download (full-video, mp4)", "video", "mp4"),
    ("download --mode visual-only", "visual", "mp4"),
    ("download --mode audio -f m4a", "audio", "m4a"),
    ("download --mode audio -f wav", "audio", "wav"),
    ("transcribe (speech recognition)", "asr", "m4a"),
)


def _render_youtube_info(video: youtube.Video, source_url: str) -> None:
    typer.echo()
    typer.secho("yt-helper", fg=typer.colors.CYAN, bold=True)
    typer.echo("Fetched media information.")
    typer.echo(f"Source URL: {source_url}")
    typer.echo(f"Title: {video.title}")
    typer.echo(f"Duration: {_format_duration_for_info(int(video.duration))}")
    typer.echo(f"Uploader / channel: {video.uploader or 'Unknown'}")
    captions = ", ".join(f"{t.language} ({t.kind})" for t in video.captions)
    typer.echo(f"Captions: {captions or 'None'}")
    typer.echo()
    typer.secho("What each command would download", fg=typer.colors.CYAN, bold=True)
    for label, purpose, container in _INFO_PLANS:
        try:
            plan = youtube.make_plan(video, purpose, container)
        except VideoDownloadError as exc:
            typer.echo(f"- {label}: {exc}")
            continue
        streams = " + ".join(
            stream.label for stream in (plan.video, plan.audio) if stream is not None
        )
        work = "copy" if plan.copy_video and plan.copy_audio else "re-encode"
        typer.echo(
            f"- {label}: {streams} | "
            f"{_format_filesize_mib(plan.download_bytes)} | {work}"
        )
    typer.echo()
    typer.secho("Available streams", fg=typer.colors.CYAN, bold=True)
    for stream in video.streams:
        typer.echo(
            f"- {stream.itag} | .{stream.container} | {stream.kind} | "
            f"{stream.label} | {_format_filesize_mib(stream.size)}"
        )


# --- commands ---------------------------------------------------------------


@app.callback(invoke_without_command=True)
def main_callback(ctx: typer.Context) -> None:
    """Run the default download flow when no subcommand is given."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(download)


@app.command()
def info(
    url: Annotated[
        str | None,
        typer.Argument(
            help=(
                "Video URL to inspect. If omitted, the CLI will ask for it "
                "interactively."
            ),
        ),
    ] = None,
) -> None:
    """Show media metadata and what each command would download."""
    resolved_url = _prompt_for_video_url(url)
    target = _analyze_url_target(resolved_url)
    try:
        if target.video_id is not None:
            video = _with_fallback(
                lambda: youtube.fetch_video(target.video_id),
                lambda: None,
                ranged=False,
            )
            if video is not None:
                _render_youtube_info(video, target.canonical_url)
                return
        media_info = fetch_media_info(resolved_url)
    except VideoDownloadError as exc:
        _handle_download_error(exc)

    _render_media_info(media_info, resolved_url)


@app.command()
def download(
    url: Annotated[
        str | None,
        typer.Argument(
            help=(
                "Video URL to download. If omitted, the CLI will ask for it "
                "interactively."
            ),
        ),
    ] = None,
    mode: ModeOption = DownloadMode.FULL_VIDEO,
    output_dir: OutputDirOption = None,
    audio_format: AudioFormatOption = AudioFormat.WAV,
    video_format: VideoFormatOption = VideoFormat.MP4,
    playlist: PlaylistOption = False,
    start: StartOption = None,
    end: EndOption = None,
) -> None:
    """Download media using a single command with explicit output mode."""
    start_seconds, end_seconds = _parse_range(start, end)
    ranged = start_seconds is not None or end_seconds is not None
    target = _analyze_url_target(_prompt_for_video_url(url), whole_playlist=playlist)
    resolved_output_dir = _resolve_output_dir(output_dir)

    typer.echo()
    typer.secho("yt-helper", fg=typer.colors.CYAN, bold=True)
    typer.echo(f"Mode: {mode.value}")
    _render_target(target, ranged)
    typer.echo(f"Output directory: {resolved_output_dir}")
    if mode is DownloadMode.AUDIO:
        typer.echo(f"Audio format: {audio_format.value}")
    else:
        typer.echo(f"Video format: {video_format.value}")
    if ranged and mode is not DownloadMode.AUDIO:
        typer.echo(
            "Video is copied, so it starts at the segment boundary before --start."
        )
    typer.echo()

    started = time.monotonic()
    try:
        succeeded = _download_target(
            target,
            resolved_output_dir,
            mode,
            audio_format,
            video_format,
            set(),
            start_seconds,
            end_seconds,
        )
    except VideoDownloadError as exc:
        _handle_download_error(exc)

    _render_stats(started)
    if not succeeded:
        raise typer.Exit(code=1)
    typer.secho("Download complete.", fg=typer.colors.GREEN, bold=True)


@app.command()
def batch(
    first_url: Annotated[
        str | None,
        typer.Argument(
            help=(
                "Optional first video URL. If omitted, batch mode will ask "
                "for the first URL interactively."
            ),
        ),
    ] = None,
    mode: ModeOption = DownloadMode.FULL_VIDEO,
    output_dir: OutputDirOption = None,
    audio_format: AudioFormatOption = AudioFormat.WAV,
    video_format: VideoFormatOption = VideoFormat.MP4,
) -> None:
    """Collect multiple URLs interactively, then process them as one batch."""
    urls = _collect_batch_urls(first_url)
    resolved_output_dir = _resolve_output_dir(output_dir)

    typer.echo()
    typer.secho("yt-helper", fg=typer.colors.CYAN, bold=True)
    typer.echo("Starting batch download.")
    typer.echo(f"Mode: {mode.value}")
    typer.echo(f"Queued URLs: {len(urls)}")
    typer.echo(f"Output directory: {resolved_output_dir}")
    typer.echo()

    started = time.monotonic()
    success_count = 0
    failure_count = 0
    seen: set[str] = set()  # videos reached through any queued playlist
    for index, queued_url in enumerate(urls, start=1):
        target = _analyze_url_target(queued_url)
        typer.secho(
            f"[{index}/{len(urls)}] Processing: {target.canonical_url}",
            fg=typer.colors.CYAN,
            bold=True,
        )
        if target.video_id is not None and target.video_id in seen:
            typer.echo("Already processed in this session; skipped.")
            continue
        seen.add(target.video_id or target.dedupe_key)
        try:
            succeeded = _download_target(
                target, resolved_output_dir, mode, audio_format, video_format, seen
            )
        except VideoDownloadError as exc:
            succeeded = False
            typer.echo(str(exc))

        if succeeded:
            success_count += 1
            typer.secho("Completed.", fg=typer.colors.GREEN, bold=True)
        else:
            failure_count += 1
            typer.secho("Failed.", fg=typer.colors.RED, bold=True)
        typer.echo()

    _render_stats(started)
    typer.secho("Batch download finished.", fg=typer.colors.GREEN, bold=True)
    typer.echo(f"Successful: {success_count}")
    typer.echo(f"Failed: {failure_count}")


def _render_transcription_details(result: TranscriptionResult) -> None:
    typer.echo(f"Source: {result.source}")
    if result.language is not None:
        typer.echo(f"Language(s): {result.language}")
    if result.device_label is not None:
        typer.echo(f"Accelerator: {result.device_label}")
    typer.echo(f"Saved to: {result.output_path}")


@app.command()
def transcribe(
    url: Annotated[
        str | None,
        typer.Argument(
            help=(
                "Video or playlist URL to transcribe. If omitted, the CLI will "
                "ask for it interactively."
            ),
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            "-d",
            file_okay=False,
            dir_okay=True,
            writable=True,
            resolve_path=False,
            help=(
                "Directory where transcripts will be saved. "
                "Defaults to ~/Downloads/yt-helper"
            ),
        ),
    ] = None,
    output_path: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            file_okay=True,
            dir_okay=False,
            writable=True,
            resolve_path=False,
            help=(
                "File path for the transcript. Defaults to a file named after "
                "the video. Not available for playlists."
            ),
        ),
    ] = None,
    playlist: PlaylistOption = False,
    start: StartOption = None,
    end: EndOption = None,
    language: Annotated[
        str | None,
        typer.Option(
            "--lang",
            help=(
                "Caption language to use (e.g. en, zh-TW). Defaults to the "
                "language spoken in the video."
            ),
        ),
    ] = None,
    captions: Annotated[
        CaptionPolicy,
        typer.Option(
            "--captions",
            case_sensitive=False,
            help=(
                "Captions that may replace speech recognition: manual (human "
                "made), auto (also YouTube's generated ones), or none."
            ),
        ),
    ] = CaptionPolicy.MANUAL,
    fmt: Annotated[
        TranscriptFormat,
        typer.Option("--format", case_sensitive=False, help="Transcript format."),
    ] = TranscriptFormat.TXT,
    align: Annotated[
        bool,
        typer.Option(
            "--align/--no-align",
            help=(
                "Align recognised text to the audio. --no-align is faster and "
                "marks its estimated times with ~."
            ),
        ),
    ] = True,
    fill_gaps: Annotated[
        bool,
        typer.Option(
            "--fill-gaps",
            help="Recognise speech in long stretches the captions leave empty.",
        ),
    ] = False,
) -> None:
    """Transcribe one video or every video in a playlist."""
    start_seconds, end_seconds = _parse_range(start, end)
    options = _TranscribeOptions(
        start=start_seconds,
        end=end_seconds,
        language=language,
        captions=captions,
        fmt=fmt,
        align=align,
        fill_gaps=fill_gaps,
    )
    target = _analyze_url_target(_prompt_for_video_url(url), whole_playlist=playlist)
    resolved_output_dir = _resolve_output_dir(output_dir)

    if target.is_playlist and output_path is not None:
        raise typer.BadParameter(
            "--output cannot be used with a playlist because each video "
            "creates a separate transcript. Use --output-dir instead."
        )

    resolved_output_path = (
        output_path.expanduser().resolve() if output_path is not None else None
    )

    typer.echo()
    typer.secho("yt-helper", fg=typer.colors.CYAN, bold=True)
    typer.echo("Using source captions where they are good, Qwen ASR otherwise.")
    _render_target(target, start_seconds is not None or end_seconds is not None)
    typer.echo(f"Transcript directory: {resolved_output_dir}")
    if resolved_output_path is not None:
        typer.echo(f"Output file: {resolved_output_path}")
    typer.echo()

    started = time.monotonic()
    if target.is_playlist:
        try:
            counts = _run_playlist(
                target.playlist_id or "",
                lambda item: _transcribe_one(item, resolved_output_dir, None, options),
                _render_transcription_details,
                set(),
            )
            if counts is None:
                counts = _transcribe_playlist_with_yt_dlp(
                    target.canonical_url, resolved_output_dir, options
                )
        except VideoDownloadError as exc:
            _handle_download_error(exc)

        _render_stats(started)
        if not counts[0]:
            raise typer.Exit(code=1)
        return

    try:
        result = _transcribe_one(
            target, resolved_output_dir, resolved_output_path, options
        )
    except VideoDownloadError as exc:
        _handle_download_error(exc)
    except TranscriptionError as exc:
        _handle_transcription_error(exc)

    typer.echo()
    typer.secho("Transcription complete.", fg=typer.colors.GREEN, bold=True)
    _render_transcription_details(result)
    _render_stats(started)


def _transcribe_playlist_with_yt_dlp(
    url: str,
    output_dir: Path,
    options: _TranscribeOptions,
) -> tuple[int, int]:
    playlist = fetch_playlist_info(url)
    succeeded = 0
    for position, entry in enumerate(playlist.entries, start=1):
        typer.secho(
            f"[{position}/{len(playlist.entries)}] {entry.title}",
            fg=typer.colors.CYAN,
            bold=True,
        )
        try:
            result = _transcribe_one(
                _analyze_url_target(entry.url), output_dir, None, options
            )
        except (VideoDownloadError, TranscriptionError) as exc:
            typer.secho("Failed.", fg=typer.colors.RED, bold=True)
            typer.echo(str(exc))
            continue
        succeeded += 1
        _render_transcription_details(result)
    return succeeded, len(playlist.entries) - succeeded


@app.command()
def check(
    url: Annotated[
        str, typer.Argument(help="YouTube or BiliBili video or playlist URL.")
    ],
) -> None:
    """Compare the own path with yt-dlp and probe the chosen streams.

    Either side can be wrong; a mismatch is something to look at, not a
    verdict. Use it after YouTube changes or before trusting a new client.
    """
    target = _analyze_url_target(_clean_url(url))
    problems = 0

    def row(label: str, own: object, reference: object, same: bool) -> None:
        nonlocal problems
        problems += not same
        typer.secho(
            f"{'ok  ' if same else 'DIFF'} {label}: own={own!r} yt-dlp={reference!r}",
            fg=typer.colors.GREEN if same else typer.colors.RED,
        )

    try:
        if target.is_playlist:
            _, items = youtube.open_playlist(target.playlist_id or "")
            own_ids = [item.video_id for item in items if item.available]
            reference_ids = [
                _analyze_url_target(entry.url).video_id
                for entry in fetch_playlist_info(target.canonical_url).entries
            ]
            row("playlist length", len(own_ids), len(reference_ids), True)
            row(
                "playlist order",
                own_ids[:3],
                reference_ids[:3],
                own_ids == reference_ids,
            )
        elif target.video_id is not None:
            video = youtube.fetch_video(target.video_id, refresh=True)
            reference = fetch_media_info(target.canonical_url)
            typer.echo(f"Client: {video.client}")
            row("title", video.title, reference.title, video.title == reference.title)
            row(
                "duration",
                int(video.duration),
                reference.duration_seconds,
                abs(video.duration - (reference.duration_seconds or 0)) <= 1,
            )
            row(
                "captions",
                bool(video.captions),
                reference.subtitles_available,
                bool(video.captions) == reference.subtitles_available,
            )
            plan = youtube.make_plan(video, "video", "mp4")
            for stream in (plan.video, plan.audio):
                if stream is None:
                    continue
                transfer.http_request(
                    stream.url, headers=video.headers, byte_range=(0, 1023)
                )
                typer.secho(
                    f"ok   stream {stream.itag} ({stream.label}) delivers bytes",
                    fg=typer.colors.GREEN,
                )
        else:
            raise typer.BadParameter(
                "check only understands YouTube and BiliBili URLs."
            )
    except VideoDownloadError as exc:
        _handle_download_error(exc)

    if problems:
        raise typer.Exit(code=1)


@app.command()
def cache(
    clear: Annotated[
        bool,
        typer.Option("--clear", help="Delete all cached media and results."),
    ] = False,
) -> None:
    """Show or clear reusable intermediate results (audio, ASR units, routes)."""
    root = youtube.CACHE_DIR
    size = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    typer.echo(f"Cache: {root} ({_format_filesize_mib(size)})")
    if clear and root.is_dir():
        shutil.rmtree(root)
        typer.echo("Cleared.")


def main() -> None:
    app()

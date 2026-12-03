"""Own YouTube access: URL intent, Innertube, playlists, captions, stream plans.

Scope is what yt-helper's commands need, not yt-dlp compatibility. Anything
this module cannot serve raises a VideoDownloadError subclass that says why,
and the CLI may then hand the URL to yt-dlp.
"""

import hashlib
import itertools
import json
import os
import re
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from tqdm import tqdm

from yt_helper import transfer
from yt_helper.downloader import VideoDownloadError
from yt_helper.transcription import (
    DEFAULT_ASR_MODEL,
    DEFAULT_FORCED_ALIGNER_MODEL,
    UNIT_SECONDS,
    Segment,
    TranscriptionError,
    TranscriptionResult,
    decode_pcm,
    transcribe_pcm,
    write_segments,
)
from yt_helper.transfer import (
    AccessDenied,
    ChallengeRequired,
    ContentUnavailable,
    TransferError,
)

CACHE_DIR = (
    Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "yt-helper"
)

_YOUTUBE_HOSTS = frozenset(
    {
        "youtu.be",
        "www.youtu.be",
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
    }
)

# --- URL intent -------------------------------------------------------------


@dataclass(frozen=True)
class Target:
    """What a URL identifies. Commands, not the URL, decide the scope of work."""

    url: str
    video_id: str | None = None
    playlist_id: str | None = None
    start: float | None = None  # position the link points at, if any

    @property
    def video_url(self) -> str:
        return _site_url(self.video_id or "") or (
            f"https://www.youtube.com/watch?v={self.video_id}"
        )

    @property
    def playlist_url(self) -> str:
        return _site_url(self.playlist_id or "") or (
            f"https://www.youtube.com/playlist?list={self.playlist_id}"
        )


# Keys of videos served by the BiliBili module; no YouTube id is this long.
BILIBILI_PREFIX = "bilibili-"


def _site_url(key: str) -> str | None:
    if not key.startswith(BILIBILI_PREFIX):
        return None
    from yt_helper import bilibili

    return bilibili.url_for(key)


def parse_time(value: str) -> float:
    """Parse `90`, `1:30`, `1:02:03`, or `1h2m3s` into seconds."""
    text = value.strip().lower()
    if re.fullmatch(r"\d+(\.\d+)?s?", text):
        return float(text.rstrip("s"))
    if re.fullmatch(r"\d+(:\d{1,2}){1,2}(\.\d+)?", text):
        seconds = 0.0
        for part in text.split(":"):
            seconds = seconds * 60 + float(part)
        return seconds
    match = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?", text)
    if match and any(match.groups()):
        hours, minutes, seconds = (float(group or 0) for group in match.groups())
        return hours * 3600 + minutes * 60 + seconds
    raise ValueError(f"Not a time: {value!r}")


def parse_target(url: str) -> Target:
    """Keep video, playlist and time separately instead of collapsing them."""
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    plain = urlunparse(parsed._replace(fragment=""))
    query = parse_qs(parsed.query)
    start = None
    for key in ("t", "start"):
        if key in query:
            try:
                start = parse_time(query[key][0])
            except ValueError:
                continue
            break

    from yt_helper import bilibili

    found = bilibili.parse_url(parsed)
    if found is not None:
        return Target(url=plain, video_id=found[0], playlist_id=found[1], start=start)
    if hostname not in _YOUTUBE_HOSTS:
        return Target(url=plain)

    parts = [part for part in parsed.path.split("/") if part]
    video_id = None
    if hostname.endswith("youtu.be"):
        video_id = parts[0] if parts else None
    elif parsed.path == "/watch":
        video_id = query.get("v", [None])[0]
    elif len(parts) >= 2 and parts[0] in {"shorts", "live", "embed"}:
        video_id = parts[1]

    return Target(
        url=plain,
        video_id=video_id,
        playlist_id=query.get("list", [None])[0],
        start=start,
    )


# --- Innertube --------------------------------------------------------------

_WEB_CLIENT = {"clientName": "WEB", "clientVersion": "2.20260114.08.00"}
_WEB_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0 Safari/537.36"
)

# Clients that return direct media URLs without a player-JS challenge. Whether
# their URLs then deliver bytes without a PO token differs per client and
# changes over time (2026-12: visionos does; ios and android_vr are refused
# part-way on many videos), so the order below is only a starting point:
# _route_order reorders by what was actually observed. When `yt-helper check`
# degrades, compare with yt-dlp's client table and update versions here.
_CLIENTS: dict[str, dict[str, Any]] = {
    "visionos": {
        "id": "101",
        "context": {
            "clientName": "VISIONOS",
            "clientVersion": "1.02",
            "deviceMake": "Apple",
            "deviceModel": "RealityDevice17,1",
            "osName": "visionOS",
            "osVersion": "26.5.23O471",
            "userAgent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 15_7_3) "
                "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 "
                "Safari/605.1.15"
            ),
        },
    },
    "ios": {
        "id": "5",
        "context": {
            "clientName": "IOS",
            "clientVersion": "21.26.4",
            "deviceMake": "Apple",
            "deviceModel": "iPhone16,2",
            "osName": "iPhone",
            "osVersion": "18.3.2.22D82",
            "userAgent": (
                "com.google.ios.youtube/21.26.4 (iPhone16,2; U; CPU iOS 18_3_2 "
                "like Mac OS X;)"
            ),
        },
    },
    "android_vr": {
        "id": "28",
        "context": {
            "clientName": "ANDROID_VR",
            "clientVersion": "1.65.10",
            "deviceMake": "Oculus",
            "deviceModel": "Quest 3",
            "androidSdkVersion": 32,
            "osName": "Android",
            "osVersion": "12L",
            "userAgent": (
                "com.google.android.apps.youtube.vr.oculus/1.65.10 (Linux; U; "
                "Android 12L; eureka-user Build/SQ3A.220605.009.A1) gzip"
            ),
        },
    },
}


def _innertube(
    endpoint: str,
    body: dict[str, Any],
    context: dict[str, Any],
    client_id: str,
) -> dict[str, Any]:
    payload = {"context": {"client": {**context, "hl": "en", "gl": "US"}}, **body}
    raw = transfer.http_request(
        f"https://www.youtube.com/youtubei/v1/{endpoint}?prettyPrint=false",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "User-Agent": context.get("userAgent", _WEB_USER_AGENT),
            "X-YouTube-Client-Name": client_id,
            "X-YouTube-Client-Version": context["clientVersion"],
            "Origin": "https://www.youtube.com",
            **(
                {"X-Goog-Visitor-Id": context["visitorData"]}
                if context.get("visitorData")
                else {}
            ),
        },
    )
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise TransferError("YouTube returned an unreadable response.") from exc


_VISITOR_TTL = 6 * 3600


def _visitor_data(video_id: str, *, fresh: bool = False) -> tuple[str | None, bool]:
    """The visitor id YouTube gives a browser that opens the watch page.

    Player requests without one are often answered with "confirm you're not
    a bot". The id is reused across videos for a few hours, so the page (over
    1 MB) is loaded about once per session. Returns (id, came from cache).
    """
    path = CACHE_DIR / "session.json"
    if not fresh:
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if time.time() - saved["t"] < _VISITOR_TTL:
                return saved["visitor_data"], True
        except (OSError, ValueError, KeyError):
            pass
    try:
        page = transfer.http_request(
            f"https://www.youtube.com/watch?v={video_id}",
            headers={"User-Agent": _WEB_USER_AGENT, "Accept-Language": "en-US,en"},
        ).decode("utf-8", errors="replace")
        match = re.search(r'"VISITOR_DATA":"([^"]+)"', page)
        value = json.loads(f'"{match[1]}"') if match else None
    except (VideoDownloadError, ValueError):
        value = None  # the request is still worth trying without it
    if value:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"t": time.time(), "visitor_data": value}), encoding="utf-8"
        )
    return value, False


def _walk(node: Any, key: str) -> Iterator[Any]:
    if isinstance(node, dict):
        if key in node:
            yield node[key]
        for value in node.values():
            yield from _walk(value, key)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value, key)


# --- route memory -----------------------------------------------------------

_ROUTE_SCORE_WINDOW = 24 * 3600  # how long an observation informs ordering
_ROUTE_AVOID_WINDOW = 3600  # how long a failure pins a client off one video
_ROUTE_KEEP = 300


def _routes_path() -> Path:
    return CACHE_DIR / "routes.json"


def _load_routes() -> list[dict[str, Any]]:
    try:
        return json.loads(_routes_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def _record_route(client: str, video_id: str, purpose: str, ok: bool) -> None:
    """Remember under which conditions a request worked."""
    routes = _load_routes()
    routes.append(
        {
            "t": time.time(),
            "client": client,
            "video": video_id,
            "purpose": purpose,
            "ok": ok,
        }
    )
    path = _routes_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(routes[-_ROUTE_KEEP:]), encoding="utf-8")


def _route_order(video_id: str) -> list[str]:
    """Order clients by what was observed, scoped and with an expiry.

    A failure on this video keeps that client off this video for an hour; it
    is not generalised to other videos beyond nudging the client's recent
    success rate.
    """
    now = time.time()
    recent = [r for r in _load_routes() if now - r["t"] < _ROUTE_SCORE_WINDOW]

    def success_rate(client: str) -> float:
        seen = [r["ok"] for r in recent if r["client"] == client]
        return (sum(seen) + 1) / (len(seen) + 2)

    # Latest outcome per (client, purpose): a player response that works does
    # not clear a media refusal, only delivered media does.
    latest_here: dict[tuple[str, str], dict[str, Any]] = {}
    for route in recent:
        if route["video"] == video_id:
            latest_here[route["client"], route["purpose"]] = route
    avoid = {
        client
        for (client, _), route in latest_here.items()
        if not route["ok"] and now - route["t"] < _ROUTE_AVOID_WINDOW
    }
    return sorted(_CLIENTS, key=lambda c: (c in avoid, -success_rate(c)))


# --- video ------------------------------------------------------------------


@dataclass(frozen=True)
class Stream:
    """One media stream. `version` + `size` identify the bytes; `url` only
    grants access to them for a while."""

    itag: int
    kind: str  # "video" | "audio" | "muxed"
    container: str  # "mp4" | "webm"
    codec: str  # "avc1" | "av01" | "vp9" | "mp4a" | "opus" | ...
    bitrate: int
    size: int
    duration: float
    url: str
    version: str
    height: int = 0
    fps: int = 0
    index_end: int | None = None  # last byte of header + segment index
    language: str | None = None
    is_original: bool = True  # not a dub / secondary audio track
    is_drc: bool = False

    @property
    def identity(self) -> str:
        return f"{self.itag}-{self.version}-{self.size}"

    @property
    def label(self) -> str:
        if self.kind == "audio":
            return f"{self.codec} {self.bitrate // 1000}kbps"
        return f"{self.height}p{self.fps or ''} {self.codec}"


@dataclass(frozen=True)
class CaptionTrack:
    language: str
    kind: str  # "manual" | "auto"
    name: str
    url: str


@dataclass(frozen=True)
class Video:
    """Everything one player response says about a video, fetched once."""

    id: str
    title: str
    duration: float
    uploader: str | None
    client: str
    fetched_at: float
    expires_at: float  # when the stream and caption URLs stop being valid
    streams: tuple[Stream, ...]
    captions: tuple[CaptionTrack, ...]
    request_headers: dict[str, str] | None = None  # set by non-YouTube sites
    display_id: str | None = None  # id shown in file names, if not `id`

    @property
    def headers(self) -> dict[str, str]:
        return self.request_headers or {
            "User-Agent": _CLIENTS[self.client]["context"]["userAgent"]
        }

    @property
    def file_stem(self) -> str:
        return f"{_safe_name(self.title)} [{self.display_id or self.id}]"


_CODEC_NAMES = {"vp09": "vp9", "vp9": "vp9"}


def _parse_stream(raw: dict[str, Any], default_duration: float) -> Stream | None:
    match = re.match(
        r'(video|audio)/(\w+);\s*codecs="([^"]+)"', raw.get("mimeType", "")
    )
    if not match or not raw.get("url") or not raw.get("contentLength"):
        return None  # challenge-protected or unsized: not usable here
    kind, container, codecs = match.groups()
    codec = codecs.split(",")[0].split(".")[0].strip()
    if kind == "video" and "," in codecs:
        kind = "muxed"
    track = raw.get("audioTrack") or {}
    return Stream(
        itag=int(raw["itag"]),
        kind=kind,
        container=container,
        codec=_CODEC_NAMES.get(codec, codec),
        bitrate=int(raw.get("averageBitrate") or raw.get("bitrate") or 0),
        size=int(raw["contentLength"]),
        duration=float(raw.get("approxDurationMs") or 0) / 1000 or default_duration,
        url=raw["url"],
        version=str(raw.get("lastModified") or ""),
        height=int(raw.get("height") or 0),
        fps=int(raw.get("fps") or 0),
        index_end=(int(raw["indexRange"]["end"]) if raw.get("indexRange") else None),
        language=(track.get("id") or "").split(".")[0] or None,
        is_original=bool(track.get("audioIsDefault", True)),
        is_drc=bool(raw.get("isDrc")),
    )


def _parse_video(response: dict[str, Any], client: str, fetched_at: float) -> Video:
    details = response.get("videoDetails") or {}
    streaming = response.get("streamingData") or {}
    duration = float(details.get("lengthSeconds") or 0)
    streams = tuple(
        stream
        for raw in (
            *streaming.get("adaptiveFormats", ()),
            *streaming.get("formats", ()),
        )
        if (stream := _parse_stream(raw, duration)) is not None
    )
    tracks = (
        (response.get("captions") or {})
        .get("playerCaptionsTracklistRenderer", {})
        .get("captionTracks", ())
    )
    captions = tuple(
        CaptionTrack(
            language=track.get("languageCode", ""),
            kind="auto" if track.get("kind") == "asr" else "manual",
            name="".join(
                run.get("text", "") for run in track.get("name", {}).get("runs", ())
            ),
            url=track["baseUrl"],
        )
        for track in tracks
        if track.get("baseUrl")
    )
    return Video(
        id=details.get("videoId", ""),
        title=details.get("title") or "Unknown title",
        duration=duration,
        uploader=details.get("author") or None,
        client=client,
        fetched_at=fetched_at,
        # Leave a margin: a URL that expires mid-transfer costs a refresh.
        expires_at=fetched_at + float(streaming.get("expiresInSeconds") or 0) - 600,
        streams=streams,
        captions=captions,
    )


_videos: dict[str, Video] = {}


def _player_cache_path(video_id: str) -> Path:
    return CACHE_DIR / video_id / "player.json"


def fetch_video(video_id: str, *, refresh: bool = False) -> Video:
    """Return the player response for a video, asking YouTube only if needed.

    One valid response serves title, captions, format choice and download, in
    this process and in later commands, until its URLs expire. `refresh`
    means the cached access stopped working and must be replaced.
    """
    if video_id.startswith(BILIBILI_PREFIX):
        from yt_helper import bilibili

        return bilibili.fetch_video(video_id, refresh=refresh)

    cache_path = _player_cache_path(video_id)
    if refresh:
        stale = _videos.pop(video_id, None)
        if stale is not None:
            _record_route(stale.client, video_id, "media", ok=False)
        cache_path.unlink(missing_ok=True)
    else:
        cached = _videos.get(video_id)
        if cached is None and cache_path.is_file():
            try:
                saved = json.loads(cache_path.read_text(encoding="utf-8"))
                cached = _parse_video(
                    saved["response"], saved["client"], saved["fetched_at"]
                )
            except (ValueError, KeyError):
                cached = None
        if cached is not None and time.time() < cached.expires_at:
            _videos[video_id] = cached
            return cached

    rejections: list[tuple[str, str]] = []
    for fresh in (False, True):
        visitor, was_cached = _visitor_data(video_id, fresh=fresh)
        rejections = []
        for client in _route_order(video_id):
            definition = _CLIENTS[client]
            response = _innertube(
                "player",
                {"videoId": video_id, "contentCheckOk": True, "racyCheckOk": True},
                {
                    **definition["context"],
                    **({"visitorData": visitor} if visitor else {}),
                },
                definition["id"],
            )
            playability = response.get("playabilityStatus") or {}
            status = playability.get("status", "")
            reason = playability.get("reason") or status or "no playability status"
            if status != "OK":
                _record_route(client, video_id, "player", ok=False)
                rejections.append((status, reason))
                continue

            fetched_at = time.time()
            video = _parse_video(response, client, fetched_at)
            if (response.get("videoDetails") or {}).get("isLive"):
                raise VideoDownloadError("Live streams are not handled by this path.")
            if not video.streams:
                _record_route(client, video_id, "player", ok=False)
                rejections.append(("CHALLENGE", "only challenge-protected URLs"))
                continue

            _record_route(client, video_id, "player", ok=True)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {"client": client, "fetched_at": fetched_at, "response": response}
                ),
                encoding="utf-8",
            )
            _videos[video_id] = video
            return video
        if not was_cached:
            break  # a stale visitor id was not the reason; do not ask again

    statuses = {status for status, _ in rejections}
    reasons = "; ".join(dict.fromkeys(reason for _, reason in rejections))
    if "ERROR" in statuses:
        raise ContentUnavailable(f"The video is not available: {reasons}")
    if statuses == {"CHALLENGE"}:
        raise ChallengeRequired(
            "YouTube only offered streams that need a player challenge."
        )
    raise AccessDenied(f"YouTube refused access to this video: {reasons}")


# --- playlists --------------------------------------------------------------


@dataclass(frozen=True)
class PlaylistItem:
    video_id: str
    title: str
    position: int
    available: bool = True


def _playlist_items(page: dict[str, Any]) -> Iterator[tuple[str, str, bool]]:
    for lockup in _walk(page, "lockupViewModel"):
        if lockup.get("contentType") != "LOCKUP_CONTENT_TYPE_VIDEO":
            continue
        title = next(_walk(lockup.get("metadata"), "title"), {})
        yield lockup.get("contentId", ""), title.get("content") or "Video", True
    for renderer in _walk(page, "playlistVideoRenderer"):  # older layout
        runs = (renderer.get("title") or {}).get("runs") or [{}]
        yield (
            renderer.get("videoId", ""),
            runs[0].get("text") or "Video",
            bool(renderer.get("isPlayable", True)),
        )


def open_playlist(playlist_id: str) -> tuple[str, Iterator[PlaylistItem]]:
    """Return the title and a lazy item iterator.

    Items are yielded as each page arrives, so work can begin on the first
    page. When the iterator is exhausted the full listing is saved as a
    snapshot of what this run saw.
    """
    if playlist_id.startswith(BILIBILI_PREFIX):
        from yt_helper import bilibili

        return bilibili.open_playlist(playlist_id)

    first_page = _innertube(
        "browse", {"browseId": f"VL{playlist_id}"}, _WEB_CLIENT, "1"
    )
    title = next(
        (
            metadata.get("title")
            for metadata in _walk(first_page, "playlistMetadataRenderer")
        ),
        None,
    )
    if title is None or not any(_playlist_items(first_page)):
        raise ContentUnavailable("The playlist does not exist or cannot be listed.")

    def items() -> Iterator[PlaylistItem]:
        page = first_page
        seen: list[PlaylistItem] = []
        ids: set[str] = set()
        while True:
            fresh = 0
            for video_id, item_title, available in _playlist_items(page):
                if not video_id or video_id in ids:
                    continue
                ids.add(video_id)
                fresh += 1
                item = PlaylistItem(video_id, item_title, len(seen) + 1, available)
                seen.append(item)
                yield item
            tokens = [
                command["token"]
                for command in _walk(page, "continuationCommand")
                if isinstance(command, dict) and command.get("token")
            ]
            if not fresh or not tokens:
                break
            page = _innertube("browse", {"continuation": tokens[-1]}, _WEB_CLIENT, "1")

        snapshot = CACHE_DIR / "playlists" / f"{playlist_id}.json"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(
            json.dumps(
                {
                    "playlist_id": playlist_id,
                    "title": title,
                    "fetched_at": time.time(),
                    "items": [vars(item) for item in seen],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    return str(title), items()


# --- captions ---------------------------------------------------------------


def pick_caption(
    tracks: tuple[CaptionTrack, ...],
    language: str | None = None,
    *,
    allow_auto: bool = False,
) -> CaptionTrack | None:
    """Choose a track: requested language, else the spoken one, manual first.

    The auto-generated track's language is the best available signal for the
    language actually spoken, so a manual track in that language is preferred
    over a translation.
    """
    spoken = next((t.language for t in tracks if t.kind == "auto"), None)
    wanted = language or spoken

    def rank(track: CaptionTrack) -> tuple[bool, bool, bool]:
        base = track.language.split("-")[0].lower()
        return (
            track.kind != "manual",
            bool(wanted) and track.language.lower() != wanted.lower(),
            bool(wanted) and base != wanted.split("-")[0].lower(),
        )

    candidates = [t for t in tracks if allow_auto or t.kind == "manual"]
    if language:  # an explicit request is a filter, not just a preference
        candidates = [t for t in candidates if not rank(t)[2]]
    return min(candidates, key=rank, default=None)


def parse_json3(raw: bytes, source: str) -> list[Segment]:
    """Parse YouTube's json3 captions into segments.

    Auto captions repeat text as lines scroll; json3 marks those repeats as
    append events holding only a newline, which are dropped here.
    """
    try:
        events = json.loads(raw).get("events", ())
    except ValueError as exc:
        raise TransferError("The caption track is not readable.") from exc

    segments: list[Segment] = []
    for event in events:
        text = "".join(seg.get("utf8", "") for seg in event.get("segs", ()))
        text = " ".join(text.split())
        if not text or "tStartMs" not in event:
            continue
        start = event["tStartMs"] / 1000
        segments.append(
            Segment(
                start=start,
                end=start + event.get("dDurationMs", 0) / 1000,
                text=text,
                source=source,
            )
        )
    segments.sort(key=lambda segment: segment.start)
    # Rolling captions overlap the next line; a line ends when the next starts.
    return [
        Segment(
            start=segment.start,
            end=min(segment.end or following.start, following.start),
            text=segment.text,
            source=source,
        )
        for segment, following in itertools.pairwise(segments)
    ] + segments[-1:]


def fetch_caption(video: Video, track: CaptionTrack) -> list[Segment]:
    if video.client == "bilibili":
        from yt_helper import bilibili

        return bilibili.fetch_caption(video, track)

    parsed = urlparse(track.url)
    query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
    query["fmt"] = "json3"
    raw = transfer.http_request(
        urlunparse(parsed._replace(query=urlencode(query))),
        headers=video.headers,
    )
    return parse_json3(raw, f"{track.kind} captions ({track.language})")


# Captions spanning less than this share of the requested time are treated as
# incomplete. ponytail: a risk signal picked by eye, not a calibrated
# confidence; calibrate against labelled data before trusting it further.
MIN_CAPTION_COVERAGE = 0.6
# Silences this long inside otherwise good captions are candidate gaps.
GAP_SECONDS = 30.0


def caption_gaps(
    segments: list[Segment],
    start: float,
    end: float,
) -> list[tuple[float, float]]:
    """Stretches of [start, end) that no caption covers for GAP_SECONDS."""
    gaps = []
    cursor = start
    for segment in segments:
        if segment.start - cursor >= GAP_SECONDS:
            gaps.append((cursor, segment.start))
        cursor = max(cursor, segment.end or segment.start)
    if end - cursor >= GAP_SECONDS:
        gaps.append((cursor, end))
    return gaps


# --- format selection -------------------------------------------------------

# Codecs each container can carry without re-encoding.
_COPY_CODECS = {
    "mp4": {"avc1", "hevc", "av01", "vp9", "mp4a", "opus"},
    "m4a": {"mp4a"},
    "webm": {"vp9", "av01", "opus"},
    "mkv": {"avc1", "hevc", "av01", "vp9", "mp4a", "opus"},
}
# At equal resolution: playback compatibility for mp4, native codec for webm,
# smaller download for the same picture in mkv.
_VIDEO_CODEC_ORDER = {
    "mp4": ("avc1", "hevc", "av01", "vp9"),
    "webm": ("vp9", "av01", "avc1", "hevc"),
    "mkv": ("av01", "hevc", "vp9", "avc1"),
}
_AUDIO_CODEC_ORDER = {
    "mp4": ("mp4a", "opus"),
    "m4a": ("mp4a", "opus"),
    "webm": ("opus", "mp4a"),
}
# Enough for recognition; lower bitrates start to cost accuracy.
_ASR_MIN_BITRATE = 48_000


@dataclass(frozen=True)
class Plan:
    """The streams a job will fetch; preview and execution share it."""

    video: Stream | None
    audio: Stream | None
    container: str
    copy_video: bool = True
    copy_audio: bool = True

    @property
    def download_bytes(self) -> int:
        return sum(s.size for s in (self.video, self.audio) if s is not None)


def _preference(order: tuple[str, ...], codec: str) -> int:
    return -order.index(codec) if codec in order else -len(order)


def make_plan(
    video: Video,
    purpose: str,
    container: str,
    *,
    indexed: bool = False,
) -> Plan:
    """Choose streams for a purpose.

    purpose: "video" (picture + sound), "visual" (picture only, guaranteed
    silent), "audio" (a standalone audio file), "asr" (cheapest audio that is
    still good enough to recognise). `indexed` restricts the choice to streams
    whose segment index this tool can read, which time ranges require.
    """

    def usable(stream: Stream) -> bool:
        return not indexed or (
            stream.container == "mp4" and stream.index_end is not None
        )

    chosen_video = None
    if purpose in {"video", "visual"}:
        order = _VIDEO_CODEC_ORDER[container]
        candidates = [s for s in video.streams if s.kind == "video" and usable(s)]
        # Never pay for a re-encode when some stream already fits the container.
        fitting = [s for s in candidates if s.codec in _COPY_CODECS[container]]
        chosen_video = max(
            fitting or candidates,
            key=lambda s: (s.height, s.fps, _preference(order, s.codec), s.bitrate),
            default=None,
        )
        if chosen_video is None:
            raise VideoDownloadError("No usable video stream was offered.")

    chosen_audio = None
    if purpose != "visual":
        candidates = [s for s in video.streams if s.kind == "audio" and usable(s)]
        if not candidates:
            raise VideoDownloadError("No usable audio stream was offered.")
        original = [s for s in candidates if s.is_original and not s.is_drc]
        candidates = original or candidates
        if purpose == "asr":
            enough = [s for s in candidates if s.bitrate >= _ASR_MIN_BITRATE]
            chosen_audio = min(
                enough or candidates,
                # mp4 first: its index allows partial fetches.
                key=lambda s: (s.container != "mp4", s.size),
            )
        else:
            order = _AUDIO_CODEC_ORDER.get(container, ())
            chosen_audio = max(
                candidates,
                key=lambda s: (_preference(order, s.codec), s.bitrate),
            )

    copyable = _COPY_CODECS.get(container, set())
    return Plan(
        video=chosen_video,
        audio=chosen_audio,
        container=container,
        copy_video=chosen_video is None or chosen_video.codec in copyable,
        copy_audio=chosen_audio is None or chosen_audio.codec in copyable,
    )


# --- transfer of a planned stream -------------------------------------------


def _resolver(video_id: str, stream: Stream) -> transfer.Resolve:
    """Fresh access to the same bytes: a new URL must still be this stream."""

    def resolve(refresh: bool) -> tuple[str, dict[str, str]]:
        video = fetch_video(video_id, refresh=refresh)
        for candidate in video.streams:
            if candidate.identity == stream.identity:
                return candidate.url, video.headers
        raise TransferError(
            "The source no longer offers the stream that was being downloaded."
        )

    return resolve


def _time_span(
    video: Video,
    stream: Stream,
    start: float | None,
    end: float | None,
) -> tuple[float, float, list[transfer.Span], str]:
    """Covered time, byte spans and cache tag for a stream (whole or ranged)."""
    if start is None and end is None:
        return 0.0, stream.duration, [(0, stream.size - 1)], ""
    if stream.index_end is None:
        raise VideoDownloadError("This stream has no index for time ranges.")

    range_start = start or 0.0
    range_end = stream.duration if end is None else end
    head = transfer.http_request(
        _resolver(video.id, stream)(False)[0],
        headers=video.headers,
        byte_range=(0, stream.index_end),
    )
    covered_start, covered_end, spans = transfer.spans_for_time(
        transfer.parse_sidx(head), stream.index_end, range_start, range_end
    )
    return covered_start, covered_end, spans, f"-{spans[1][0]}-{spans[1][1]}"


def _stream_cache_path(video_id: str, stream: Stream, tag: str) -> Path:
    return CACHE_DIR / video_id / f"{stream.identity}{tag}.{stream.container}"


def _safe_name(title: str) -> str:
    return re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", title).strip(". ")[:150] or "video"


_AUDIO_ENCODE_ARGUMENTS = {
    "mp3": ["-b:a", "192k"],
    "m4a": ["-b:a", "192k"],
}


def download(
    video_id: str,
    output_dir: Path,
    purpose: str,
    container: str,
    *,
    start: float | None = None,
    end: float | None = None,
) -> Path:
    """Download one video for a purpose and verify the finished file."""
    video = fetch_video(video_id)
    ranged = start is not None or end is not None
    plan = make_plan(video, purpose, container, indexed=ranged)
    streams = [s for s in (plan.video, plan.audio) if s is not None]
    spans = [_time_span(video, stream, start, end) for stream in streams]

    total = sum(last - first + 1 for *_, parts, _ in spans for first, last in parts)
    with (
        tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc="Downloading",
            dynamic_ncols=True,
        ) as bar,
        ThreadPoolExecutor(len(streams)) as pool,
    ):
        transfer.cancelled.clear()  # a failure of the previous video is over
        try:
            files = list(
                pool.map(
                    lambda pair: transfer.download(
                        _stream_cache_path(video_id, pair[0], pair[1][3]),
                        pair[1][2],
                        _resolver(video_id, pair[0]),
                        pair[0].identity + pair[1][3],
                        bar.update,
                    ),
                    zip(streams, spans, strict=True),
                )
            )
        except BaseException:
            # Ctrl-C lands here, in the main thread; tell the workers.
            transfer.cancelled.set()
            raise

    range_tag = ""
    if ranged:
        range_tag = f" [{int(start or 0)}-{int(end or video.duration)}s]"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{video.file_stem}{range_tag}.{container}"

    # Each ranged stream starts at its own segment boundary; keep them in sync
    # by placing every input at its real distance from the earliest one.
    origin = min(span[0] for span in spans)
    arguments: list[str] = []
    for path, span in zip(files, spans, strict=True):
        if span[0] > origin:
            arguments += ["-itsoffset", f"{span[0] - origin:.6f}"]
        arguments += ["-i", str(path)]
    if plan.video is not None:
        arguments += ["-map", "0:v:0"]
        arguments += ["-c:v", "copy"] if plan.copy_video else []
        if plan.audio is not None:
            arguments += ["-map", "1:a:0"]
            arguments += ["-c:a", "copy"] if plan.copy_audio else []
        if container == "mp4":
            arguments += ["-movflags", "+faststart"]
    elif plan.copy_audio:
        arguments += ["-map", "0:a:0", "-c:a", "copy"]
    else:
        arguments += ["-map", "0:a:0", *_AUDIO_ENCODE_ARGUMENTS.get(container, [])]

    expected = max(span[1] for span in spans) - origin
    if ranged:
        range_start = start or 0.0
        range_end = video.duration if end is None else end
        if plan.video is None:
            # Audio can be cut anywhere, even when copied.
            arguments += ["-ss", f"{max(range_start - origin, 0.0):.3f}"]
            expected = range_end - range_start
        else:
            # Copied video can only begin on a segment boundary; the end is free.
            expected = range_end - origin
        arguments += ["-t", f"{expected:.3f}"]
    transfer.run_ffmpeg([*arguments, str(output)])

    transfer.verify_product(
        output,
        video=plan.video is not None,
        audio=plan.audio is not None,
        duration=expected,
    )
    _record_route(fetch_video(video_id).client, video_id, "media", ok=True)
    for path in files:  # the verified product replaces the raw streams
        path.unlink(missing_ok=True)
    return output


# --- transcription ----------------------------------------------------------


def _asr_segments(
    video: Video,
    start: float | None,
    end: float | None,
    *,
    align: bool,
    on_segments: Callable[[list[Segment]], None] | None = None,
) -> tuple[list[Segment], str | None, str | None]:
    """Recognise speech in a video (or a time range of it).

    Audio is decoded while it downloads, so the first unit is recognised long
    before the file is complete. Audio and unit results stay in the cache.
    """
    ranged = start is not None or end is not None
    stream = make_plan(video, "asr", "m4a", indexed=ranged).audio
    assert stream is not None
    covered_start, _, spans, tag = _time_span(video, stream, start, end)
    path = _stream_cache_path(video.id, stream, tag)

    range_start = start or 0.0
    skip = range_start - covered_start
    duration = None if end is None else end - range_start
    source: Any = (
        path
        if path.is_file()
        else transfer.stream(
            path, spans, _resolver(video.id, stream), stream.identity + tag
        )
    )
    key = hashlib.sha256(
        json.dumps(
            [
                stream.identity,
                tag,
                skip,
                duration,
                DEFAULT_ASR_MODEL,
                DEFAULT_FORCED_ALIGNER_MODEL if align else None,
                UNIT_SECONDS,
            ]
        ).encode()
    ).hexdigest()[:16]
    result = transcribe_pcm(
        decode_pcm(source, skip=max(skip, 0.0), duration=duration),
        offset=range_start,
        unit_dir=CACHE_DIR / video.id / f"asr-{key}",
        align=align,
        on_segments=on_segments,
    )
    if source is not path:
        _record_route(fetch_video(video.id).client, video.id, "media", ok=True)
    return result


def transcribe(
    video_id: str,
    output_dir: Path,
    output_path: Path | None = None,
    *,
    start: float | None = None,
    end: float | None = None,
    language: str | None = None,
    captions: str = "manual",
    fmt: str = "txt",
    align: bool = True,
    fill_gaps: bool = False,
    notify: Callable[[str], None] = lambda _message: None,
) -> TranscriptionResult:
    """Transcribe a video: captions where they are good, speech recognition
    where they are missing, all on the video's own timeline."""
    video = fetch_video(video_id)
    range_start = start or 0.0
    range_end = video.duration if end is None else end
    if output_path is None:
        tag = f" [{int(range_start)}-{int(range_end)}s]" if start or end else ""
        output_path = output_dir / f"{video.file_stem}{tag}.{fmt}"

    track = (
        None
        if captions == "none"
        else pick_caption(video.captions, language, allow_auto=captions == "auto")
    )
    if track is not None:
        try:
            segments = [
                segment
                for segment in fetch_caption(video, track)
                if range_start <= segment.start < range_end
            ]
        except VideoDownloadError as exc:
            notify(f"Captions could not be fetched ({exc}); using speech recognition.")
            segments = []
        span = range_end - range_start
        covered = (
            ((segments[-1].end or segments[-1].start) - segments[0].start) / span
            if segments and span > 0
            else 0.0
        )
        if segments and covered < MIN_CAPTION_COVERAGE and not fill_gaps:
            notify(
                f"Captions span only {covered:.0%} of the requested time; "
                "using speech recognition instead (--fill-gaps keeps them)."
            )
        elif segments:
            source = segments[0].source
            if fill_gaps:
                for gap_start, gap_end in caption_gaps(
                    segments, range_start, range_end
                ):
                    notify(f"Recognising uncaptioned {gap_start:.0f}-{gap_end:.0f}s.")
                    try:
                        filled, _, _ = _asr_segments(
                            video, gap_start, gap_end, align=align
                        )
                    except TranscriptionError:
                        continue  # nothing was said there
                    segments += filled
                    source = f"{segments[0].source} + qwen for gaps"
                segments.sort(key=lambda segment: segment.start)
            write_segments(segments, output_path, fmt)
            return TranscriptionResult(
                output_path=output_path,
                source=source,
                language=track.language,
            )

    partial = output_path.with_name(f"{output_path.name}.partial")
    first_result: list[float] = []
    started = time.monotonic()

    def on_segments(so_far: list[Segment]) -> None:
        if not first_result and so_far:
            first_result.append(time.monotonic() - started)
            notify(f"First segment after {first_result[0]:.1f}s; live text: {partial}")
        write_segments(so_far, partial, fmt)

    segments, detected, device = _asr_segments(
        video, start, end, align=align, on_segments=on_segments
    )
    write_segments(segments, output_path, fmt)
    partial.unlink(missing_ok=True)
    return TranscriptionResult(
        output_path=output_path,
        source="qwen",
        device_label=device,
        language=detected,
    )

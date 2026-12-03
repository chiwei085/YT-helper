"""Own BiliBili access for ordinary videos (BV ids).

Produces the same Video/Stream objects as the YouTube module, so format
selection, ranged transfer, verification and transcription are shared.

Scope: public `bilibili.com/video/BV...` pages, their parts and collections,
as an anonymous visitor (BiliBili caps that at 480p and usually withholds
subtitles). Bangumi, courses, live, short links and anything that needs a
login or is refused by risk control are left to yt-dlp.
"""

import json
import re
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import ParseResult, parse_qs, urlparse

from yt_helper import transfer
from yt_helper.downloader import VideoDownloadError
from yt_helper.transcription import Segment
from yt_helper.transfer import AccessDenied, ContentUnavailable, TransferError
from yt_helper.youtube import CaptionTrack, PlaylistItem, Stream, Video

PREFIX = "bilibili-"  # longer than any YouTube id, so keys cannot collide
_HOSTS = frozenset({"bilibili.com", "www.bilibili.com", "m.bilibili.com"})
# Media servers refuse requests without the site as referer.
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0 Safari/537.36"
    ),
    "Referer": "https://www.bilibili.com/",
}
_CODEC_NAMES = {"hev1": "hevc", "hvc1": "hevc"}

_states: dict[str, dict[str, Any]] = {}
_videos: dict[str, Video] = {}


def make_key(bvid: str, part: int = 1) -> str:
    return f"{PREFIX}{bvid}" + (f"-p{part}" if part > 1 else "")


def split_key(key: str) -> tuple[str, int]:
    bvid, _, part = key.removeprefix(PREFIX).partition("-p")
    return bvid, int(part or 1)


def url_for(key: str) -> str:
    bvid, part = split_key(key)
    return f"https://www.bilibili.com/video/{bvid}" + (f"?p={part}" if part > 1 else "")


def parse_url(parsed: ParseResult) -> tuple[str, str] | None:
    """(video key, list key) for a BV video URL, else None."""
    if (parsed.hostname or "").lower() not in _HOSTS:
        return None
    match = re.fullmatch(r"/video/(BV[0-9A-Za-z]{10})/?", parsed.path)
    if not match:
        return None
    part = parse_qs(parsed.query).get("p", ["1"])[0]
    return make_key(match[1], int(part) if part.isdigit() else 1), make_key(match[1])


def _request(url: str) -> bytes:
    try:
        return transfer.http_request(url, headers=_HEADERS)
    except TransferError as exc:
        if "412" in str(exc):
            raise AccessDenied(
                "BiliBili's risk control refused the request; try again later."
            ) from exc
        raise


def _api(path: str, **query: Any) -> dict[str, Any]:
    arguments = "&".join(f"{name}={value}" for name, value in query.items())
    try:
        answer = json.loads(_request(f"https://api.bilibili.com{path}?{arguments}"))
    except ValueError as exc:
        raise TransferError("BiliBili returned an unreadable response.") from exc
    if answer.get("code") != 0:
        reason = answer.get("message") or answer.get("code")
        raise AccessDenied(f"BiliBili refused the request: {reason}")
    return answer.get("data") or {}


def _state(bvid: str) -> dict[str, Any]:
    """The watch page's embedded state: title, uploader, parts, collection."""
    if bvid in _states:
        return _states[bvid]
    page = _request(f"https://www.bilibili.com/video/{bvid}/").decode(
        "utf-8", errors="replace"
    )
    match = re.search(r"window\.__INITIAL_STATE__\s*=\s*", page)
    if not match:
        raise AccessDenied("BiliBili did not serve the video page (rate limited?).")
    try:
        state, _ = json.JSONDecoder().raw_decode(page[match.end() :])
    except ValueError as exc:
        raise TransferError("BiliBili's video page was unreadable.") from exc

    code = (state.get("error") or {}).get("trueCode")
    if code == -404:
        raise ContentUnavailable("The video does not exist or is region-restricted.")
    if code == -403:
        raise AccessDenied("BiliBili requires a login for this video.")
    if not (state.get("videoData") or {}).get("pages"):
        raise VideoDownloadError("This kind of BiliBili page is not handled here.")
    _states[bvid] = state
    return state


def _captions(bvid: str, cid: int) -> tuple[CaptionTrack, ...]:
    try:
        listing = _api("/x/player/v2", bvid=bvid, cid=cid).get("subtitle") or {}
    except VideoDownloadError:
        return ()  # captions are optional; speech recognition still works
    tracks = []
    for track in listing.get("subtitles") or ():
        url = track.get("subtitle_url") or ""
        if not url:
            continue
        language = track.get("lan") or ""
        tracks.append(
            CaptionTrack(
                language=language.removeprefix("ai-"),
                kind="auto" if language.startswith("ai-") else "manual",
                name=track.get("lan_doc") or language,
                url=f"https:{url}" if url.startswith("//") else url,
            )
        )
    return tuple(tracks)


def fetch_video(key: str, *, refresh: bool = False) -> Video:
    """Metadata, streams and captions for one part of a video."""
    cached = _videos.get(key)
    if cached is not None and not refresh and time.time() < cached.expires_at:
        return cached

    bvid, part = split_key(key)
    data = _state(bvid)["videoData"]
    pages = data["pages"]
    if not 1 <= part <= len(pages):
        raise ContentUnavailable(f"The video has no part {part}.")
    page = pages[part - 1]
    title = data.get("title") or "Unknown title"
    if len(pages) > 1:
        title = f"{title} p{part:02d} {page.get('part') or ''}".strip()

    play = _api(
        "/x/player/playurl", bvid=bvid, cid=page["cid"], fnval=4048, fourk=1, qn=127
    )
    dash = play.get("dash")
    if not dash:
        raise VideoDownloadError("BiliBili offered no DASH streams for this video.")
    duration = float(play.get("timelength") or 0) / 1000 or float(page["duration"])
    entries = [
        (kind, entry)
        for kind in ("video", "audio")
        for entry in dash.get(kind) or ()
        if entry.get("baseUrl") and (entry.get("SegmentBase") or {}).get("indexRange")
    ]
    # The listing has no sizes; ask each stream once so plans, progress and
    # resume use exact numbers.
    with ThreadPoolExecutor(8) as pool:
        sizes = list(
            pool.map(lambda e: transfer.remote_size(e[1]["baseUrl"], _HEADERS), entries)
        )

    fetched_at = time.time()
    deadlines = []
    streams = []
    for (kind, entry), size in zip(entries, sizes, strict=True):
        codec = entry["codecs"].split(".")[0]
        codec = _CODEC_NAMES.get(codec, codec)
        deadline = parse_qs(urlparse(entry["baseUrl"]).query).get("deadline", [""])[0]
        deadlines.append(float(deadline) if deadline.isdigit() else fetched_at + 3600)
        streams.append(
            Stream(
                itag=int(entry["id"]),
                kind=kind,
                container="mp4",
                codec=codec,
                bitrate=int(entry.get("bandwidth") or 0),
                size=size,
                duration=duration,
                # ponytail: first CDN only; try entry["backupUrl"] if it flakes.
                url=entry["baseUrl"],
                version=f"{page['cid']}-{codec}",
                height=int(entry.get("height") or 0),
                fps=round(float(entry.get("frameRate") or 0)),
                index_end=int(entry["SegmentBase"]["indexRange"].split("-")[1]),
            )
        )
    if not streams:
        raise VideoDownloadError("BiliBili offered no usable streams for this video.")

    video = Video(
        id=key,
        title=title,
        duration=duration,
        uploader=(_state(bvid).get("upData") or {}).get("name") or None,
        client="bilibili",
        fetched_at=fetched_at,
        expires_at=min(deadlines) - 600,
        streams=tuple(streams),
        captions=_captions(bvid, page["cid"]),
        request_headers=_HEADERS,
        display_id=key.removeprefix(PREFIX),
    )
    _videos[key] = video
    return video


def open_playlist(key: str) -> tuple[str, Iterator[PlaylistItem]]:
    """Every part of a multi-part video, else the collection it belongs to."""
    bvid, _ = split_key(key)
    data = _state(bvid)["videoData"]
    title = data.get("title") or "Untitled"
    pages = data["pages"]
    if len(pages) > 1:
        entries = [
            (make_key(bvid, page["page"]), page.get("part") or f"Part {page['page']}")
            for page in pages
        ]
    else:
        season = data.get("ugc_season") or {}
        title = season.get("title") or title
        entries = [
            (make_key(episode["bvid"]), episode.get("title") or "Video")
            for section in season.get("sections") or ()
            for episode in section.get("episodes") or ()
            if episode.get("bvid")
        ] or [(make_key(bvid), title)]
    return title, (
        PlaylistItem(video_key, item_title, position)
        for position, (video_key, item_title) in enumerate(entries, start=1)
    )


def fetch_caption(video: Video, track: CaptionTrack) -> list[Segment]:
    source = f"{track.kind} captions ({track.language})"
    try:
        body = json.loads(transfer.http_request(track.url, headers=video.headers))[
            "body"
        ]
        return [
            Segment(
                float(line["from"]),
                " ".join(line["content"].split()),
                float(line["to"]),
                source,
            )
            for line in body
            if line.get("content", "").strip()
        ]
    except (ValueError, KeyError, TypeError) as exc:
        raise TransferError("The caption track is not readable.") from exc

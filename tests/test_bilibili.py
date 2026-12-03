import json
from pathlib import Path

import pytest

from yt_helper import bilibili, transfer, youtube
from yt_helper.transcription import Segment
from yt_helper.transfer import AccessDenied, ContentUnavailable, TransferError

RECORDED = json.loads(
    (Path(__file__).parent / "fixtures" / "bilibili.json").read_text(encoding="utf-8")
)
BV = "BV1xx411c7mD"


@pytest.fixture(autouse=True)
def site(monkeypatch):
    """Replays a recorded watch page and stream listing (URLs scrubbed)."""
    bilibili._states.clear()
    bilibili._videos.clear()
    state = {"requests": [], "page": RECORDED["page"], "subtitles": []}

    def http_request(url, *, headers=None, data=None, byte_range=None):
        state["requests"].append(url)
        assert headers["Referer"] == "https://www.bilibili.com/"
        if "/x/player/playurl" in url:
            return json.dumps(RECORDED["playurl"]).encode()
        if "/x/player/v2" in url:
            listing = {"subtitle": {"subtitles": state["subtitles"]}}
            return json.dumps({"code": 0, "data": listing}).encode()
        if url.startswith("https://www.bilibili.com/video/"):
            return state["page"].encode()
        return state["caption"]

    monkeypatch.setattr(transfer, "http_request", http_request)
    monkeypatch.setattr(transfer, "remote_size", lambda url, _headers: len(url) * 1000)
    return state


def with_video_data(state, **changes):
    page = json.loads(
        state["page"].split("__INITIAL_STATE__=")[1].split(";(function")[0]
    )
    page["videoData"].update(changes)
    state["page"] = f"<script>window.__INITIAL_STATE__={json.dumps(page)};(function"


def test_urls_become_keys_and_back():
    target = youtube.parse_target(f"https://www.bilibili.com/video/{BV}/?p=3&t=90")
    assert target.video_id == f"bilibili-{BV}-p3"
    assert target.playlist_id == f"bilibili-{BV}"
    assert target.start == 90
    assert target.video_url == f"https://www.bilibili.com/video/{BV}?p=3"
    assert (
        youtube.parse_target(f"https://m.bilibili.com/video/{BV}").video_id
        == f"bilibili-{BV}"
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://www.bilibili.com/bangumi/play/ep123",
        "https://live.bilibili.com/123",
        "https://b23.tv/abc",
        "https://www.bilibili.com/video/av170001",
    ],
)
def test_unhandled_bilibili_pages_are_left_to_yt_dlp(url):
    assert youtube.parse_target(url).video_id is None


def test_fetch_video_from_recorded_page_feeds_the_shared_planner(site):
    video = youtube.fetch_video(f"bilibili-{BV}")
    assert (video.title, video.uploader, video.duration) == (
        "字幕君交流场所",
        "碧诗",
        2055.637,
    )
    assert video.headers["Referer"] == "https://www.bilibili.com/"
    assert video.file_stem == f"字幕君交流场所 [{BV}]"
    assert video.expires_at == 2000000000 - 600
    assert {s.codec for s in video.streams} == {"hevc", "avc1", "av01", "mp4a"}
    assert all(s.index_end and s.size for s in video.streams)
    assert len({s.identity for s in video.streams}) == len(video.streams)

    plan = youtube.make_plan(video, "video", "mp4", indexed=True)
    assert (plan.video.height, plan.video.codec, plan.audio.bitrate) == (
        384,
        "avc1",
        134695,
    )
    assert plan.copy_video and plan.copy_audio
    assert youtube.make_plan(video, "asr", "m4a").audio.itag == 30216

    requests = len(site["requests"])
    assert youtube.fetch_video(f"bilibili-{BV}") is video
    assert len(site["requests"]) == requests  # reused until the URLs expire
    assert youtube.fetch_video(f"bilibili-{BV}", refresh=True) is not video


def test_missing_part_and_error_pages(site):
    with pytest.raises(ContentUnavailable, match="no part 9"):
        bilibili.fetch_video(f"bilibili-{BV}-p9")

    bilibili._states.clear()
    site["page"] = '<script>window.__INITIAL_STATE__={"error":{"trueCode":-404}};'
    with pytest.raises(ContentUnavailable):
        bilibili.fetch_video(f"bilibili-{BV}")

    site["page"] = "<html>please verify</html>"
    with pytest.raises(AccessDenied):
        bilibili.fetch_video(f"bilibili-{BV}")


def test_risk_control_and_api_refusals_are_access_denied(monkeypatch):
    def refused(url, **_kwargs):
        raise TransferError("The source answered with an error (HTTP Error 412: x).")

    monkeypatch.setattr(transfer, "http_request", refused)
    with pytest.raises(AccessDenied, match="risk control"):
        bilibili.fetch_video(f"bilibili-{BV}")

    monkeypatch.setattr(
        transfer, "http_request", lambda url, **_k: b'{"code":-403,"message":"denied"}'
    )
    with pytest.raises(AccessDenied, match="denied"):
        bilibili._api("/x/player/playurl", bvid=BV)


def test_multi_part_title_and_playlist(site):
    with_video_data(
        site,
        pages=[
            {"cid": 1, "page": 1, "part": "Intro", "duration": 10},
            {"cid": 2, "page": 2, "part": "Main", "duration": 20},
        ],
    )
    assert bilibili.fetch_video(f"bilibili-{BV}-p2").title == "字幕君交流场所 p02 Main"
    title, items = youtube.open_playlist(f"bilibili-{BV}")
    assert title == "字幕君交流场所"
    assert [(i.video_id, i.title, i.position) for i in items] == [
        (f"bilibili-{BV}", "Intro", 1),
        (f"bilibili-{BV}-p2", "Main", 2),
    ]


def test_single_part_video_lists_its_collection(site):
    with_video_data(
        site,
        ugc_season={
            "title": "Series",
            "sections": [
                {"episodes": [{"bvid": "BV1aaaaaaaaa", "title": "One"}]},
                {"episodes": [{"bvid": "BV1bbbbbbbbb", "title": "Two"}]},
            ],
        },
    )
    title, items = bilibili.open_playlist(f"bilibili-{BV}")
    assert title == "Series"
    assert [i.video_id for i in items] == [
        "bilibili-BV1aaaaaaaaa",
        "bilibili-BV1bbbbbbbbb",
    ]


def test_video_without_parts_or_collection_is_a_list_of_itself():
    _, items = bilibili.open_playlist(f"bilibili-{BV}")
    assert [i.video_id for i in items] == [f"bilibili-{BV}"]


def test_captions_are_listed_and_parsed(site):
    site["subtitles"] = [
        {
            "lan": "ai-zh",
            "lan_doc": "中文（自动生成）",
            "subtitle_url": "//sub.invalid/a.json",
        },
        {
            "lan": "en",
            "lan_doc": "English",
            "subtitle_url": "https://sub.invalid/b.json",
        },
        {"lan": "ja", "subtitle_url": ""},  # listed but withheld without login
    ]
    video = bilibili.fetch_video(f"bilibili-{BV}")
    assert [(t.language, t.kind, t.url) for t in video.captions] == [
        ("zh", "auto", "https://sub.invalid/a.json"),
        ("en", "manual", "https://sub.invalid/b.json"),
    ]

    site["caption"] = json.dumps(
        {
            "body": [
                {"from": 1.5, "to": 3.0, "content": "你好\n世界"},
                {"from": 3, "to": 4, "content": " "},
            ]
        }
    ).encode()
    assert youtube.fetch_caption(video, video.captions[1]) == [
        Segment(1.5, "你好 世界", 3.0, "manual captions (en)")
    ]
    site["caption"] = b"<html>"
    with pytest.raises(TransferError):
        youtube.fetch_caption(video, video.captions[1])

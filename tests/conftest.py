import json
from pathlib import Path

import pytest

from yt_helper import transfer, youtube

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """No test may touch the real cache or the network."""

    def no_network(*_args, **_kwargs):
        raise AssertionError("unexpected network request")

    monkeypatch.setattr(youtube, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(transfer, "urlopen", no_network)
    monkeypatch.setattr(
        youtube, "_visitor_data", lambda _id, fresh=False: (None, False)
    )
    youtube._videos.clear()
    transfer.stats.clear()
    transfer.cancelled.clear()


@pytest.fixture
def player_response():
    """A recorded player response (URLs scrubbed)."""
    return json.loads((FIXTURES / "player.json").read_text(encoding="utf-8"))


@pytest.fixture
def video(player_response):
    return youtube._parse_video(player_response, "ios", fetched_at=1000.0)

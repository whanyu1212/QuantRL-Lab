from functools import partial
from types import SimpleNamespace

import aiohttp
import pytest


@pytest.fixture
def mock_response_writer(monkeypatch: pytest.MonkeyPatch) -> None:
    # aioresponses 0.7.9 omits the stream writer required by aiohttp 3.14.
    # Mock requests send no bytes, but ClientResponse reads the upload size.
    response = partial(aiohttp.ClientResponse, stream_writer=SimpleNamespace(output_size=0))
    monkeypatch.setattr("aioresponses.core.ClientResponse", response)

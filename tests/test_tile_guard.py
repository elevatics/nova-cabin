import gzip

import pytest

from cabin.nav.tile_guard import validated_tile


def test_retry_once_before_returning_tile():
    encoded = gzip.compress(b"tile")
    calls = []
    def fetch(i):
        calls.append(i)
        return (encoded if i else encoded[:-4]), {}
    assert validated_tile(fetch)[0] == b"tile"
    assert calls == [0, 1]
    with pytest.raises(ValueError):
        validated_tile(lambda _: (encoded[:-1], {}))


def test_bad_crc_never_reaches_cache():
    import zlib
    data = bytearray(gzip.compress(b"tile"))
    data[-8] ^= 1
    attempts = []
    def fetch(i):
        attempts.append(i)
        return bytes(data), {}
    with pytest.raises(zlib.error):
        validated_tile(fetch)
    assert attempts == [0, 1]

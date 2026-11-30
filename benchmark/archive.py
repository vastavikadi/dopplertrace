"""Read selected members of a public ZIP using validated HTTP byte ranges."""

import io
from http.client import IncompleteRead
import re
from time import sleep
from urllib.request import Request, urlopen
import zlib


def cache_audio_member(archive, key, destination, max_bytes):
    """Cache one known WAV after checking the ZIP member's length and CRC."""
    spec = archive.getinfo(key)
    if not 1_000 < spec.file_size < max_bytes:
        raise ValueError("Unexpected size for a published audio clip.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size == spec.file_size:
        if zlib.crc32(destination.read_bytes()) == spec.CRC:
            return
    destination.write_bytes(archive.read(spec))


class RangeReader(io.RawIOBase):
    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.position = 0
        self.cached_start = 0
        self.cached = b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += self.size
        elif whence != io.SEEK_SET:
            raise ValueError("Invalid seek origin.")
        if offset < 0:
            raise ValueError("A ZIP seek would start before the archive.")
        self.position = offset
        return offset

    def read(self, size=-1):
        end = min(self.size, self.position + size) if size >= 0 else self.size
        if end <= self.position:
            return b""
        if end - self.position > 20_000_000:
            raise OSError("A requested archive range exceeds 20 MB.")
        if self.position < self.cached_start or end > self.cached_start + len(self.cached):
            end_fetch = min(self.size, max(end, self.position + 262_144))
            self.cached_start, self.cached = self.position, self._download(self.position, end_fetch)
        value = self.cached[self.position - self.cached_start:end - self.cached_start]
        self.position = end
        return value

    def _download(self, start, end):
        request = Request(self.url, headers={
            "Range": f"bytes={start}-{end - 1}",
            "User-Agent": "DopplerTrace-research/0.4",
        })
        for attempt in range(3):
            try:
                with urlopen(request, timeout=55) as response:
                    span = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if response.status != 206 or not span or tuple(map(int, span.groups())) != (start, end - 1, self.size):
                        raise OSError("The archive server did not honor the requested byte range.")
                    payload = response.read(end - start)
                    if len(payload) != end - start:
                        raise OSError("The archive server returned an incomplete byte range.")
                return payload
            except (OSError, IncompleteRead):
                if attempt == 2:
                    raise
                sleep(2**attempt)

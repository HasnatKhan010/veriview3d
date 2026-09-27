"""Read selected members of a public ZIP using verified HTTPS byte ranges."""
import io
from http.client import IncompleteRead
from pathlib import Path, PurePosixPath
import urllib.request
import urllib.error
import time
import zipfile
import zlib


class RangeReader(io.RawIOBase):
    def __init__(self, url, size, block_size=1024 * 1024):
        if not url.startswith('https://') or size <= 0 or block_size <= 0:
            raise ValueError('Expected HTTPS URL and positive byte counts')
        self.url, self.size, self.block_size = url, size, block_size
        self.position = 0
        self.cache = {}
        self.bytes_fetched = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError('Invalid seek origin')
        position = offset + (self.position if whence == 1 else self.size if whence == 2 else 0)
        if position < 0:
            raise ValueError('Negative seek')
        self.position = position
        return position

    def read(self, length=-1):
        length = max(0, self.size - self.position) if length < 0 else min(length, max(0, self.size - self.position))
        chunks = []
        while length:
            index, offset = divmod(self.position, self.block_size)
            if index not in self.cache:
                start = index * self.block_size
                end = min(start + self.block_size, self.size) - 1
                request = urllib.request.Request(self.url, headers={'Range': f'bytes={start}-{end}'})
                for attempt in range(3):
                    try:
                        with urllib.request.urlopen(request, timeout=120) as response:
                            expected = f'bytes {start}-{end}/{self.size}'
                            if response.status != 206 or response.headers.get('Content-Range') != expected:
                                raise ValueError('Server did not return the exact requested byte range')
                            data = response.read(end - start + 2)
                            if len(data) != end - start + 1:
                                raise ValueError('Truncated/oversized byte range')
                        break
                    except (OSError, urllib.error.URLError, IncompleteRead) as error:
                        if isinstance(error, urllib.error.HTTPError) and error.code not in (429, 500, 502, 503, 504):
                            raise
                        if attempt == 2:
                            raise
                        time.sleep(2*(attempt+1))
                if len(self.cache) >= 8:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[index] = data
                self.bytes_fetched += len(data)
            data = self.cache[index]
            amount = min(length, len(data) - offset)
            chunks.append(data[offset:offset + amount])
            self.position += amount
            length -= amount
        return b''.join(chunks)


def extract_scene(url, archive_size, destination, scene='train'):
    """Select a single scene, reject unsafe names, and let ZipFile verify CRCs."""
    destination = Path(destination)
    reader = RangeReader(url, archive_size)
    with zipfile.ZipFile(reader) as archive:
        selected = []
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if scene not in parts or member.is_dir():
                continue
            relative = PurePosixPath(*parts[parts.index(scene) + 1:])
            if not relative.parts or relative.is_absolute() or '..' in relative.parts or '\\' in member.filename or ':' in member.filename:
                raise ValueError('Unsafe archive member path')
            if relative.parts[0] not in ('images', 'sparse'):
                continue
            selected.append((member, relative))
        if not selected:
            raise ValueError('Scene images and cameras absent from archive')
        for index, (member, relative) in enumerate(selected):
            target = destination.joinpath(*relative.parts)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError('Archive target resolves outside the selected directory')
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file():
                cached = target.read_bytes()
                if len(cached) == member.file_size and zlib.crc32(cached) == member.CRC:
                    continue
            # Read verifies the member CRC before anything is stored.
            data = archive.read(member)
            temporary = target.with_name(target.name + '.download')
            temporary.write_bytes(data)
            temporary.replace(target)
            if index % 25 == 0:
                print(f'Fetched {index + 1}/{len(selected)} scene members', flush=True)
    return {'source_url': url, 'archive_bytes': archive_size,
            'scene': scene, 'member_count': len(selected), 'download_bytes': reader.bytes_fetched,
            'member_names': [str(relative) for _, relative in selected]}

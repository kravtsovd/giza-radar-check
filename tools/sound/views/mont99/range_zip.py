"""List a public ZIP or copy a bounded member prefix via HTTP byte ranges."""

import argparse
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen
import zipfile


class RangeReader(io.RawIOBase):
    """Expose a remote byte-addressable object to Python's ZIP reader."""

    def __init__(self, url, limit=16_000_000):
        self.url = url
        self.limit = limit
        self.pos = 0
        self.transferred = 0
        self.ranges = []
        with urlopen(Request(url, method="HEAD"), timeout=20) as response:
            self.size = int(response.headers["Content-Length"])
            if response.headers.get("Accept-Ranges") != "bytes":
                raise ValueError("The server does not advertise byte ranges")
        self.block_start = 0
        self.block = b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, position, whence=0):
        origin = (0, self.pos, self.size)[whence]
        self.pos = origin + position
        if self.pos < 0:
            raise ValueError("Negative file offset")
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > self.limit:
            raise ValueError("Single read exceeds the transfer cap")
        result = bytearray()
        while len(result) < n:
            end = self.block_start + len(self.block)
            if not self.block_start <= self.pos < end:
                count = min(max(getattr(self, "read_block", 65_536), n - len(result)), self.size - self.pos)
                if self.transferred + count > self.limit:
                    raise ValueError("Transfer cap exceeded")
                lo, hi = self.pos, self.pos + count - 1
                headers = {"Range": f"bytes={lo}-{hi}", "Accept-Encoding": "identity"}
                with urlopen(Request(self.url, headers=headers), timeout=30) as response:
                    expected = f"bytes {lo}-{hi}/{self.size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("Server did not honor the byte range")
                    block = response.read(count)
                if len(block) != count:
                    raise ValueError("Short range response")
                self.transferred += len(block)
                self.ranges.append([lo, hi])
                self.block_start, self.block = lo, block
                end = hi + 1
            take = min(n - len(result), end - self.pos)
            start = self.pos - self.block_start
            result.extend(self.block[start:start + take])
            self.pos += take
        return bytes(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--member")
    parser.add_argument("--prefix", type=int, default=3600)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.member) != bool(args.output) or not 1 <= args.prefix <= 16_000_000:
        parser.error("Set member and output together. Prefix must be 1 to 16000000 bytes.")
    remote = RangeReader(args.url)
    with zipfile.ZipFile(remote) as archive:
        members = [
            {
                "name": member.filename,
                "uncompressed_bytes": member.file_size,
                "compressed_bytes": member.compress_size,
                "compression_method": member.compress_type,
            }
            for member in archive.infolist()
        ]
        if args.member:
            with archive.open(args.member) as member:
                args.output.write_bytes(member.read(args.prefix))
    receipt = {
        "url": args.url,
        "archive_bytes": remote.size,
        "network_payload_bytes": remote.transferred,
        "ranges_inclusive": remote.ranges,
        "members": members,
        "prefix_member": args.member,
        "prefix_bytes": args.output.stat().st_size if args.output else None,
    }
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()


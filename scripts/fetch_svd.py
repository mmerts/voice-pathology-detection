"""Download only what the project needs from the Saarbruecken Voice Database on Zenodo.

The release is 73 zip archives (38 GB). This script never downloads a whole archive: Zenodo
serves HTTP range requests, so it reads each archive's table of contents and pulls single files.

- Audio: every ``<session>-a_n.nsp`` (sustained /a/, normal pitch) from ``data.zip``
  (all 2041 sessions, about 263 MB). Written as 16-bit PCM .wav at the original 50 kHz.
- Labels: ``overview.csv`` from ``healthy.zip`` and every per-diagnosis archive (a few kB each).
  ``data.zip`` has no metadata of its own.

Output:
    data/raw/svd/overview/<archive name>.csv
    data/interim/svd/<session>-a_n.wav

Usage (from the repository root):
    python scripts/fetch_svd.py            # everything
    python scripts/fetch_svd.py --limit 5  # first 5 recordings only, to try it out
"""
import argparse
import io
import json
import struct
import sys
import time
import urllib.parse
import urllib.request
import wave
import zipfile
from pathlib import Path

RECORD = "https://zenodo.org/api/records/16874898"
FILE_URL = "https://zenodo.org/records/16874898/files/{}?download=1"


class HttpFile(io.RawIOBase):
    """Read-only, seekable view of a remote file using HTTP range requests."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        head = self._get(0, 0)
        self.size = int(head.headers["Content-Range"].split("/")[-1])

    def _get(self, start: int, end: int):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(5):
            try:
                return urllib.request.urlopen(req, timeout=60)
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        data = self._get(self.pos, self.pos + n - 1).read()
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def open_remote_zip(name: str) -> zipfile.ZipFile:
    url = FILE_URL.format(urllib.parse.quote(name))
    return zipfile.ZipFile(io.BufferedReader(HttpFile(url), buffer_size=1 << 16))


def nsp_to_wav(nsp: bytes, out: Path) -> int:
    """Convert a CSL .nsp file (IFF: FORM DS16, HEDR + SDA_ chunks, 16-bit mono) to .wav.

    Returns the sampling rate read from the HEDR chunk.
    """
    if nsp[:8] != b"FORMDS16":
        raise ValueError("not a DS16 .nsp file")
    i, fs, pcm = 12, None, None
    while i + 8 <= len(nsp):
        cid, size = nsp[i:i + 4], struct.unpack("<I", nsp[i + 4:i + 8])[0]
        body = nsp[i + 8:i + 8 + size]
        if cid == b"HEDR":
            fs = struct.unpack("<I", body[20:24])[0]  # after the 20-byte date string
        elif cid == b"SDA_":
            pcm = body
        i += 8 + size + (size & 1)
    if fs is None or pcm is None:
        raise ValueError("HEDR or SDA_ chunk missing")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes(pcm)
    return fs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    root = Path(args.root)
    meta_dir = root / "raw" / "svd" / "overview"
    wav_dir = root / "interim" / "svd"
    meta_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    names = [f["key"] for f in json.load(urllib.request.urlopen(RECORD))["files"]]

    # 1) Labels: overview.csv of every archive except data.zip
    for name in sorted(n for n in names if n != "data.zip"):
        out = meta_dir / (Path(name).stem + ".csv")
        if out.exists():
            continue
        out.write_bytes(open_remote_zip(name).read("overview.csv"))
        print("overview", name)

    # 2) Audio: every *-a_n.nsp from data.zip
    z = open_remote_zip("data.zip")
    members = sorted(m for m in z.namelist() if m.endswith("-a_n.nsp"))[: args.limit]
    rates = set()
    for k, m in enumerate(members, 1):
        out = wav_dir / (Path(m).stem + ".wav")
        if out.exists():
            continue
        rates.add(nsp_to_wav(z.read(m), out))
        if k % 100 == 0 or k == len(members):
            print(f"audio {k}/{len(members)}")
    print("sampling rates seen:", sorted(rates) or "none new")


if __name__ == "__main__":
    main()

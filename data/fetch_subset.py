"""Fetch selected complete tracks from the official MUSDB18-HQ ZIP by byte range."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import zipfile
import zlib

import requests


URL = "https://zenodo.org/records/3338373/files/musdb18hq.zip"
ARCHIVE_SIZE = 22656664047
STEMS = ("mixture.wav", "vocals.wav", "bass.wav", "drums.wav", "other.wav")


def fetch_range(session, target, start, stop):
    """Copy the half-open archive range at its original offset; retry interrupted reads."""
    for attempt in range(5):
        try:
            with session.get(URL, headers={"Range": f"bytes={start}-{stop-1}"},
                             params={"range": f"{start}-{stop-1}"}, stream=True,
                             timeout=(15, 90)) as response:
                response.raise_for_status()
                expected = f"bytes {start}-{stop-1}/{ARCHIVE_SIZE}"
                if response.headers.get("Content-Range") != expected:
                    raise IOError(f"Unexpected response range for {expected}")
                target.seek(start)
                for chunk in response.iter_content(1024 * 1024):
                    target.write(chunk)
                if target.tell() != stop:
                    raise IOError("Incomplete archive range")
                return
        except (requests.RequestException, OSError) as error:
            if attempt == 4:
                raise
            delay = 2 ** (attempt + 1)
            if isinstance(error, requests.HTTPError) and error.response.status_code == 429:
                delay = max(delay, int(error.response.headers.get("Retry-After", "60")))
            print(f"Retrying range in {delay}s: {error}", flush=True)
            time.sleep(delay)


def verified(folder, entries):
    for entry in entries:
        path = folder / Path(entry.filename).name
        if not path.is_file() or path.stat().st_size != entry.file_size:
            return False
        crc = 0
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                crc = zlib.crc32(chunk, crc)
        if crc != entry.CRC:
            return False
    return True


def download(root, manifest):
    root.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session, tempfile.TemporaryFile(dir=root) as index:
        tail_start = ARCHIVE_SIZE - 327680
        fetch_range(session, index, tail_start, ARCHIVE_SIZE)
        index.seek(tail_start)
        tail = index.read()
        with zipfile.ZipFile(index) as catalogue:
            for split in ("train", "test"):
                songs = list(manifest[split])
                if split == "train":
                    songs.extend(manifest.get("validation", []))
                for song in dict.fromkeys(songs):
                    if Path(song).name != song or song in ("", ".", ".."):
                        raise ValueError(f"Invalid song name: {song}")
                    entries = [catalogue.getinfo(f"{split}/{song}/{stem}") for stem in STEMS]
                    folder = root / split / song
                    if folder.exists():
                        if not verified(folder, entries):
                            raise ValueError(f"Existing track failed ZIP checks: {folder}")
                        print(f"Verified {split}/{song}", flush=True)
                        continue
                    folder.parent.mkdir(exist_ok=True)
                    start = min(entry.header_offset for entry in entries)
                    last = max(entries, key=lambda entry: entry.header_offset)
                    stop = min(ARCHIVE_SIZE, last.header_offset + last.compress_size + 4096)
                    print(f"Downloading {split}/{song} ({(stop-start)/1e6:.0f} MB)", flush=True)
                    with tempfile.TemporaryFile(dir=root) as archive, tempfile.TemporaryDirectory(dir=folder.parent) as stage:
                        archive.seek(tail_start)
                        archive.write(tail)
                        block = 32 * 1024 * 1024
                        for pos in range(start, stop, block):
                            fetch_range(session, archive, pos, min(pos + block, stop))
                        with zipfile.ZipFile(archive) as zf:
                            for entry in entries:
                                with zf.open(entry) as src, (Path(stage)/Path(entry.filename).name).open("wb") as dst:
                                    shutil.copyfileobj(src, dst, 1024 * 1024)
                        os.rename(stage, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("test_subset.json"))
    args = parser.parse_args()
    download(args.root, json.loads(args.manifest.read_text()))

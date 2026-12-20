"""Official DAVIS-2017 Natural Video Background Loader (DMC-GB / DistractingCS Protocol).

Fetches authentic DAVIS-2017 480p natural video sequences from ETH Zurich's official archive
(`DAVIS-2017-trainval-480p.zip`) via HTTP Range requests (downloading only the selected
train & disjoint held-out test video sequences, never unused masks), center-crops and
resizes frames to `size x size` RGB uint8, and caches them locally under `dmc_bench/davis_cache/`.
"""

from __future__ import annotations

import io
import json
import struct
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

DAVIS_URL = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"

# Disjoint official DAVIS-2017 train (20 videos) and held-out validation/test (10 videos)
# matching the standard DMC-GB / Distracting Control Suite zero-overlap evaluation split.
TRAIN_SEQUENCES = [
    "bear", "bmx-bumps", "boat", "breakdance-flare", "bus",
    "car-turn", "classic-car", "crossing", "dance-jump", "drift-turn",
    "elephant", "flamingo", "hike", "hockey", "mallard-fly",
    "mallard-water", "rhino", "rollerblade", "scooter-gray", "train",
]
TEST_SEQUENCES = [
    "blackswan", "bmx-trees", "breakdance", "camel", "car-roundabout",
    "cows", "dance-twirl", "dog", "drift-chicane", "parkour",
]


class _HttpTailAndDirReader:
    """Minimal HTTP Range reader to parse a remote ZIP Central Directory in 2 requests."""

    def __init__(self, url: str) -> None:
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=20) as resp:
            self.size = int(resp.headers["Content-Length"])

    def fetch_range(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.read()

    def list_entries(self) -> list[dict]:
        """Parse ZIP End-Of-Central-Directory and Central Directory entries."""
        tail_len = min(65557, self.size)
        tail = self.fetch_range(self.size - tail_len, self.size - 1)
        eocd_idx = tail.rfind(b"PK\x05\x06")
        if eocd_idx < 0:
            raise RuntimeError("ZIP End-Of-Central-Directory signature not found")
        _, _, _, _, _, cd_size, cd_offset, _ = struct.unpack_from("<IHHHHIIH", tail, eocd_idx)
        cd = self.fetch_range(cd_offset, cd_offset + cd_size - 1)

        entries: list[dict] = []
        pos = 0
        while pos < len(cd):
            sig = cd[pos : pos + 4]
            if sig != b"PK\x01\x02":
                break
            (
                _, _, _, _, comp_method, _, _, _,
                comp_size, uncomp_size, name_len, extra_len, comment_len,
                _, _, _, local_off,
            ) = struct.unpack_from("<IHHHHHHIIIHHHHHII", cd, pos)
            name = cd[pos + 46 : pos + 46 + name_len].decode("utf-8", errors="replace")
            entries.append(
                {
                    "name": name,
                    "comp_method": comp_method,
                    "comp_size": comp_size,
                    "uncomp_size": uncomp_size,
                    "local_off": local_off,
                }
            )
            pos += 46 + name_len + extra_len + comment_len
        return entries


def _decode_square_rgb(jpeg_bytes: bytes, size: int) -> np.ndarray:
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to decode DAVIS JPEG frame")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    crop = rgb[y0 : y0 + side, x0 : x0 + side]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def _fetch_sequence_frames(
    reader: _HttpTailAndDirReader,
    seq_entries: list[dict],
    size: int,
    max_frames: int = 80,
) -> np.ndarray:
    """Fetch all frames of a DAVIS sequence in ONE contiguous HTTP Range request."""
    seq_entries = sorted(seq_entries, key=lambda e: e["name"])[:max_frames]
    by_off = sorted(seq_entries, key=lambda e: e["local_off"])
    start_off = by_off[0]["local_off"]
    # Add generous margin for local file header (30 + filename + extra <= 512 bytes)
    end_off = min(reader.size - 1, by_off[-1]["local_off"] + by_off[-1]["comp_size"] + 512)
    blob = reader.fetch_range(start_off, end_off)

    frames: list[np.ndarray] = []
    for ent in seq_entries:
        rel = ent["local_off"] - start_off
        if blob[rel : rel + 4] != b"PK\x03\x04":
            raise RuntimeError(f"Bad local header for {ent['name']}")
        _, _, _, comp_method, _, _, _, comp_size, _, name_len, extra_len = struct.unpack_from(
            "<IHHHHHIIIHH", blob, rel
        )
        data_start = rel + 30 + name_len + extra_len
        comp_bytes = blob[data_start : data_start + comp_size]
        if comp_method == 0:
            raw = comp_bytes
        elif comp_method == 8:
            import zlib
            raw = zlib.decompress(comp_bytes, -15)
        else:
            raise RuntimeError(f"Unsupported ZIP compression method {comp_method}")
        frames.append(_decode_square_rgb(raw, size))
    return np.stack(frames, axis=0)


def load_davis_videos(
    cache_dir: Path,
    *,
    size: int = 128,
    max_frames_per_seq: int = 80,
) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    """Return `(train_videos, test_videos, meta)` where each video is `(T, size, size, 3)` uint8 RGB."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / f"davis_meta_{size}.json"
    tr_path = cache_dir / f"davis_train_{size}.npz"
    te_path = cache_dir / f"davis_test_{size}.npz"

    if meta_path.exists() and tr_path.exists() and te_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        tr_z = np.load(tr_path)
        te_z = np.load(te_path)
        train_vids = [tr_z[k] for k in meta["train_sequences"]]
        test_vids = [te_z[k] for k in meta["test_sequences"]]
        return train_vids, test_vids, meta

    t0 = time.perf_counter()
    print(f"  [DAVIS-2017] Reading official ZIP index from {DAVIS_URL} ...")
    reader = _HttpTailAndDirReader(DAVIS_URL)
    entries = reader.list_entries()

    by_seq: dict[str, list[dict]] = {}
    prefix = "DAVIS/JPEGImages/480p/"
    for e in entries:
        name = e["name"]
        if name.startswith(prefix) and name.endswith(".jpg"):
            parts = name[len(prefix) :].split("/")
            if len(parts) == 2:
                by_seq.setdefault(parts[0], []).append(e)

    avail = sorted(by_seq.keys())
    tr_seqs = [s for s in TRAIN_SEQUENCES if s in by_seq]
    te_seqs = [s for s in TEST_SEQUENCES if s in by_seq]
    if len(tr_seqs) < 15 or len(te_seqs) < 8:
        raise RuntimeError(f"Expected DAVIS sequences missing; available sample: {avail[:10]}")

    tr_dict: dict[str, np.ndarray] = {}
    te_dict: dict[str, np.ndarray] = {}
    total_frames = 0
    for split_name, seqs, dst in (("train", tr_seqs, tr_dict), ("test", te_seqs, te_dict)):
        for s in seqs:
            arr = _fetch_sequence_frames(reader, by_seq[s], size=size, max_frames=max_frames_per_seq)
            dst[s] = arr
            total_frames += len(arr)
        print(f"  [DAVIS-2017] Fetched {len(seqs)} {split_name} natural videos ({sum(len(v) for v in dst.values())} frames)")

    np.savez(tr_path, **tr_dict)
    np.savez(te_path, **te_dict)
    meta = {
        "source": DAVIS_URL,
        "size": size,
        "train_sequences": tr_seqs,
        "test_sequences": te_seqs,
        "train_frames": {k: int(len(v)) for k, v in tr_dict.items()},
        "test_frames": {k: int(len(v)) for k, v in te_dict.items()},
        "total_frames": total_frames,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  [DAVIS-2017] Cached {total_frames} real natural video frames ({size}x{size}) in {time.perf_counter()-t0:.1f}s")
    return [tr_dict[k] for k in tr_seqs], [te_dict[k] for k in te_seqs], meta


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "davis_cache"
    tr, te, meta = load_davis_videos(root, size=128)
    print(f"OK: {len(tr)} train videos, {len(te)} test videos, total frames={meta['total_frames']}")

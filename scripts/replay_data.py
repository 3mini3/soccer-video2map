"""Shared on-disk format for the browser replay."""
import gzip
import json
import math
from pathlib import Path


DIST = Path(__file__).resolve().parents[1] / "dist"
CHUNK_MS = 60_000


def point(x, y):
    if x is None or y is None:
        return None
    x, y = float(x), float(y)
    if math.isfinite(x) and math.isfinite(y):
        return [round(x * 100), round(y * 100)]
    return None


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    if path.suffix == ".gz":
        raw = gzip.compress(raw, compresslevel=6, mtime=0)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(raw)
    temporary.replace(path)


def export(directory, metadata, frames):
    if not frames:
        raise ValueError("No tracking frames to export")
    chunks = []
    start = 0
    while start < len(frames):
        stop = start + 1
        cutoff = (frames[start][0] // CHUNK_MS + 1) * CHUNK_MS
        while stop < len(frames) and frames[stop][0] < cutoff:
            stop += 1
        file = f"{len(chunks):03}.json.gz"
        # Repeat the next sample for interpolation at chunk boundaries.
        write_json(directory / file, frames[start:min(stop + 1, len(frames))])
        chunks.append([frames[start][0], file])
        start = stop
    metadata = {**metadata, "version": 1, "chunks": chunks,
                "events": sorted(metadata["events"], key=lambda item: item["at"])}
    write_json(directory / "match.json", metadata)
    return metadata


def register(directory, metadata, default=False):
    directory = directory.resolve()
    metadata_path = directory / "match.json"
    try:
        relative = metadata_path.relative_to(DIST)
    except ValueError:
        return
    path = DIST / "data" / "catalog.json"
    catalog = json.loads(path.read_text()) if path.exists() else {"matches": []}
    entry = {"id": metadata["id"], "label": metadata["title"], "path": relative.as_posix(),
             "kind": metadata["kind"]}
    catalog["matches"] = [item for item in catalog["matches"] if item["id"] != entry["id"]]
    catalog["matches"].append(entry)
    if default or "default" not in catalog:
        catalog["default"] = entry["id"]
    catalog["matches"].sort(key=lambda item: item["id"] != catalog["default"])
    write_json(path, catalog)

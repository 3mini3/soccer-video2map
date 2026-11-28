"""Extract a small public SoccerNet GSR clip without downloading the entire split."""
import argparse
import io
import re
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

REVISION = "3cc710eb6d53a23350a3d2863311c1c0a2e645d7"
BASE = f"https://huggingface.co/datasets/SoccerNet/SN-GSR-2024/resolve/{REVISION}"


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.position = 0
        _, self.size = self.get("bytes=-1")
        self.block_size = 4 * 1024 * 1024
        self.blocks = {}

    def get(self, byte_range):
        url = self.url + "?range=" + byte_range.removeprefix("bytes=")
        request = urllib.request.Request(url, headers={"Range": byte_range})
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206:
                raise OSError("The dataset server did not honor the requested byte range.")
            return response.read(), int(response.headers["Content-Range"].split("/")[-1])

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        origin = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        self.position = origin[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.position + size)
        chunks = []
        while self.position < end:
            block = self.position // self.block_size
            start = block * self.block_size
            if block not in self.blocks:
                last = min(self.size, start + self.block_size) - 1
                data, _ = self.get(f"bytes={start}-{last}")
                if len(self.blocks) >= 4:
                    self.blocks.pop(next(iter(self.blocks)))
                self.blocks[block] = data
            offset = self.position - start
            count = min(end - self.position, self.block_size - offset)
            chunks.append(self.blocks[block][offset:offset + count])
            self.position += count
        return b"".join(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "valid", "test"), default="valid")
    parser.add_argument("--sequence", help="SoccerNet sequence name (default: first in split)")
    parser.add_argument("--seconds", type=int, choices=range(1, 31), default=6)
    parser.add_argument("--output", type=Path, default=Path("inputs/soccernet.mp4"))
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    with zipfile.ZipFile(RemoteZip(f"{BASE}/{args.split}.zip")) as archive:
        groups = {}
        for name in archive.namelist():
            match = re.search(r"(SNGS-\d+)/img1/[^/]+\.jpg$", name, re.I)
            if match:
                groups.setdefault(match[1], []).append(name)
        if args.list:
            print("\n".join(sorted(groups)))
            return
        if not groups:
            raise SystemExit("No SoccerNet frame sequences found in this split.")
        sequence = args.sequence or min(groups)
        if sequence not in groups:
            raise SystemExit(f"{sequence} is unavailable in {args.split}.")
        images = sorted(groups[sequence])[: args.seconds * 25]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            for index, name in enumerate(images):
                (temp / f"{index:06d}.jpg").write_bytes(archive.read(name))
            subprocess.run([
                "ffmpeg", "-v", "error", "-y", "-framerate", "25", "-i", str(temp / "%06d.jpg"),
                "-vf", "scale=1280:-2", "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(args.output),
            ], check=True)
        print(f"{sequence}: {len(images)} frames → {args.output}")


if __name__ == "__main__":
    main()

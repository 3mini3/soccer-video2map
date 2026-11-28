"""Create a portable Colab notebook with the inference scripts embedded."""
import base64
import io
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NAME = "SoccerMaster_Broadcast_Replay.ipynb"


def cell(text, kind="code"):
    node = {"cell_type": kind, "metadata": {}, "source": text.strip().splitlines(keepends=True)}
    if kind == "code":
        node.update(execution_count=None, outputs=[])
    return node


def source_bundle():
    paths = [
        *sorted(path for path in (ROOT / "scripts").glob("*.py") if path.name != Path(__file__).name),
        *sorted((ROOT / "dist").glob("*.mjs")),
        ROOT / "dist/index.html", ROOT / "dist/style.css", ROOT / "requirements-model.txt",
    ]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in paths:
            bundle.writestr(path.relative_to(ROOT).as_posix(), path.read_text())
    return base64.b64encode(buffer.getvalue()).decode()


def main():
    payload = source_bundle()
    cells = [
        cell("""# SoccerMaster Broadcast Replay

このノートブックは、サッカー映像から2Dリプレイを生成します。
「ランタイムのタイプを変更」でGPUを選択してから、上から順に実行してください。T4では4ビットのQwen3-VL-8B-Instructを使います。

既定のデモはSoccerNet GSRのSNGS-021の画像フレームを動画に変換します。追跡座標やイベントの正解データは取得しません。手元の動画を使う場合は入力セルの `INPUT_MODE` を `"upload"` に変更してください。""", "markdown"),
        cell("""
import torch
from importlib.metadata import version

assert torch.cuda.is_available(), "Colabのランタイム設定でGPUを選んでから実行してください。"
print(torch.cuda.get_device_name(0))
print("PyTorch", torch.__version__, "torchvision", version("torchvision"))
"""),
        cell(f"""
import base64
import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path("/content/soccermaster-broadcast")
ROOT.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as source:
    source.extractall(ROOT)
os.chdir(ROOT)
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")

def command(*args):
    subprocess.run([str(arg) for arg in args], cwd=ROOT, check=True)

def venv(name, packages):
    folder = ROOT / ".cache" / name
    python = folder / "bin" / "python"
    if not python.exists():
        command(sys.executable, "-m", "venv", "--system-site-packages", folder)
    command(python, "-m", "pip", "install", "--disable-pip-version-check", "-q", *packages)
    return python

soccer_packages = [line for line in (ROOT / "requirements-model.txt").read_text().splitlines()
                   if line and not line.startswith(("#", "torch==", "torchvision=="))]
SOCCER_PYTHON = venv("soccer-venv", soccer_packages)
QWEN_PYTHON = venv("qwen-venv", ["transformers==4.57.3", "accelerate>=1.10,<2",
                                "bitsandbytes>=0.48,<0.50", "Pillow>=10,<14"])
"""),
        cell("""
from google.colab import files

INPUT_MODE = "demo"  # "demo" または "upload"
START_SECONDS = 0
DURATION_SECONDS = 30  # 連続する入力映像があれば最大300秒
SAMPLE_FPS = 5
INCLUDE_VIDEO = False  # その動画を共有・ホストできる場合だけTrue
VIDEO = ROOT / "inputs" / ("SNGS-021.mp4" if INPUT_MODE == "demo" else "input.mp4")
VIDEO.parent.mkdir(exist_ok=True)
if INPUT_MODE == "demo":
    assert 0 <= START_SECONDS and START_SECONDS + DURATION_SECONDS <= 30
    if not VIDEO.exists():
        command(sys.executable, "scripts/fetch_broadcast.py", "--sequence", "SNGS-021",
                "--seconds", "30", "--output", VIDEO)
    TITLE = "SoccerNet 放送映像からのリプレイ"
    SOURCE_URL = "https://huggingface.co/datasets/SoccerNet/SN-GSR-2024"
    assert not INCLUDE_VIDEO, "デモの放送映像は共有用アーカイブに同梱しません。"
elif INPUT_MODE == "upload":
    uploaded = files.upload()
    assert len(uploaded) == 1, "解析する動画を1本選んでください。"
    original_name, content = uploaded.popitem()
    VIDEO = VIDEO.with_suffix(Path(original_name).suffix or ".mp4")
    VIDEO.write_bytes(content)
    del content
    TITLE = "放送映像からのリプレイ"
    SOURCE_URL = ""
else:
    raise ValueError("INPUT_MODE must be demo or upload.")
"""),
        cell("""
import torch, gc

gc.collect()
torch.cuda.empty_cache()
WORK = ROOT / "work"
command(SOCCER_PYTHON, "scripts/analyse_video.py", VIDEO, "--work", WORK,
        "--device", "cuda", "--start", START_SECONDS, "--seconds", DURATION_SECONDS,
        "--fps", SAMPLE_FPS, "--title", TITLE, "--source-url", SOURCE_URL)
"""),
        cell("""
command(QWEN_PYTHON, "scripts/classify_qwen.py", "--work", WORK, "--backend", "transformers")
"""),
        cell("""
import shutil

options = ["--include-video"] if INCLUDE_VIDEO else []
command(QWEN_PYTHON, "scripts/export_broadcast.py", "--work", WORK, *options)
bundle = shutil.make_archive(str(ROOT / "broadcast-replay"), "zip", ROOT / "dist")
files.download(bundle)
"""),
        cell("""`broadcast-replay.zip` を解凍して、展開先を `python -m http.server 3000` などの静的サーバーで配信すると再生できます。`data/broadcast/run.json` に使用したモデルと推論結果が入っています。""", "markdown"),
    ]
    notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                                            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                "nbformat": 4, "nbformat_minor": 4}
    path = ROOT / NAME
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()

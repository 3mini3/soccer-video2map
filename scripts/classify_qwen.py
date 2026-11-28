"""Enrich video observations with Qwen3-VL-8B-Instruct."""
import argparse
import base64
import io
import json
import re
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

from replay_data import write_json

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
GGUF = "Qwen/Qwen3-VL-8B-Instruct-GGUF"
GGUF_REVISION = "f982a07559d4a2f6c8744d840bf6fccab30eea96"
ROLES = {"player", "goalkeeper", "referee", "unknown"}
EVENTS = {"goal", "substitution", "penalty", "yellow card", "red card", "throw in", "corner",
          "free kick", "off side", "kickoff", "shot", "ball out of play", "unknown"}


def json_object(response):
    decoder = json.JSONDecoder()
    for marker in re.finditer(r"\{", response):
        try:
            value, _ = decoder.raw_decode(response[marker.start():])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            continue
    return {}


def normalized_identity(value):
    role = str(value.get("role") or "").strip().lower()
    number = str(value.get("number") if value.get("number") is not None else "")
    return role if role in ROLES else "unknown", number if re.fullmatch(r"\d{1,2}", number) else None


def normalized_clock(value):
    if isinstance(value, str) and re.fullmatch(r"\d{1,3}:[0-5]\d", value.strip()):
        return value.strip()
    return None


def normalized_score(value):
    if (isinstance(value, list) and len(value) == 2
            and all(type(item) is int and 0 <= item <= 25 for item in value)):
        return value
    return None


def make_sheet(work, samples, width, max_height, columns=2, label=False):
    images = []
    for at, filename in samples:
        with Image.open(work / filename) as source:
            picture = source.convert("RGB")
            picture.thumbnail((width, max_height))
        images.append((at, picture))
    if not images:
        raise ValueError("Qwen needs at least one image.")
    rows = (len(images) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * width, rows * (max_height + 20)), "#101923")
    draw = ImageDraw.Draw(sheet)
    for index, (at, picture) in enumerate(images):
        x, y = index % columns * width, index // columns * (max_height + 20)
        sheet.paste(picture, (x + (width - picture.width) // 2, y + 17))
        if label:
            draw.text((x + 4, y + 2), f"{at / 1000:.1f}s", fill="white")
    return sheet


class TransformersQwen:
    info = {"id": MODEL, "revision": REVISION, "backend": "Transformers", "precision": "NF4"}

    def __init__(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("Select a GPU in Colab before running the Transformers stage.")
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
        self.processor.image_processor.size["longest_edge"] = 512 * 512
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.float16, device_map={"": 0},
            attn_implementation="sdpa",
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                  bnb_4bit_compute_dtype=torch.float16),
        ).eval()
        self.info = {**self.info, "device": torch.cuda.get_device_name(0)}

    def ask(self, prompt, image, limit):
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                  {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                     return_dict=True, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=limit, do_sample=False)
        return self.processor.batch_decode(output[:, inputs.input_ids.shape[1]:],
                                           skip_special_tokens=True)[0]


class LlamaQwen:
    info = {"id": MODEL, "revision": GGUF_REVISION, "checkpoint": GGUF, "backend": "llama.cpp",
            "precision": "Q4_K_M", "device": "CPU"}

    def __init__(self, endpoint):
        self.endpoint = endpoint.rstrip("/")
        with urllib.request.urlopen(f"{self.endpoint}/v1/models", timeout=20) as response:
            models = json.load(response)["data"]
        if not any("qwen3vl8binstruct" in re.sub(r"[^a-z0-9]", "", model["id"].lower()) for model in models):
            raise RuntimeError("The llama.cpp endpoint is not serving Qwen3-VL-8B-Instruct.")

    def ask(self, prompt, image, limit):
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=92)
        uri = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
        body = {"model": MODEL, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": prompt},
        ]}], "temperature": 0, "top_p": 1, "max_tokens": limit, "stream": False}
        request = urllib.request.Request(f"{self.endpoint}/v1/chat/completions",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)["choices"][0]["message"]["content"]


PLAYER_PROMPT = (
    'Look at the soccer athlete crop(s), which show the same tracked person. '
    'Decide whether they are a regular player, goalkeeper, referee, or unknown. '
    'Read the actual visible jersey digits when possible. Do not guess a jersey number from kit color, '
    'face, or context. Return exactly one JSON object, {"role":"player|goalkeeper|referee|unknown",'
    '"number":null}. Replace null with an integer only if the number is legible. No extra text.'
)


def clip_prompt():
    return (
        'These are frames in time order from a real soccer video. The small time printed above each frame '
        'is video elapsed time, not the match clock. Find at most one soccer action you can directly see: '
        'goal, substitution, penalty, yellow card, red card, throw in, corner, free kick, off side, kickoff, '
        'shot, ball out of play, or unknown. A kickoff starts from the center spot; a throw in uses both hands '
        'over the head at the sideline. A substitution needs a visible substitution board or players '
        'clearly exchanging at the touchline. A goal needs the ball reaching the net. '
        'Prefer unknown when evidence is insufficient. '
        'Read a clock and score only from a clearly visible broadcast scoreboard; ignore the added frame labels. '
        'Return JSON only: {"event":"unknown","at":null,"clock":null,"score":null}. '
        'Set at to one of the frame label times in seconds; if score is visible use [left,right].'
    )


def choose_evenly(samples, limit):
    if len(samples) <= limit:
        return samples
    return [samples[round(index * (len(samples) - 1) / (limit - 1))] for index in range(limit)]


def run(args):
    observations = json.loads((args.work / "observations.json").read_text())
    qwen = TransformersQwen() if args.backend == "transformers" else LlamaQwen(args.endpoint)
    start = time.monotonic()
    input_hash = observations["input"]["sha256"]
    progress_path = args.work / "qwen-progress.json"
    saved = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    same_run = saved.get("inputSha256") == input_hash and saved.get("model") == qwen.info
    identities = saved.get("identities", {}) if same_run else {}
    reviews = saved.get("reviews", []) if same_run else []

    def save_progress():
        write_json(progress_path, {"inputSha256": input_hash, "model": qwen.info,
                                   "identities": identities, "reviews": reviews})

    selected = sorted((row for row in observations["players"] if row["crops"]),
                      key=lambda row: (-row["count"], row["start"]))[:args.max_tracks]
    for count, row in enumerate(selected, 1):
        if row["id"] in identities:
            continue
        sheet = make_sheet(args.work, row["crops"], 132, 214, columns=len(row["crops"]))
        result = json_object(qwen.ask(PLAYER_PROMPT, sheet, 68))
        role, number = normalized_identity(result)
        identities[row["id"]] = {"role": role, "number": number, "at": row["crops"][0][0]}
        print(f"Qwen {count}/{len(selected)} · {row['id']} · {role} · {number or '—'}", flush=True)
        save_progress()

    completed_windows = {(item["start"], item["end"]) for item in reviews}
    for window in observations["captionWindows"]:
        if (window["start"], window["end"]) in completed_windows:
            continue
        frames = [frame for frame in observations["reviewFrames"]
                  if window["start"] <= frame[0] <= window["end"]]
        frames = choose_evenly(frames, 5)
        if len(frames) < 2:
            continue
        sheet = make_sheet(args.work, frames, 360, 204, label=True)
        result = json_object(qwen.ask(clip_prompt(), sheet, 112))
        event = str(result.get("event") or "").lower().strip()
        at = result.get("at")
        if type(at) in (float, int) and 0 <= at <= observations["input"]["duration"] / 1000:
            at = min((sample[0] for sample in frames), key=lambda value: abs(value - at * 1000))
        else:
            at = None
        clock = normalized_clock(result.get("clock"))
        score = normalized_score(result.get("score"))
        review = {"start": window["start"], "end": window["end"], "at": at,
                  "event": event if event in EVENTS else "unknown", "clock": clock, "score": score}
        reviews.append(review)
        save_progress()
        print(f"Qwen video evidence at {at}: {review['event']}", flush=True)
    result = {"model": qwen.info, "inputSha256": input_hash,
              "identities": identities, "reviews": reviews, "seconds": round(time.monotonic() - start, 2)}
    write_json(args.work / "qwen.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--backend", choices=("transformers", "llama"), default="transformers")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8091")
    parser.add_argument("--max-tracks", type=int, default=100)
    args = parser.parse_args()
    if args.max_tracks <= 0:
        parser.error("--max-tracks must be positive.")
    run(args)


if __name__ == "__main__":
    main()

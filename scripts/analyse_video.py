"""Run video-only spatial reconstruction and save evidence for the Qwen stage."""
import argparse
import hashlib
import math
import shutil
import subprocess
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torchvision.models.detection import ssdlite320_mobilenet_v3_large

from artifacts import download
from infer_soccermaster import UPSTREAM, WEIGHTS, athletes, homography, load_model, setup, temporal_block
from replay_data import point, write_json


BALL_MODEL = "https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth"


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clip_video(video, target, start, seconds):
    if start == 0 and video.suffix.lower() == ".mp4":
        result = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                          "-of", "csv=p=0", str(video)], text=True)
        if 0 < float(result) <= seconds:
            shutil.copyfile(video, target)
            return
    command = ["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", str(video), "-t", str(seconds),
               "-an", "-vf", "fps=25,scale='min(1920,iw)':-2", "-c:v", "libx264", "-preset", "fast",
               "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)]
    subprocess.run(command, check=True)


def frame_stream(path, rate):
    stream = cv2.VideoCapture(str(path))
    try:
        fps = stream.get(cv2.CAP_PROP_FPS)
        count = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
        if not stream.isOpened() or fps <= 0 or count <= 0:
            raise ValueError("Unable to decode video.")
        samples = iter(dict.fromkeys(np.round(np.arange(0, count, fps / rate)).astype(int)))
        target = next(samples, count)
        shot = 0
        previous = None
        yield round(1000 * count / fps), fps
        for index in range(count):
            ok, frame = stream.read()
            if not ok:
                raise ValueError(f"Video decoding stopped at frame {index} of {count}.")
            mini = cv2.resize(frame, (48, 27), interpolation=cv2.INTER_AREA)
            if previous is not None and np.mean(cv2.absdiff(previous, mini)) > 47:
                shot += 1
            previous = mini
            if index == target:
                yield round(index * 1000 / fps), frame, shot
                target = next(samples, count)
    finally:
        stream.release()


def ball_model(cache, device):
    weights = download(BALL_MODEL, cache / "weights" / "coco-ball-ssdlite.pth")
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval().to(device)


def ball_position(model, frame, transform, device):
    height, width = frame.shape[:2]
    x_offsets = (0, width // 3, width * 2 // 3)
    window = width // 3 + width // 10
    windows = [(0, width), *((left, min(width, left + window)) for left in x_offsets)]
    images = []
    for left, right in windows:
        rgb = cv2.cvtColor(cv2.resize(frame[:, left:right], (320, 320)), cv2.COLOR_BGR2RGB)
        images.append(torch.from_numpy(rgb).to(device).permute(2, 0, 1).float() / 255)
    candidates = []
    for (left, right), prediction in zip(windows, model(images)):
        selected = torch.where((prediction["labels"] == 37) & (prediction["scores"] >= .28))[0]
        for index in selected.tolist():
            x1, y1, x2, y2 = prediction["boxes"][index].tolist()
            x = (left + (x1 + x2) / 640 * (right - left)) / width * 512
            y = (y1 + y2) / 640 * 512
            if (x2 - x1) * (right - left) / 320 > width * .045:
                continue
            location = cv2.perspectiveTransform(np.float32([[[x, y]]]), transform)[0, 0]
            if abs(location[0]) <= 53 and abs(location[1]) <= 35:
                candidates.append((float(prediction["scores"][index]), location))
    return max(candidates, key=lambda item: item[0], default=None)


def crop_person(frame, row):
    x1, y1, x2, y2 = row["bounds"]
    if x2 - x1 < 10 or y2 - y1 < 22:
        return 0, None
    crop = frame[y1:y2, x1:x2]
    sharpness = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    return row["score"] * math.sqrt(crop.shape[0] * crop.shape[1]) * (1 + min(sharpness, 250) / 500), crop


def assign_tracks(tracks, rows, at, shot, frame):
    recent = [i for i, track in enumerate(tracks) if shot == track["shot"] and 0 < at - track["at"] <= 1100]
    assigned = {}
    if recent and rows:
        cost = np.array([
            [np.linalg.norm(tracks[i]["xy"] - row["xy"])
             + np.linalg.norm(tracks[i]["color"] - row["color"]) / 70
             + (8 if (tracks[i]["role"] == "referee") != (row["role"] == "referee") else 0)
             for row in rows] for i in recent
        ])
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] <= 2.5 + (at - tracks[recent[i]]["at"]) / 115:
                assigned[j] = recent[i]
    points = []
    for j, row in enumerate(rows):
        index = assigned.get(j)
        if index is None:
            index = len(tracks)
            tracks.append({"crops": [], "colors": [], "baseRoles": [], "count": 0, "start": at})
        current = tracks[index]
        quality, crop = crop_person(frame, row)
        if crop is not None:
            existing = current["crops"]
            near = next((index for index, (_, sample_time, _) in enumerate(existing)
                         if abs(sample_time - at) < 900), None)
            if near is None or quality > existing[near][0]:
                if near is not None:
                    existing.pop(near)
                existing.append((quality, at, crop.copy()))
                existing.sort(key=lambda item: item[0], reverse=True)
                del existing[2:]
        current["colors"].append(row["color"])
        current["baseRoles"].append(row["role"])
        current.update(at=at, shot=shot, xy=row["xy"], color=row["color"], role=row["role"], count=current["count"] + 1)
        points.append([index, *point(*row["xy"]), 1])
    return points


def write_evidence(directory, tracks):
    eligible = [i for i, track in enumerate(tracks)
                if track["count"] >= 3 and track["baseRoles"].count("player") >= track["count"] / 2]
    clusters = {}
    if len(eligible) >= 4:
        colors = np.float32([np.median(tracks[i]["colors"], axis=0) for i in eligible])
        cv2.setRNGSeed(0)
        _, assignments, centers = cv2.kmeans(colors, 2, None,
                                             (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, .2),
                                             6, cv2.KMEANS_PP_CENTERS)
        if np.linalg.norm(centers[0] - centers[1]) >= 38:
            # Keep the display assignment stable across runs regardless of k-means label order.
            home = int(np.argmin(centers.sum(axis=1)))
            clusters = {i: "home" if int(label) == home else "away"
                        for i, label in zip(eligible, assignments.ravel())}
    results = []
    for i, track in enumerate(tracks):
        role = max(sorted(set(track["baseRoles"])), key=track["baseRoles"].count)
        selected = []
        if track["count"] >= 2:
            for rank, (_, at, crop) in enumerate(track["crops"]):
                file = f"evidence/{i:03}-{rank}.jpg"
                # Pad loosely around the original person crop and avoid stretching jersey digits.
                factor = min(2.5, 192 / max(crop.shape[:2]))
                if factor != 1:
                    crop = cv2.resize(crop, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
                cv2.imwrite(str(directory / file), crop)
                selected.append([at, file])
        results.append({"id": f"track-{i + 1}", "name": f"トラック {i + 1}", "role": role,
                        "team": "official" if role == "referee" else clusters.get(i, "unknown"),
                        "start": track["start"], "end": track["at"], "count": track["count"],
                        "crops": selected})
    return results


def classify_window(backbone, classifier, features, classes):
    sample_count = min(30 if features[0][1].is_cuda else 5, len(features))
    selected = np.linspace(0, len(features) - 1, sample_count).round().astype(int)
    late = torch.cat([features[index][1] for index in selected], dim=0)
    temporal_indices = np.linspace(0, 29, sample_count).round().astype(int).tolist()
    late = late + backbone.temporal_embedding[0, temporal_indices, None, :].to(late.dtype)
    for block in backbone.encoder_blocks[backbone.temporal_start_layer:]:
        late = torch.cat(list(temporal_block(block, late)), dim=0)
    pooled = backbone.head(backbone.post_norm(late))[None]
    logits = classifier({"global_features": pooled}, None)["logits"][0].float().softmax(-1)
    top = logits.topk(3)
    return {"start": features[0][0], "end": features[-1][0],
            "predictions": [[classes[index], round(score, 4)]
                            for index, score in zip(top.indices.tolist(), top.values.tolist())]}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    torch.backends.mha.set_fastpath_enabled(not args.mixed_precision)
    cv2.setNumThreads(1)
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / "evidence").mkdir(exist_ok=True)
    clip = args.work / "video.mp4"
    clip_video(args.video, clip, args.start, args.seconds)
    stream = frame_stream(clip, args.fps)
    duration, source_fps = next(stream)
    backbone, heads, world, classes, roles = load_model(*setup(args.cache), args.device)
    detector, keypoints, lines, classifier = heads
    ball_detector = ball_model(args.cache, args.device)
    tracks, frames, diagnostics, captions, features, review = [], [], [], [], [], []
    prior_ball = None
    precision = torch.float16 if args.device == "cuda" else torch.bfloat16
    next_review = 0
    for index, (at, frame, shot) in enumerate(stream):
        rgb = cv2.cvtColor(cv2.resize(frame, (512, 512), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(rgb).to(args.device).permute(2, 0, 1)[None].float() / 127.5 - 1
        amp = torch.autocast(args.device, dtype=precision) if args.mixed_precision else nullcontext()
        with amp:
            early = backbone.vision_model_embedding(image)
            for block in backbone.encoder_blocks[:backbone.temporal_start_layer]:
                early = block(early, 1, 1)
            state = {"local_features": early[:, None], "global_features": None}
            heatmap = keypoints(state, None)["pred_keypoints_heatmap"][0, 0]
            line_map = lines(state, None)["pred_lines_heatmap"][0, 0, :-1]
            transform, candidates, inliers = homography(heatmap, world)
            detected_lines = int((line_map.flatten(1).max(-1).values >= .2).sum())
            rows = athletes(detector(state, None), transform, frame, roles) if transform is not None else []
            features.append((at, early))
            if at - features[0][0] >= 7500:
                captions.append(classify_window(backbone, classifier, features, classes))
                features = features[-max(1, round(args.fps * 2)):]
        ball = ball_position(ball_detector, frame, transform, args.device) if transform is not None else None
        location = None
        if ball:
            score, xy = ball
            if score >= .65 or (prior_ball and prior_ball[0] == shot and
                                at - prior_ball[1] <= 1000 and
                                np.linalg.norm(xy - prior_ball[2]) <= 4 + (at - prior_ball[1]) * .036):
                location = [*point(*xy), 1]
            prior_ball = (shot, at, xy)
        if not ball:
            prior_ball = None
        pts = assign_tracks(tracks, rows, at, shot, frame)
        frames.append([at, None, location, pts, None, None, shot])
        diagnostics.append([at, candidates, inliers, detected_lines, len(pts)])
        if at >= next_review:
            path = f"evidence/scene-{at:07}.jpg"
            thumbnail = cv2.resize(frame, (768, round(frame.shape[0] * 768 / frame.shape[1])))
            cv2.imwrite(str(args.work / path), thumbnail)
            review.append([at, path])
            next_review = at + 1500
        if index % 5 == 0:
            print(f"{at / 1000:5.1f}s / {duration / 1000:.1f}s · {len(pts)} athletes · shot {shot}", flush=True)
    if len(features) >= 4 and (not captions or features[-1][0] > captions[-1]["end"] + 1000):
        amp = torch.autocast(args.device, dtype=precision) if args.mixed_precision else nullcontext()
        with amp:
            captions.append(classify_window(backbone, classifier, features, classes))
    players = write_evidence(args.work, tracks)
    if not players:
        raise ValueError("No usable pitch projections. Pick a wider broadcast shot with pitch lines.")
    result = {"input": {"sha256": file_digest(args.video), "bytes": args.video.stat().st_size,
                        "start": round(args.start * 1000), "duration": duration, "sourceFps": source_fps},
              "source": {"url": args.source_url, "title": args.title},
              "model": {"revision": UPSTREAM, "weights": WEIGHTS, "device": args.device},
              "fps": args.fps, "players": players, "frames": frames,
              "captionWindows": captions, "reviewFrames": review, "diagnostics": diagnostics}
    write_json(args.work / "observations.json", result)
    print(f"Saved {len(frames)} samples and {len(players)} tracks to {args.work}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".cache/soccer"))
    parser.add_argument("--title", default="放送映像からのリプレイ")
    parser.add_argument("--source-url", default="")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--fps", type=float, default=5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--mixed-precision", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if not 0 < args.seconds <= 300 or not 1 <= args.fps <= 15 or args.start < 0 or args.threads < 1:
        parser.error("Use a clip of 1–300 seconds at 1–15 samples/s and a nonnegative starting offset.")
    run(args)


if __name__ == "__main__":
    main()

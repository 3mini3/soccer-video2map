"""Convert video-only observations into the site's replay format."""
import argparse
import json
import math
import shutil
from pathlib import Path
from statistics import median

from PIL import Image, ImageStat

from classify_qwen import MODEL
from replay_data import DIST, export, register, write_json

LABELS = {
    "goal": ("goal", "ゴール"), "substitution": ("sub", "選手交代"),
    "penalty": ("penalty", "PK"), "yellow card": ("card", "イエローカード"),
    "red card": ("card", "レッドカード"), "second yellow card": ("card", "2枚目のイエローカード"),
    "throw in": ("restart", "スローイン"), "corner": ("restart", "コーナーキック"),
    "free kick": ("restart", "フリーキック"), "off side": ("foul", "オフサイド"),
    "kickoff": ("period", "キックオフ"), "shot": ("shot", "シュート"),
    "ball out of play": ("restart", "ボールアウト"), "var": ("decision", "VAR"),
    "foul with no card": ("foul", "ファウル"),
}
ALIASES = {"start of half game": "kickoff", "saved by goal-keeper": "shot", "shot off target": "shot"}


def event_type(label):
    return ALIASES.get(label, label)


def kickoff_from_motion(frames, windows):
    # Establish a pre-play pause and a coordinated start near the center circle.
    movement = []
    for before, after in zip(frames, frames[1:]):
        dt = (after[0] - before[0]) / 1000
        if not 0 < dt <= 2 or before[6] != after[6]:
            continue
        positions = {pid: (x, y) for pid, x, y, _ in before[3]}
        speeds = [math.dist((x, y), positions[pid]) / (100 * dt)
                  for pid, x, y, _ in after[3] if pid in positions]
        center = sum(math.hypot(x, y) <= 1300 for _, x, y, _ in before[3])
        movement.append([after[0], median(speeds) if len(speeds) >= 10 else None, center])
    for index in range(3, len(movement) - 1):
        before = movement[index - 3:index]
        after = movement[index:index + 2]
        at = after[0][0]
        if (after[1][0] - before[0][0] > 6000 or after[0][2] < 3
                or not all(row[1] is not None and row[1] < 1 for row in before)
                or not all(row[1] is not None and row[1] > 1.6 for row in after)):
            continue
        if any(window["start"] - 1500 <= at <= window["end"] + 1500
               and any(event_type(label) == "kickoff" and probability >= .2
                       for label, probability in window["predictions"]) for window in windows):
            return {"at": at, "type": "period", "label": "キックオフ", "kind": "kickoff",
                    "evidence": ["SoccerMaster", "位置変化"], "detail": "映像内の候補 · 中央でプレー開始",
                    "window": [before[-1][0], after[-1][0]]}
    return None


def collect_events(windows, reviews, frames=()):
    kickoff = kickoff_from_motion(frames, windows)
    candidates = [kickoff] if kickoff else []
    for review in reviews:
        label = review["event"]
        if label not in LABELS or review["at"] is None:
            continue
        if kickoff and label == "kickoff" and abs(review["at"] - kickoff["at"]) <= 3000:
            if "Qwen3-VL" not in kickoff["evidence"]:
                kickoff["evidence"].append("Qwen3-VL")
            continue
        agreement = any(window["start"] <= review["at"] <= window["end"]
                        and any(event_type(kind) == label and score >= .12
                                for kind, score in window["predictions"])
                        for window in windows)
        group, title = LABELS[label]
        candidates.append({"at": review["at"], "type": group, "label": title,
                           "kind": label, "evidence": ["Qwen3-VL", "SoccerMaster"] if agreement else ["Qwen3-VL"],
                           "detail": "映像内の候補 · " + ("両モデルが一致" if agreement else "Qwen3-VL"),
                           "window": [review["start"], review["end"]]})
    for window in windows:
        # Clip classification alone supplies a time range, not a precise event timestamp.
        for raw, score in window["predictions"]:
            label = event_type(raw)
            if label not in LABELS or label in {"goal", "substitution", "penalty", "yellow card", "red card"}:
                continue
            if score < (.65 if label == "kickoff" else .38):
                continue
            if any(item["kind"] == label and window["start"] <= item["at"] <= window["end"]
                   for item in candidates):
                continue
            group, title = LABELS[label]
            candidates.append({"at": window["start"], "type": group, "label": title,
                               "kind": label, "evidence": ["SoccerMaster"],
                               "detail": "区間の候補 · SoccerMaster", "window": [window["start"], window["end"]]})
            break
    unique = []
    for event in sorted(candidates, key=lambda item: item["at"]):
        if unique and unique[-1]["kind"] == event["kind"] and event["at"] - unique[-1]["at"] <= 2500:
            if len(event["evidence"]) > len(unique[-1]["evidence"]):
                unique[-1] = event
            continue
        unique.append(event)
    return unique


def collect_scoreboard(reviews):
    readable = [item for item in reviews if item["at"] is not None and (item["clock"] or item["score"])]
    # Display observations only when neighboring readings agree across two independently read windows.
    output = []
    for before, after in zip(readable, readable[1:]):
        if after["at"] <= before["at"]:
            continue
        clock = after["clock"]
        if clock and before["clock"]:
            def seconds(value):
                minutes, seconds = value.split(":")
                return int(minutes) * 60 + int(seconds)
            dt = seconds(clock) - seconds(before["clock"])
            if not 0 <= dt <= (after["at"] - before["at"]) / 1000 + 3:
                clock = None
        else:
            clock = None
        score = after["score"] if before["score"] == after["score"] else None
        if clock or score:
            output.append({"at": after["at"], "clock": clock, "score": score})
    return output


def jersey_supported(work, samples):
    if len(samples) < 2:
        return bool(samples)
    jersey_colors = []
    for _, file in samples:
        with Image.open(work / file) as image:
            width, height = image.size
            torso = image.crop((int(width * .25), int(height * .2), int(width * .75), int(height * .47)))
            jersey_colors.append(ImageStat.Stat(torso.convert("RGB")).median)
    # Do not carry a visible jersey number across crops that can be different people.
    return math.dist(jersey_colors[0], jersey_colors[1]) <= 90


def run(args):
    observations = json.loads((args.work / "observations.json").read_text())
    qwen = json.loads((args.work / "qwen.json").read_text())
    if qwen["model"]["id"] != MODEL or qwen["inputSha256"] != observations["input"]["sha256"]:
        raise ValueError("Qwen results must come from this input and the requested 8B model.")
    if not qwen["identities"]:
        raise ValueError("No Qwen player observations have been generated.")
    players = []
    withheld = 0
    for before in observations["players"]:
        prediction = qwen["identities"].get(before["id"])
        role = prediction["role"] if prediction and prediction["role"] != "unknown" else before["role"]
        team = "official" if role == "referee" else before["team"] if before["team"] != "official" else "unknown"
        number = prediction["number"] if prediction and role in {"player", "goalkeeper"} else None
        if number is not None and not jersey_supported(args.work, before["crops"]):
            number = None
            withheld += 1
        players.append({"id": before["id"], "name": before["name"], "team": team, "role": role,
                        "number": number,
                        "evidenceAt": prediction["at"] if prediction else None,
                        "roleEvidence": "Qwen3-VL" if prediction and prediction["role"] != "unknown" else "SoccerMaster"})
    events = collect_events(observations["captionWindows"], qwen["reviews"], observations["frames"])
    duration = observations["input"]["duration"]
    metadata = {
        "id": "broadcast", "kind": "broadcast", "title": observations["source"]["title"],
        "competition": "放送映像の解析", "pitch": [105, 68], "duration": duration,
        "fps": observations["fps"], "players": players,
        "hasBall": any(frame[2] is not None for frame in observations["frames"]),
        "teams": {"home": {"name": "推定チーム A", "code": "A"}, "away": {"name": "推定チーム B", "code": "B"}},
        "periods": [{"id": 1, "start": 0, "end": duration, "clock": 0}],
        "events": events, "diagnostics": observations["diagnostics"],
        "scoreboard": collect_scoreboard(qwen["reviews"]), "input": observations["input"],
        "source": {"name": "SoccerMaster + Qwen3-VL", "url": "https://github.com/haolinyang-hlyang/SoccerMaster",
                   "broadcast": observations["source"]["url"],
                   "description": "入力動画から生成した選手位置・背番号・役割・イベント候補です。"},
        "model": {"soccermaster": observations["model"], "qwen": qwen["model"],
                  "qwenTracks": len(qwen["identities"]), "runtimeSeconds": qwen["seconds"]},
    }
    if args.include_video:
        args.output.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.work / "video.mp4", args.output / "broadcast.mp4")
        metadata["video"] = "broadcast.mp4"
    report = {"input": observations["input"], "models": metadata["model"],
              "positionSamples": len(observations["frames"]),
              "projectedSamples": sum(row[2] >= 5 for row in observations["diagnostics"]),
              "ballSamples": sum(frame[2] is not None for frame in observations["frames"]),
              "readableNumberTracks": sum(item["number"] is not None for item in players),
              "withheldNumberTracks": withheld,
              "events": events, "captionWindows": observations["captionWindows"], "qwenReviews": qwen["reviews"]}
    result = export(args.output, metadata, observations["frames"])
    write_json(args.output / "run.json", report)
    register(args.output, result, default=True)
    print(json.dumps({key: value for key, value in report.items() if key != "captionWindows"},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DIST / "data" / "broadcast")
    parser.add_argument("--include-video", action="store_true", help="Use only if the video may be hosted.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

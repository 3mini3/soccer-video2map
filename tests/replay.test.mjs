import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { test } from "node:test";
import { interpolate, selectEvents, toReplayTime, toVideoTime } from "../dist/replay.mjs";

const root = new URL("../dist/", import.meta.url);
const fixture = { fps: 2, periods: [{ start: 0, end: 3000 }] };

test("local video starts at the recorded source offset and ends at the clip boundary", () => {
  assert.equal(toVideoTime(3200, 5000), 8.2);
  assert.equal(toReplayTime(8.2, 5000, 30_000), 3200);
  assert.equal(toReplayTime(4.8, 5000, 30_000), 0);
  assert.equal(toReplayTime(38, 5000, 30_000), 30_000);
});

test("interpolation does not invent a ball or player path across a camera cut", () => {
  const frames = [[0, null, [0, 0, 1], [[0, 0, 0, 1]], null, null, 0],
    [500, null, [100, 0, 1], [[0, 100, 0, 1]], null, null, 0],
    [1000, null, [7000, 0, 1], [[1, 7000, 0, 1]], null, null, 1]];
  assert.equal(interpolate(fixture, frames, 250)[3][0][1], 50);
  assert.deepEqual(interpolate(fixture, frames, 750), frames[1]);
  assert.deepEqual(interpolate(fixture, frames, 1000), frames[2]);
  assert.equal(interpolate(fixture, frames, 2200), null);
});

test("generated catalog uses the staged models and only video-derived records", context => {
  const file = new URL("data/catalog.json", root);
  if (!existsSync(file)) return context.skip("Generate the sample to validate its artifacts.");
  const catalog = JSON.parse(readFileSync(file));
  assert.deepEqual(catalog.matches.map(entry => entry.id), ["broadcast"]);
  const url = new URL(catalog.matches[0].path, root);
  const match = JSON.parse(readFileSync(url));
  const report = JSON.parse(readFileSync(new URL("run.json", url)));
  assert.equal(match.kind, "broadcast");
  assert.equal(match.model.qwen.id, "Qwen/Qwen3-VL-8B-Instruct");
  assert(match.model.qwenTracks > 0);
  assert(report.projectedSamples > 0 && report.positionSamples >= report.projectedSamples);
  assert(match.players.some(player => player.roleEvidence === "Qwen3-VL"));
  assert.equal(match.input.sha256, report.input.sha256);
  for (const [start, path] of match.chunks) {
    const frames = JSON.parse(gunzipSync(readFileSync(new URL(path, url))));
    assert.equal(frames[0][0], start);
    assert(frames.every((frame, index) => (!index || frame[0] > frames[index - 1][0])
      && frame[0] < match.duration && frame[3].every(([id]) => match.players[id])));
  }
  assert(selectEvents(match.events, "all").every(event => event.at >= 0 && event.at < match.duration
    && event.window[0] <= event.at && event.at <= event.window[1]));
});

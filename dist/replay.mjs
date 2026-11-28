export function atOrBefore(items, time, getTime = item => item[0]) {
  let start = 0;
  let end = items.length;
  while (start < end) {
    const middle = Math.floor((start + end) / 2);
    if (getTime(items[middle]) <= time) start = middle + 1;
    else end = middle;
  }
  return start - 1;
}

export function periodAt(match, time) {
  return match.periods[Math.max(0, atOrBefore(match.periods, time, period => period.start))];
}

export function formatClock(ms) {
  const seconds = Math.max(0, Math.floor(ms / 1000));
  return [Math.floor(seconds / 60), seconds % 60].map(value => String(value).padStart(2, "0")).join(":");
}

export function matchClock(match, time) {
  const period = periodAt(match, time);
  return formatClock(period.clock + Math.min(time - period.start, period.end - period.start));
}

export function interpolate(match, frames, time) {
  const period = periodAt(match, time);
  const index = atOrBefore(frames, time);
  const before = frames[index];
  const after = frames[index + 1];
  const maxGap = Math.max(500, 2_000 / match.fps);
  if (!before || before[0] < period.start) {
    return after && after[0] <= period.end && after[0] - time <= maxGap ? after : null;
  }
  if (time - before[0] > maxGap) return null;
  if (!after || after[0] > period.end || after[0] - before[0] > maxGap || before[6] !== after[6]) return before;
  const fraction = (time - before[0]) / (after[0] - before[0]);
  if (fraction <= 0) return before;
  const interpolateValue = (a, b) => a + (b - a) * fraction;
  const nextPoint = new Map(after[3].map(point => [point[0], point]));
  const people = before[3].map(point => {
    const next = nextPoint.get(point[0]);
    return next ? [point[0], interpolateValue(point[1], next[1]), interpolateValue(point[2], next[2]), point[3]] : point;
  });
  const ball = before[2] && after[2] ? [
    interpolateValue(before[2][0], after[2][0]), interpolateValue(before[2][1], after[2][1]), before[2][2],
  ] : before[2];
  const effective = Number.isFinite(before[5]) ? interpolateValue(before[5], after[5]) : undefined;
  return [time, before[1], ball, people, before[4], effective];
}

export function selectEvents(events, filter) {
  if (filter === "all") return events;
  if (filter === "major") return events.filter(event => !["shot", "restart", "foul"].includes(event.type));
  if (filter === "penalty") return events.filter(event => event.type === "penalty" || event.penalty);
  if (filter === "discipline") return events.filter(event => ["foul", "card", "decision"].includes(event.type));
  return events.filter(event => event.type === filter);
}

export function prepareEvents(match) {
  const scoring = match.events.filter(event => event.score);
  const lineup = match.events.filter(event => event.playerIn || event.playerOut);
  const active = new Set(match.players.filter(player => player.starter).map(player => player.id));
  const changes = lineup.map(event => {
    if (event.playerOut) active.delete(event.playerOut);
    if (event.playerIn) active.add(event.playerIn);
    return { at: event.at, active: new Set(active) };
  });
  return { scoring, changes, starters: new Set(match.players.filter(player => player.starter).map(player => player.id)) };
}

export function toVideoTime(replayTime, offsetMs) {
  return (replayTime + offsetMs) / 1000;
}

export function toReplayTime(videoSeconds, offsetMs, duration) {
  return Math.max(0, Math.min(duration, videoSeconds * 1000 - offsetMs));
}

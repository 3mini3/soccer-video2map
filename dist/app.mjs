import { atOrBefore, formatClock, interpolate, matchClock, periodAt, prepareEvents, selectEvents, toReplayTime, toVideoTime } from "./replay.mjs";
import { createPitch } from "./pitch.mjs";

const byId = name => document.getElementById(name);
const text = (name, value) => { byId(name).textContent = value ?? ""; };
const hide = (name, value) => { byId(name).hidden = value; };
const pitch = createPitch(byId("pitch"));
const selector = byId("match-select");
const seek = byId("seek");
const eventList = byId("event-list");
const playerList = byId("player-list");
const video = byId("broadcast-video");
let localVideoUrl;
let videoOffset = 0;
let mediaReady = false;
const labels = { major: "主要", all: "すべて", goal: "ゴール", sub: "交代", penalty: "PK", discipline: "反則・判定",
  shot: "シュート", restart: "再開" };
const icons = { goal: "●", penalty: "P", sub: "↕", foul: "!", card: "▮", shot: "◉", period: "◷", restart: "↻", decision: "✓" };
const eventTranslation = { "ball possession": "ボール保持", "ball out of play": "ボールが外に出る",
  "shot off target": "枠外シュート", "saved by goal-keeper": "GKのセーブ", "start of half game": "前後半の開始",
  "end of half game": "前後半の終了", "free kick": "フリーキック", "corner": "コーナーキック",
  "goal": "ゴール", "lead to corner": "CKにつながるプレー", "throw in": "スローイン",
  "off side": "オフサイド", "penalty": "PK", "foul with no card": "ファウル",
  "yellow card": "イエローカード", "red card": "レッドカード", "substitution": "選手交代",
  "var": "VAR", "clearance": "クリア", "second yellow card": "2枚目のイエローカード",
  "injury": "負傷", "show added time": "アディショナルタイム表示", "foul lead to penalty": "PKにつながるファウル" };

let matches = [];
let match;
let generation = 0;
let time = 0;
let playing = false;
let lastTime = 0;
let playbackFrame;
let filter = "major";
let playerTeam = "home";
let selectedPlayer = null;
let visibleEvents = [];
let activeEvent = -1;
let playerRows = new Map();
let rosterKey;
let chunks = new Map();
let pendingChunks = new Map();
let failedChunks = new Map();

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}

async function loadJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

async function loadChunk(index, owner = match) {
  if (!owner?.chunks[index] || chunks.has(index) || failedChunks.has(index)) return;
  if (pendingChunks.has(index)) return pendingChunks.get(index);
  const request = (async () => {
    try {
      const response = await fetch(new URL(owner.chunks[index][1], owner.url));
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const buffer = await response.arrayBuffer();
      const bytes = new Uint8Array(buffer);
      const stream = new Blob([buffer]).stream();
      const body = bytes[0] === 31 && bytes[1] === 139 ? stream.pipeThrough(new DecompressionStream("gzip")) : stream;
      const frames = await new Response(body).json();
      if (owner !== match) return;
      chunks.set(index, frames);
      while (chunks.size > 9) {
        const current = chunkIndex();
        const furthest = [...chunks.keys()].sort((a, b) => Math.abs(b - current) - Math.abs(a - current))[0];
        chunks.delete(furthest);
      }
    } catch (error) {
      if (owner === match) failedChunks.set(index, error);
    } finally {
      if (owner === match) {
        pendingChunks.delete(index);
        if (!playing && index === chunkIndex()) render();
      }
    }
  })();
  pendingChunks.set(index, request);
  return request;
}

function chunkIndex() {
  return Math.max(0, atOrBefore(match.chunks, time));
}

function filterButtons(id, keys, current, onSelect) {
  const container = byId(id);
  container.replaceChildren(...keys.map(([key, label]) => {
    const button = element("button", label, "filter");
    button.type = "button";
    button.dataset.key = key;
    button.setAttribute("aria-pressed", key === current);
    button.addEventListener("click", () => onSelect(key));
    return button;
  }));
}

function updateFilterButtons(id, current) {
  for (const button of byId(id).children) button.setAttribute("aria-pressed", button.dataset.key === current);
}

function listEvents() {
  visibleEvents = selectEvents(match.events, filter);
  activeEvent = -1;
  if (match.kind === "clip") {
    const note = element("p", "クリップ全体に対するSoccerMasterのイベント推定。時刻の特定はありません。", "list-empty");
    const candidates = (match.predictions ?? []).map(prediction => {
      const row = element("div", undefined, "prediction");
      row.append(element("strong", eventTranslation[prediction.label] || prediction.label));
      return row;
    });
    const quality = match.diagnostics ?? [];
    const mapped = quality.filter(frame => frame[2] >= 5).length;
    const lines = Math.max(0, ...quality.map(frame => frame[3]));
    const summary = element("p", `ピッチ座標の算出 ${mapped} / ${quality.length} フレーム · 検出ライン 最大 ${lines} 本`, "list-empty");
    eventList.replaceChildren(note, ...candidates, summary);
    return;
  }
  const buttons = visibleEvents.map(event => {
    const button = element("button", undefined, "event");
    button.type = "button";
    const icon = element("span", icons[event.type] || "·", `event-icon ${event.type}`);
    icon.setAttribute("aria-hidden", "true");
    const copy = element("span");
    copy.append(element("span", event.label, "event-label"));
    const team = match.teams[event.team];
    const detail = [event.detail, team?.code].filter(Boolean).join(" · ");
    if (detail) copy.append(element("span", detail, "event-detail"));
    button.append(icon, element("time", matchClock(match, event.at), "event-time"), copy);
    button.addEventListener("click", () => {
      setPlaying(false);
      selectedPlayer = event.player ?? event.playerIn ?? null;
      setTime(event.at);
    });
    return button;
  });
  eventList.replaceChildren(...(buttons.length ? buttons : [element("p", "該当するイベントがありません。", "list-empty")]));
  eventList.scrollTop = 0;
}

function updateActiveEvent(scroll = false) {
  if (!visibleEvents.length) return;
  const index = atOrBefore(visibleEvents, time, event => event.at);
  if (index !== activeEvent) {
    eventList.children[activeEvent]?.removeAttribute("aria-current");
    activeEvent = index;
    eventList.children[index]?.setAttribute("aria-current", "true");
  }
  const row = eventList.children[index];
  if (scroll && row && !byId("events-panel").hidden) {
    if (row.offsetTop < eventList.scrollTop || row.offsetTop + row.offsetHeight > eventList.scrollTop + eventList.clientHeight) {
      eventList.scrollTop = Math.max(0, row.offsetTop - eventList.clientHeight * .43);
    }
  }
}

function listPlayers() {
  playerRows = new Map();
  rosterKey = undefined;
  const players = match.players.filter(player => player.team === playerTeam)
    .sort((a, b) => (Number(a.number) || 999) - (Number(b.number) || 999));
  const buttons = players.map(player => {
    const button = element("button", undefined, "player-row");
    button.type = "button";
    button.setAttribute("aria-pressed", selectedPlayer === player.id);
    const description = element("span");
    const status = element("span", "", "player-status");
    const position = player.role === "goalkeeper" ? "GK" : player.position ?? (player.role === "referee" ? "審判" : "選手");
    const proof = Number.isFinite(player.evidenceAt) ? `Qwen3-VL · ${formatClock(player.evidenceAt)}` : player.roleEvidence;
    description.append(element("strong", player.name, "player-name"));
    if (position) description.append(element("span", [position, proof].filter(Boolean).join(" · "), "player-position"));
    button.append(element("span", player.number ?? "·", `player-number ${player.team}`), description, status);
    button.addEventListener("click", () => {
      selectedPlayer = selectedPlayer === player.id ? null : player.id;
      if (selectedPlayer && Number.isFinite(player.evidenceAt)) {
        setPlaying(false);
        setTime(player.evidenceAt);
      } else render();
    });
    playerRows.set(player.id, { button, status });
    return button;
  });
  playerList.replaceChildren(...(buttons.length ? buttons : [element("p", "選手データがありません。", "list-empty")]));
  playerList.scrollTop = 0;
}

function updateRoster(frame, changeIndex) {
  if (byId("players-panel").hidden) return;
  const seen = new Set();
  for (const [index, , , observed] of frame?.[3] ?? []) {
    if ((observed || byId("estimated").checked) && match.players[index]) seen.add(match.players[index].id);
  }
  const currentKey = `${changeIndex}/${selectedPlayer}/${[...seen].sort().join(",")}`;
  if (rosterKey === currentKey) return;
  rosterKey = currentKey;
  const active = match.changes[changeIndex]?.active ?? match.starters;
  for (const [id, row] of playerRows) {
    const tracked = seen.has(id);
    const onField = active.has(id);
    row.status.textContent = tracked ? "表示中" : onField ? "出場中" : "—";
    row.status.classList.toggle("active", tracked || onField);
    row.button.setAttribute("aria-pressed", selectedPlayer === id);
  }
}

function timelineMarkers() {
  const output = [];
  const marks = match.kind === "broadcast" ? match.events : match.events.filter(event => ["goal", "penalty", "sub", "card"].includes(event.type));
  for (const {at, type} of marks) {
    const mark = element("span", undefined, `marker ${type}`);
    mark.style.left = `${100 * at / match.duration}%`;
    output.push(mark);
  }
  for (const period of match.periods.slice(1)) {
    const mark = element("span", undefined, "marker half");
    mark.style.left = `${100 * period.start / match.duration}%`;
    output.push(mark);
  }
  byId("timeline-markers").replaceChildren(...output);
  byId("timeline-labels").replaceChildren(...(match.kind === "match"
    ? ["キックオフ", "ハーフタイム", "試合終了"].map(label => element("span", label)) : []));
}

function render(scroll = false) {
  if (!match) return;
  const period = periodAt(match, time);
  const index = chunkIndex();
  const frames = chunks.get(index);
  const frame = frames ? interpolate(match, frames, time) : null;
  const isClip = match.kind === "clip" || match.kind === "broadcast";
  const done = time >= match.duration;
  const half = match.periods.length > 1 && time === match.periods[0].end;
  const scoreIdx = atOrBefore(match.scoring, time, event => event.at);
  const changesIdx = atOrBefore(match.changes, time, event => event.at);
  const scoreboard = match.scoreboard ?? [];
  const markIndex = atOrBefore(scoreboard, time, mark => mark.at);
  const mark = scoreboard[markIndex];
  const recent = mark && time - mark.at <= 6000 ? mark : null;
  const score = isClip ? recent?.score : match.scoring[scoreIdx]?.score ?? [0, 0];
  text("score", score ? score.join(" : ") : "—");
  text("video-clock", recent?.clock ? `放送時計 ${recent.clock}` : "");
  text("period", isClip ? "短い放送区間" : done ? "試合終了" : half ? "前半終了" : period.id === 1 ? "前半" : "後半");
  const effective = byId("effective").checked && match.ballStatus;
  text("clock", effective ? (Number.isFinite(frame?.[5]) ? formatClock(frame[5]) : "—:—") : matchClock(match, time));
  const matchState = done ? (isClip ? "クリップ終了" : "試合終了") : half ? "ハーフタイム"
    : isClip ? "映像の経過時間" : frame?.[1] === 1 ? "インプレー"
    : frame?.[1] === 0 ? "プレー中断" : "プレー状況の記録なし";
  text("match-state", matchState);
  byId("match-state").dataset.state = frame?.[1] === 0 || half || done ? "stopped" : "default";
  const ballTeam = match.teams[frame?.[4]];
  text("possession", ballTeam ? `ボール保持　${ballTeam.code}` : "");
  text("timeline-time", formatClock(time));
  seek.value = Math.round(time);
  seek.setAttribute("aria-valuetext", matchClock(match, time));
  seek.style.setProperty("--progress", `${100 * time / match.duration}%`);
  const failed = failedChunks.has(index);
  const status = failed ? "位置データを読み込めませんでした。更新して再試行してください。"
    : !frames ? "位置データを読み込み中…" : !frame || (!frame[3].length && !frame[2]) ? "この時点の位置データがありません" : "";
  if (byId("pitch-status").textContent !== status) text("pitch-status", status);
  hide("pitch-status", !status);
  pitch(match, frame, { numbers: byId("numbers").checked, estimated: byId("estimated").checked, player: selectedPlayer });
  updateActiveEvent(scroll);
  updateRoster(frame, changesIdx);
}

function setTime(value, scroll = true, sync = true) {
  if (!match) return;
  time = Math.min(match.duration, Math.max(0, value));
  const index = chunkIndex();
  loadChunk(index);
  if (chunks.has(index) || pendingChunks.has(index)) loadChunk(index + 1);
  if (sync && mediaReady) {
    const target = toVideoTime(time, videoOffset);
    if (Math.abs(video.currentTime - target) > .025) video.currentTime = target;
  }
  render(scroll);
}

function setPlaying(value) {
  if (!match) return;
  playing = value;
  byId("play").dataset.playing = String(value);
  byId("play").setAttribute("aria-label", value ? "一時停止" : "再生");
  if (mediaReady) {
    if (value) {
      video.playbackRate = Number(byId("speed").value);
      video.play().catch(() => {
        text("video-feedback", "映像を再生できませんでした。動画を選び直してください。");
        setPlaying(false);
      });
    } else video.pause();
  }
  cancelAnimationFrame(playbackFrame);
  if (value) {
    lastTime = 0;
    playbackFrame = requestAnimationFrame(advance);
  }
}

function advance(now) {
  if (!playing || !match) return;
  const delta = lastTime ? Math.min(now - lastTime, 120) : 0;
  lastTime = now;
  if (mediaReady) {
    if (failedChunks.has(chunkIndex())) setPlaying(false);
    else setTime(toReplayTime(video.currentTime, videoOffset, match.duration), false, false);
  } else if (chunks.has(chunkIndex())) setTime(time + delta * Number(byId("speed").value), false);
  else if (failedChunks.has(chunkIndex())) setPlaying(false);
  else render();
  if (time >= match.duration) setPlaying(false);
  if (playing) playbackFrame = requestAnimationFrame(advance);
}

function togglePlay() {
  if (!match) return;
  if (!playing && time >= match.duration) setTime(0);
  setPlaying(!playing);
}

function displayMatch() {
  const isClip = match.kind === "clip";
  const isBroadcast = match.kind === "broadcast";
  text("competition", match.competition);
  text("date", [match.date?.replaceAll("-", "."), match.stadium].filter(Boolean).join(" · "));
  text("match-title", match.title);
  document.title = `${match.title} | Broadcast Replay`;
  for (const side of ["home", "away"]) {
    const team = match.teams[side];
    text(`${side}-code`, team.code);
    text(`${side}-name`, team.name);
    text(`${side}-shape`, team.formation ? `${team.formation} · 開始時` : "");
    text(`legend-${side}`, team.code);
  }
  text("pitch-size", match.pitch.join(" × ") + " m");
  text("timeline-total", formatClock(match.duration));
  const badge = byId("source-badge");
  badge.href = match.source.url;
  badge.textContent = match.source.name;
  badge.hidden = false;
  const sampled = isClip || isBroadcast ? "映像外やカメラの関係で位置を取れない場合は、地図上に表示しません。"
    : match.hasExtrapolated ? "半透明のマーカーは放送画面外などの推定位置です。"
    : "実プレー時計は前後半ごとに、ボールが有効な時間だけを合計します。";
  text("data-description", [match.source.description, sampled].filter(Boolean).join("　"));
  const license = byId("source-license");
  license.hidden = !match.source.license;
  license.textContent = match.source.license;
  if (match.source.license) license.href = match.id === "dfl"
    ? "https://creativecommons.org/licenses/by/4.0/" : "./data/SkillCorner-LICENSE.txt";
  const broadcastLink = byId("broadcast-source");
  broadcastLink.hidden = !match.source.broadcast;
  if (match.source.broadcast) broadcastLink.href = match.source.broadcast;
  hide("data-note", false);
  hide("official-legend", !match.players.some(person => person.team === "official"));
  hide("ball-legend", isClip || (isBroadcast && !match.hasBall));
  hide("unknown-legend", !match.players.some(person => person.team === "unknown"));
  hide("estimated-option", !match.hasExtrapolated);
  hide("clock-option", !match.ballStatus);
  resetVideo();
  hide("video-section", !isBroadcast && !match.video);
  byId("view-pair").classList.toggle("has-video", isBroadcast || Boolean(match.video));
  if (match.video) {
    video.src = new URL(match.video, match.url);
    video.load();
  }
  hide("inference-summary", !match.model);
  if (match.model) {
    const projected = match.diagnostics?.filter(row => row[2] >= 5).length ?? 0;
    const count = match.diagnostics?.length ?? 0;
    text("model-summary", `Qwen3-VL-8B-Instruct · ${match.model.qwen.precision} · ${match.model.qwen.device}。ピッチ位置算出 ${projected}/${count} サンプル、Qwen解析 ${match.model.qwenTracks} トラック。`);
    byId("run-report").href = new URL("run.json", match.url);
  }
  const available = Object.entries(labels).filter(([key]) => key === "major" || key === "all" || selectEvents(match.events, key).length);
  filterButtons("event-filters", isClip ? [] : available, filter, value => {
    filter = value;
    updateFilterButtons("event-filters", value);
    listEvents();
    updateActiveEvent(true);
  });
  const teams = Object.entries(match.teams).map(([side, team]) => [side, team.code]);
  if (match.players.some(person => person.team === "official")) teams.push(["official", "審判"]);
  if (match.players.some(person => person.team === "unknown")) teams.push(["unknown", "所属不明"]);
  filterButtons("player-filters", teams, playerTeam, value => {
    playerTeam = value;
    updateFilterButtons("player-filters", value);
    listPlayers();
    render();
  });
  seek.max = match.duration;
  timelineMarkers();
  listEvents();
  listPlayers();
  hide("workspace", false);
  setTime(0);
}

async function openMatch(id) {
  const entry = matches.find(item => item.id === id);
  if (!entry) return;
  const opening = ++generation;
  selector.value = id;
  setPlaying(false);
  hide("workspace", true);
  hide("source-badge", true);
  hide("data-note", true);
  hide("video-section", true);
  hide("fatal-error", true);
  text("competition", "");
  text("date", "");
  text("match-title", "試合を読み込み中…");
  match = undefined;
  const url = new URL(entry.path, document.baseURI);
  try {
    const data = await loadJSON(url);
    if (opening !== generation) return;
    if (data.version !== 1 || !data.chunks?.length) throw new Error("未対応のリプレイ形式");
    match = { ...data, ...prepareEvents(data), url };
    chunks = new Map();
    failedChunks = new Map();
    pendingChunks = new Map();
    filter = data.kind === "broadcast" ? "all" : "major";
    playerTeam = !data.players.some(person => person.team === "home") ? (data.players[0]?.team ?? "home") : "home";
    selectedPlayer = null;
    time = 0;
    byId("effective").checked = false;
    showTab("events");
    displayMatch();
    const location = new URL(window.location.href);
    location.searchParams.set("match", id);
    history.replaceState(null, "", location);
  } catch (error) {
    if (opening !== generation) return;
    showError(error);
  }
}

function showError(error) {
  text("match-title", "リプレイを開けませんでした");
  text("fatal-error", `データを読み込めませんでした（${error.message}）。`);
  hide("fatal-error", false);
}

function showTab(tab, focus = false) {
  for (const id of ["events", "players"]) {
    const button = byId(`${id}-tab`);
    const enabled = id === tab;
    button.setAttribute("aria-selected", enabled);
    button.tabIndex = enabled ? 0 : -1;
    hide(`${id}-panel`, !enabled);
    if (enabled && focus) button.focus();
  }
  render();
}

async function start() {
  try {
    const catalog = await loadJSON("./data/catalog.json");
    matches = catalog.matches;
    selector.replaceChildren(...matches.map(entry => {
      const option = element("option", entry.label);
      option.value = entry.id;
      return option;
    }));
    selector.disabled = false;
    const requested = new URLSearchParams(location.search).get("match");
    await openMatch(matches.some(entry => entry.id === requested) ? requested : catalog.default);
  } catch (error) {
    showError(error);
  }
}

function resetVideo() {
  mediaReady = false;
  videoOffset = 0;
  if (localVideoUrl) URL.revokeObjectURL(localVideoUrl);
  localVideoUrl = undefined;
  video.pause();
  if (video.hasAttribute("src")) {
    video.removeAttribute("src");
    video.load();
  }
  hide("broadcast-video", true);
  hide("video-placeholder", false);
  text("video-feedback", "");
}

byId("local-video").addEventListener("change", async event => {
  const file = event.currentTarget.files[0];
  event.currentTarget.value = "";
  if (!file || !match) return;
  setPlaying(false);
  resetVideo();
  const owner = match;
  if (owner.input?.bytes && file.size !== owner.input.bytes) {
    text("video-feedback", "解析に使った動画とファイルサイズが違います。元の動画を選んでください。");
    return;
  }
  if (owner.input?.sha256 && globalThis.crypto?.subtle && file.size <= 150_000_000) {
    const hash = await crypto.subtle.digest("SHA-256", await file.arrayBuffer()).catch(() => null);
    if (owner !== match) return;
    if (!hash || Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, "0")).join("") !== owner.input.sha256) {
      text("video-feedback", "解析に使った動画と一致しません。元の動画を選んでください。");
      return;
    }
  }
  videoOffset = owner.input?.start ?? 0;
  localVideoUrl = URL.createObjectURL(file);
  video.src = localVideoUrl;
  video.load();
});
video.addEventListener("loadedmetadata", () => {
  if (!match || !video.getAttribute("src")) return;
  if (video.duration * 1000 + 200 < videoOffset + match.duration) {
    text("video-feedback", "この動画は解析区間より短いため同期できません。");
    return;
  }
  mediaReady = true;
  hide("video-placeholder", true);
  hide("broadcast-video", false);
  text("video-feedback", "");
  setTime(time);
});
video.addEventListener("error", () => {
  if (!video.getAttribute("src")) return;
  setPlaying(false);
  resetVideo();
  text("video-feedback", "映像を開けませんでした。ブラウザで再生できるMP4またはWebMを選んでください。");
});
video.addEventListener("ended", () => {
  if (!mediaReady) return;
  setTime(match.duration, true, false);
  setPlaying(false);
});

selector.addEventListener("change", () => openMatch(selector.value));
seek.addEventListener("input", () => setTime(Number(seek.value)));
byId("play").addEventListener("click", togglePlay);
byId("back").addEventListener("click", () => setTime(time - 10_000));
byId("forward").addEventListener("click", () => setTime(time + 10_000));
byId("fullscreen").addEventListener("click", async () => {
  if (document.fullscreenElement) await document.exitFullscreen();
  else await byId("pitch-wrap").requestFullscreen();
});
hide("fullscreen", !document.fullscreenEnabled);
for (const id of ["numbers", "estimated", "effective"]) byId(id).addEventListener("change", () => render());
byId("speed").addEventListener("change", () => {
  if (mediaReady) video.playbackRate = Number(byId("speed").value);
});
for (const id of ["events", "players"]) {
  const button = byId(`${id}-tab`);
  button.addEventListener("click", () => showTab(id));
  button.addEventListener("keydown", event => {
    if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) {
      event.preventDefault();
      const tab = event.key === "Home" ? "events" : event.key === "End" ? "players" : id === "events" ? "players" : "events";
      showTab(tab, true);
    }
  });
}
window.addEventListener("keydown", event => {
  if (!match || event.repeat || event.ctrlKey || event.altKey || event.metaKey ||
      event.target.closest("input, button, select, a, textarea, video")) return;
  if (event.code === "Space") {
    event.preventDefault();
    togglePlay();
  } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    setTime(time + (event.key === "ArrowLeft" ? -10_000 : 10_000));
  }
});
new ResizeObserver(() => render()).observe(byId("pitch"));
start();

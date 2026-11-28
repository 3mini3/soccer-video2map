const palette = {home: "#6ba9ff", away: "#ff9a88", official: "#f5d973", unknown: "#a6b1ca"};

export function createPitch(canvas) {
  const context = canvas.getContext("2d");
  let plan;

  function drawPitch(length, width) {
    const pixelRatio = Math.min(2, window.devicePixelRatio || 1);
    const size = canvas.getBoundingClientRect();
    const w = Math.round(size.width * pixelRatio);
    const h = Math.round(size.height * pixelRatio);
    if (!w || !h) return null;
    if (plan?.w === w && plan?.h === h && plan?.length === length && plan?.width === width) return plan;
    canvas.width = w;
    canvas.height = h;
    const base = document.createElement("canvas");
    base.width = w;
    base.height = h;
    const ctx = base.getContext("2d");
    const scale = Math.min((w - 22 * pixelRatio) / (length + 6), (h - 12 * pixelRatio) / (width + 4));
    const left = (w - length * scale) / 2;
    const top = (h - width * scale) / 2;
    const x = meters => left + meters * scale;
    const y = meters => top + meters * scale;
    const line = (x1, y1, x2, y2) => {
      ctx.beginPath();
      ctx.moveTo(x(x1), y(y1));
      ctx.lineTo(x(x2), y(y2));
      ctx.stroke();
    };
    const rectangle = (l, t, a, b) => ctx.strokeRect(x(l), y(t), a * scale, b * scale);
    const circle = (cx, cy, radius, start = 0, end = Math.PI * 2, fill = false) => {
      ctx.beginPath();
      ctx.arc(x(cx), y(cy), radius * scale, start, end);
      if (fill) ctx.fill();
      else ctx.stroke();
    };
    ctx.fillStyle = "#0b352c";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#16513f";
    ctx.fillRect(x(-2.8), y(-1.8), (length + 5.6) * scale, (width + 3.6) * scale);
    for (let i = 0; i < 12; i++) {
      ctx.fillStyle = i % 2 ? "#1b664d" : "#205e48";
      ctx.fillRect(x(i * length / 12), top, length * scale / 12 + .5, width * scale);
    }
    ctx.strokeStyle = "#bce0cbb5";
    ctx.fillStyle = "#d2eddb";
    ctx.lineWidth = Math.max(1.05 * pixelRatio, scale * .13);
    rectangle(0, 0, length, width);
    line(length / 2, 0, length / 2, width);
    circle(length / 2, width / 2, 9.15);
    circle(length / 2, width / 2, .23, 0, Math.PI * 2, true);
    const cy = width / 2;
    const angle = Math.acos((16.5 - 11) / 9.15);
    for (const side of [1, -1]) {
      const goal = side === 1 ? 0 : length;
      rectangle(Math.min(goal, goal + 16.5 * side), cy - 20.16, 16.5, 40.32);
      rectangle(Math.min(goal, goal + 5.5 * side), cy - 9.16, 5.5, 18.32);
      rectangle(Math.min(goal, goal - side * 2.3), cy - 3.66, 2.3, 7.32);
      circle(goal + 11 * side, cy, .23, 0, Math.PI * 2, true);
      const centerAngle = side === 1 ? 0 : Math.PI;
      circle(goal + 11 * side, cy, 9.15, centerAngle - angle, centerAngle + angle);
      circle(goal, 0, .9, side === 1 ? 0 : Math.PI / 2, side === 1 ? Math.PI / 2 : Math.PI);
      circle(goal, width, .9, side === 1 ? -Math.PI / 2 : Math.PI, side === 1 ? 0 : 1.5 * Math.PI);
    }
    plan = {w, h, length, width, scale, x, y, base, pixelRatio};
    return plan;
  }

  return function draw(match, frame, {numbers, estimated, player}) {
    const [length, width] = match.pitch;
    const view = drawPitch(length, width);
    if (!view) return;
    const {scale, x, y, base, pixelRatio} = view;
    context.drawImage(base, 0, 0);
    if (!frame) return;
    const radius = Math.min(13 * pixelRatio, Math.max(5.8 * pixelRatio, scale * 1.72));
    const location = (px, py) => [
      x(Math.max(-2.5, Math.min(length + 2.5, length / 2 + px / 100))),
      y(Math.max(-1.65, Math.min(width + 1.65, width / 2 + py / 100))),
    ];
    const drawMarker = (px, py, size, color, observed, label, selected = false) => {
      const [cx, cy] = location(px, py);
      context.save();
      context.globalAlpha = observed ? 1 : .66;
      if (selected) {
        context.strokeStyle = "#fff";
        context.lineWidth = 2.5 * pixelRatio;
        context.beginPath();
        context.arc(cx, cy, size + 4 * pixelRatio, 0, 2 * Math.PI);
        context.stroke();
      }
      context.beginPath();
      context.arc(cx, cy, size, 0, 2 * Math.PI);
      context.fillStyle = color;
      context.fill();
      context.lineWidth = 1.25 * pixelRatio;
      context.strokeStyle = "#172638";
      if (!observed) context.setLineDash([2 * pixelRatio, 2 * pixelRatio]);
      context.stroke();
      if (label !== "" && label != null) {
        context.fillStyle = "#102137";
        context.font = `750 ${Math.max(7 * pixelRatio, size * .96)}px system-ui`;
        context.textAlign = "center";
        context.textBaseline = "middle";
        context.fillText(label, cx, cy + pixelRatio * .35);
      }
      context.restore();
    };
    for (const [index, px, py, observed] of frame[3]) {
      const person = match.players[index];
      if (!person || (!observed && !estimated)) continue;
      const official = person.team === "official";
      const label = numbers ? (official ? "R" : person.number ?? "") : "";
      drawMarker(px, py, official ? radius * .74 : radius, palette[person.team] || palette.unknown,
        observed, label, person.id === player);
    }
    const ball = frame[2];
    if (ball && (ball[2] || estimated)) {
      drawMarker(ball[0], ball[1], radius * .38, "#fff", ball[2], "");
    }
  };
}

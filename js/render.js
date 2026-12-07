// Canvas helpers: HiDPI setup, data <-> pixel view, contour loops, arrows.
export function setupCanvas(canvas, cssSize) {
  const dpr = window.devicePixelRatio || 1;
  canvas.style.width = `${cssSize}px`;
  canvas.style.height = `${cssSize}px`;
  canvas.width = Math.round(cssSize * dpr);
  canvas.height = Math.round(cssSize * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

export function clear(ctx, size) {
  ctx.clearRect(0, 0, size, size);
}

// Square data view centred at (cx, cy) with half-width R, mapped onto `size` CSS pixels (y up).
export class View {
  constructor(cx, cy, R, size) {
    Object.assign(this, { cx, cy, R, size });
    this.k = size / (2 * R);
  }
  px(x) { return (x - this.cx + this.R) * this.k; }
  py(y) { return (this.cy + this.R - y) * this.k; }
  toData(px, py) { return [px / this.k + this.cx - this.R, this.cy + this.R - py / this.k]; }
}

export function drawLoops(ctx, view, loops, fill, stroke, lineWidth = 1) {
  ctx.beginPath();
  for (const loop of loops) {
    ctx.moveTo(view.px(loop[0][0]), view.py(loop[0][1]));
    for (let i = 1; i < loop.length; i++) ctx.lineTo(view.px(loop[i][0]), view.py(loop[i][1]));
    ctx.closePath();
  }
  if (fill) { ctx.fillStyle = fill; ctx.fill('evenodd'); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth; ctx.stroke(); }
}

// Arrow from (x0, y0) by (dx, dy) in CSS pixels; longer than maxLen -> clipped and marked with a bar.
export function drawArrow(ctx, x0, y0, dx, dy, color, maxLen, width = 1.6) {
  let len = Math.hypot(dx, dy);
  if (!(len > 0.5)) return false;
  const clipped = len > maxLen;
  if (clipped) { dx *= maxLen / len; dy *= maxLen / len; len = maxLen; }
  const ux = dx / len, uy = dy / len;
  const head = Math.min(6, 0.45 * len);
  const x1 = x0 + dx, y1 = y0 + dy;
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1 - ux * head * 0.8, y1 - uy * head * 0.8);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - ux * head - uy * head * 0.45, y1 - uy * head + ux * head * 0.45);
  ctx.lineTo(x1 - ux * head + uy * head * 0.45, y1 - uy * head - ux * head * 0.45);
  ctx.closePath();
  ctx.fill();
  if (clipped) {   // perpendicular bar just behind the head = "clipped"
    const bx = x1 - ux * (head + 3), by = y1 - uy * (head + 3);
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(bx - uy * 5, by + ux * 5);
    ctx.lineTo(bx + uy * 5, by - ux * 5);
    ctx.stroke();
  }
  return clipped;
}

export function fmt(v, digits = 4) {
  if (v === 0) return '0';
  if (!Number.isFinite(v)) return String(v);
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) return v.toExponential(digits - 1).replace('e+', 'e');
  return v.toPrecision(digits);
}

export interface DepthProfilePoint {
  metres: number;
  value: number | null | undefined;
}

export interface DepthProfileData {
  title: string;
  unit: string;
  points: readonly DepthProfilePoint[];
  activeMetres: number | null;
  format: (value: number) => string;
}

const CHART_HEIGHT = 190;
const MARGIN = { left: 46, right: 12, top: 20, bottom: 8 };
const DEPTH_TICKS_M = [0, 50, 100, 200, 500, 1000, 2000, 3000, 4000, 5000];

export function profileValueRange(values: readonly number[]): readonly [number, number] {
  let low = Math.min(...values);
  let high = Math.max(...values);
  if (!Number.isFinite(low) || !Number.isFinite(high)) return [0, 1];
  if (high - low < 1e-9) {
    low -= 1;
    high += 1;
  }
  const pad = (high - low) * 0.06;
  return [low - pad, high + pad];
}

export function profileDepthY(metres: number, deepest: number, top: number, height: number): number {
  return top + (deepest <= 0 ? 0 : Math.sqrt(Math.max(0, metres)) / Math.sqrt(deepest)) * height;
}

export function profileStats(values: readonly number[]): { mean: number; min: number; max: number } | null {
  if (values.length === 0) return null;
  const sum = values.reduce((total, value) => total + value, 0);
  return { mean: sum / values.length, min: Math.min(...values), max: Math.max(...values) };
}

function niceTicks(low: number, high: number, count: number): number[] {
  const span = high - low;
  if (span <= 0) return [low];
  const raw = span / count;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((factor) => factor * magnitude).find((candidate) => candidate >= raw)!;
  const ticks: number[] = [];
  for (let value = Math.ceil(low / step) * step; value <= high + step * 1e-6; value += step) ticks.push(value);
  return ticks;
}

export function createDepthProfileSection() {
  const root = document.createElement("section");
  root.className = "probe-depth";
  root.hidden = true;
  const head = document.createElement("div");
  head.className = "probe-depth-head";
  const title = document.createElement("span");
  title.className = "probe-depth-title";
  const progress = document.createElement("span");
  progress.className = "probe-depth-progress";
  head.append(title, progress);
  const canvas = document.createElement("canvas");
  canvas.className = "probe-depth-chart";
  canvas.setAttribute("aria-hidden", "true");
  const stats = document.createElement("div");
  stats.className = "probe-depth-stats";
  root.append(head, canvas, stats);

  let last: DepthProfileData | null = null;

  function draw(data: DepthProfileData): void {
    const ratio = window.devicePixelRatio || 1;
    const width = Math.max(160, canvas.clientWidth || root.clientWidth || 320);
    canvas.style.height = `${CHART_HEIGHT}px`;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(CHART_HEIGHT * ratio);
    const context = canvas.getContext("2d");
    if (!context) return;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, CHART_HEIGHT);
    const style = getComputedStyle(root);
    const ink = style.getPropertyValue("--text").trim() || "#1b1a17";
    const muted = style.getPropertyValue("--muted").trim() || "#6e6a60";
    const line = style.getPropertyValue("--line").trim() || "rgba(0,0,0,0.16)";
    const accent = "#c98f2a";
    const plotWidth = width - MARGIN.left - MARGIN.right;
    const plotHeight = CHART_HEIGHT - MARGIN.top - MARGIN.bottom;
    const deepest = data.points[data.points.length - 1]?.metres ?? 0;
    const finite = data.points.filter((point): point is { metres: number; value: number } =>
      Number.isFinite(point.value),
    );
    const [low, high] = profileValueRange(finite.map((point) => point.value));
    const x = (value: number) => MARGIN.left + ((value - low) / (high - low)) * plotWidth;
    const y = (metres: number) => profileDepthY(metres, deepest, MARGIN.top, plotHeight);

    context.font = "11px system-ui, -apple-system, sans-serif";
    context.lineWidth = 1;
    context.strokeStyle = line;
    context.fillStyle = muted;
    context.textAlign = "right";
    context.textBaseline = "middle";
    for (const depth of DEPTH_TICKS_M) {
      if (depth > deepest) continue;
      const at = Math.round(y(depth)) + 0.5;
      context.beginPath();
      context.moveTo(MARGIN.left, at);
      context.lineTo(width - MARGIN.right, at);
      context.stroke();
      context.fillText(depth === 0 ? "0 m" : `-${depth}`, MARGIN.left - 6, at);
    }
    context.textAlign = "center";
    context.textBaseline = "alphabetic";
    if (finite.length > 0) {
      for (const tick of niceTicks(low, high, 4)) {
        const at = Math.round(x(tick)) + 0.5;
        context.beginPath();
        context.moveTo(at, MARGIN.top);
        context.lineTo(at, MARGIN.top + plotHeight);
        context.stroke();
        context.fillText(data.format(tick), at, MARGIN.top - 6);
      }
    }

    if (data.activeMetres !== null && data.activeMetres <= deepest) {
      context.strokeStyle = accent;
      context.lineWidth = 1.5;
      const at = Math.round(y(data.activeMetres)) + 0.5;
      context.beginPath();
      context.moveTo(MARGIN.left, at);
      context.lineTo(width - MARGIN.right, at);
      context.stroke();
    }

    context.strokeStyle = ink;
    context.lineWidth = 1.6;
    context.lineJoin = "round";
    context.beginPath();
    let drawing = false;
    for (const point of data.points) {
      if (!Number.isFinite(point.value)) {
        drawing = false;
        continue;
      }
      const px = x(point.value as number);
      const py = y(point.metres);
      if (drawing) context.lineTo(px, py);
      else context.moveTo(px, py);
      drawing = true;
    }
    context.stroke();
    context.fillStyle = ink;
    for (const point of finite) {
      context.beginPath();
      context.arc(x(point.value), y(point.metres), 1.6, 0, Math.PI * 2);
      context.fill();
    }
  }

  function render(data: DepthProfileData | null): void {
    last = data;
    if (!data) {
      root.hidden = true;
      return;
    }
    root.hidden = false;
    title.textContent = data.title;
    const values = data.points.map((point) => point.value).filter((value): value is number => Number.isFinite(value));
    const read = data.points.filter((point) => point.value !== undefined).length;
    progress.textContent = read < data.points.length ? `${read} / ${data.points.length}` : "";
    const summary = profileStats(values);
    stats.textContent = summary
      ? `x̄ ${data.format(summary.mean)}   ↓${data.format(summary.min)}   ↑${data.format(summary.max)} ${data.unit}`.trimEnd()
      : "";
    draw(data);
  }

  window.addEventListener("resize", () => {
    if (last && !root.hidden) draw(last);
  });

  return { root, render };
}

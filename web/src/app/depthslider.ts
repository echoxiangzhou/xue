import { familyLevels, familyOf } from "../data/levels";
import { type ForecastBundleId, hasBundle } from "../data/manifest";
import { formatOceanDepth, isOceanDepthFamily, oceanDepthMetres, oceanDepthOfBundle } from "../data/oceandepth";
import { t } from "../ui/i18n/i18n";
import type { PageState } from "./pagestate";
import type { ViewComposition, ViewState } from "./viewstate";

export interface DepthSliderDeps {
  readonly page: Readonly<Pick<PageState, "manifest">>;
  readonly view: Readonly<Pick<ViewState, "field" | "lines">>;
  readonly activateComposition: (next: ViewComposition) => Promise<void>;
}

const TICK_DEPTHS_M = [0, 100, 500, 1000, 2000, 4000];

interface Stop {
  id: ForecastBundleId;
  metres: number;
}

export function createDepthSlider(deps: DepthSliderDeps) {
  const root = document.createElement("div");
  root.className = "depth-slider";
  root.hidden = true;
  const caption = document.createElement("span");
  caption.className = "depth-slider-caption";
  const readout = document.createElement("span");
  readout.className = "depth-slider-readout";
  const track = document.createElement("div");
  track.className = "depth-slider-track";
  track.tabIndex = 0;
  track.setAttribute("role", "slider");
  track.setAttribute("aria-orientation", "vertical");
  const fill = document.createElement("div");
  fill.className = "depth-slider-fill";
  const thumb = document.createElement("div");
  thumb.className = "depth-slider-thumb";
  const ticks = document.createElement("div");
  ticks.className = "depth-slider-ticks";
  track.append(fill, thumb);
  const body = document.createElement("div");
  body.className = "depth-slider-body";
  body.append(track, ticks);
  root.append(caption, readout, body);
  document.body.append(root);

  let stops: Stop[] = [];
  let index = 0;
  let renderedKey = "";
  let commitTimer: ReturnType<typeof setTimeout> | undefined;

  function fraction(at: number): number {
    return stops.length <= 1 ? 0 : at / (stops.length - 1);
  }

  function paint(): void {
    const stop = stops[index];
    if (!stop) return;
    const at = fraction(index) * 100;
    thumb.style.top = `${at}%`;
    fill.style.height = `${at}%`;
    const label = `${formatOceanDepth(stop.metres)} m`;
    readout.textContent = label;
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", String(stops.length - 1));
    track.setAttribute("aria-valuenow", String(index));
    track.setAttribute("aria-valuetext", label);
  }

  function renderTicks(): void {
    const nodes: HTMLElement[] = [];
    const deepest = stops[stops.length - 1]?.metres ?? 0;
    for (const depth of TICK_DEPTHS_M) {
      if (depth > deepest) continue;
      let nearest = 0;
      for (let at = 0; at < stops.length; at += 1) {
        if (Math.abs(stops[at]!.metres - depth) < Math.abs(stops[nearest]!.metres - depth)) nearest = at;
      }
      const tick = document.createElement("span");
      tick.className = "depth-slider-tick";
      tick.style.top = `${fraction(nearest) * 100}%`;
      tick.textContent = depth === 0 ? "0 m" : `${depth.toLocaleString("en-US")}`;
      nodes.push(tick);
    }
    ticks.replaceChildren(...nodes);
  }

  function commit(): void {
    clearTimeout(commitTimer);
    const stop = stops[index];
    if (!stop || stop.id === deps.view.field) return;
    void deps.activateComposition({ fill: stop.id, lines: deps.view.lines });
  }

  function select(next: number, immediately: boolean): void {
    const clamped = Math.max(0, Math.min(stops.length - 1, next));
    if (clamped === index && !immediately) return;
    index = clamped;
    paint();
    clearTimeout(commitTimer);
    if (immediately) commit();
    else commitTimer = setTimeout(commit, 350);
  }

  function indexAt(clientY: number): number {
    const rect = track.getBoundingClientRect();
    const share = rect.height <= 0 ? 0 : (clientY - rect.top) / rect.height;
    return Math.round(Math.max(0, Math.min(1, share)) * (stops.length - 1));
  }

  track.addEventListener("pointerdown", (event) => {
    if (stops.length < 2) return;
    event.preventDefault();
    track.focus();
    track.setPointerCapture(event.pointerId);
    index = indexAt(event.clientY);
    paint();
    const move = (next: PointerEvent): void => {
      index = indexAt(next.clientY);
      paint();
    };
    const up = (): void => {
      track.removeEventListener("pointermove", move);
      track.removeEventListener("pointerup", up);
      track.removeEventListener("pointercancel", up);
      commit();
    };
    track.addEventListener("pointermove", move);
    track.addEventListener("pointerup", up);
    track.addEventListener("pointercancel", up);
  });

  track.addEventListener("keydown", (event) => {
    const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1, PageDown: 5, PageUp: -5 }[event.key];
    if (step !== undefined) {
      event.preventDefault();
      select(index + step, false);
    } else if (event.key === "Home" || event.key === "End") {
      event.preventDefault();
      select(event.key === "Home" ? 0 : stops.length - 1, true);
    }
  });

  function sync(): void {
    const run = deps.page.manifest;
    const field = deps.view.field;
    const family = field === null ? null : familyOf(field);
    if (!run || field === null || !isOceanDepthFamily(family)) {
      root.hidden = true;
      return;
    }
    const shipped = familyLevels(family, (id) => hasBundle(run, id)).filter((id) => hasBundle(run, id));
    if (shipped.length < 2) {
      root.hidden = true;
      return;
    }
    const key = `${family}|${shipped.join(",")}`;
    if (key !== renderedKey) {
      renderedKey = key;
      stops = shipped.map((id) => ({ id, metres: oceanDepthMetres(family, oceanDepthOfBundle(id)?.index ?? 1) }));
      renderTicks();
    }
    caption.textContent = t("depthCaption");
    track.setAttribute("aria-label", t("depthCaption"));
    const at = stops.findIndex((stop) => stop.id === field);
    index = at < 0 ? 0 : at;
    root.hidden = false;
    paint();
  }

  return { sync };
}

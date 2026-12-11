import "./sourcebar.css";
import { FORECAST_MODEL_IDS, type ForecastModelId } from "../data/manifest";
import { escapes } from "../ui/escapestack";
import type { PageState } from "./pagestate";

export interface SourceBarDeps {
  readonly bar: HTMLElement | null;
  readonly track: HTMLElement | null;
  readonly toggle: HTMLButtonElement | null;
  readonly collapse: HTMLButtonElement | null;
  readonly rail: HTMLElement | null;
  readonly modelRows: readonly HTMLAnchorElement[];
  readonly page: Readonly<Pick<PageState, "selectedModelId" | "activeCase">>;
  readonly switchModel: (modelId: ForecastModelId) => void;
}

const DRAG_THRESHOLD_PX = 4;
const FADE_PX = 28;
const GAP_PX = 10;
const EDGE_PX = 16;
const MAX_WIDTH_PX = 560;

export function createSourceBar(deps: SourceBarDeps) {
  const { bar, track, toggle, collapse, rail } = deps;
  let open = false;
  let dragged = false;

  const surface = {
    isOpen: () => open,
    close: () => setOpen(false),
  };

  function pill(row: HTMLAnchorElement): HTMLAnchorElement {
    const id = row.dataset.model as ForecastModelId;
    const link = document.createElement("a");
    link.className = "source-pill";
    link.href = row.href;
    link.dataset.model = id;
    link.draggable = false;
    const name = document.createElement("span");
    name.className = "source-pill-name";
    name.textContent = row.querySelector(".model-name")?.textContent?.trim() ?? id;
    const detail = document.createElement("small");
    detail.textContent = row.querySelector("small")?.textContent?.trim() ?? "";
    link.append(name, detail);
    link.addEventListener("click", (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      if (dragged || id === deps.page.selectedModelId) return;
      deps.switchModel(id);
    });
    return link;
  }

  function syncFade(): void {
    if (!track) return;
    const clipped = track.scrollWidth - track.clientWidth;
    track.style.setProperty("--fade-start", `${clipped > 1 && track.scrollLeft > 1 ? FADE_PX : 0}px`);
    track.style.setProperty("--fade-end", `${clipped > 1 && track.scrollLeft < clipped - 1 ? FADE_PX : 0}px`);
  }

  function place(): void {
    if (!open || !bar || !toggle) return;
    const rect = toggle.getBoundingClientRect();
    bar.style.top = `${rect.top + rect.height / 2}px`;
    bar.style.right = `${window.innerWidth - rect.left + GAP_PX}px`;
    bar.style.maxWidth = `${Math.min(MAX_WIDTH_PX, Math.max(0, rect.left - GAP_PX - EDGE_PX))}px`;
    syncFade();
  }

  function centerActive(): void {
    if (!track) return;
    const active = track.querySelector<HTMLElement>('[aria-current="true"]');
    if (active) track.scrollLeft = active.offsetLeft - (track.clientWidth - active.offsetWidth) / 2;
    syncFade();
  }

  function setOpen(next: boolean): void {
    if (!bar || !toggle) return;
    open = next && deps.page.activeCase === null;
    bar.hidden = !open;
    toggle.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      escapes.opened(surface);
      place();
      centerActive();
    } else if (bar.contains(document.activeElement)) {
      toggle.focus();
    }
  }

  function sync(): void {
    if (!bar || !track || !toggle) return;
    toggle.hidden = deps.page.activeCase !== null;
    if (toggle.hidden && open) setOpen(false);
    if (track.childElementCount === 0) {
      const rows = deps.modelRows.filter((row) => FORECAST_MODEL_IDS.includes(row.dataset.model as ForecastModelId));
      track.replaceChildren(...rows.map(pill));
    }
    const current = deps.page.selectedModelId;
    for (const link of track.querySelectorAll<HTMLElement>(".source-pill")) {
      if (link.dataset.model === current) link.setAttribute("aria-current", "true");
      else link.removeAttribute("aria-current");
    }
    if (open) centerActive();
  }

  toggle?.addEventListener("click", () => setOpen(!open));
  collapse?.addEventListener("click", () => setOpen(false));
  rail?.addEventListener("scroll", place, { passive: true });
  window.addEventListener("resize", place);

  if (track) {
    track.addEventListener("scroll", syncFade, { passive: true });
    track.addEventListener(
      "wheel",
      (event) => {
        if (Math.abs(event.deltaY) <= Math.abs(event.deltaX) || track.scrollWidth <= track.clientWidth) return;
        track.scrollLeft += event.deltaY;
        event.preventDefault();
      },
      { passive: false },
    );
    track.addEventListener("pointerdown", (event) => {
      if (event.pointerType !== "mouse" || event.button !== 0) return;
      const startX = event.clientX;
      const startLeft = track.scrollLeft;
      dragged = false;
      const move = (next: PointerEvent): void => {
        const dx = next.clientX - startX;
        if (Math.abs(dx) > DRAG_THRESHOLD_PX) dragged = true;
        if (dragged) track.scrollLeft = startLeft - dx;
      };
      const up = (): void => {
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", up);
        setTimeout(() => {
          dragged = false;
        }, 0);
      };
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", up);
    });
  }

  return { sync };
}

import { beforeEach, describe, expect, it } from "vitest";
import { createDatasetSearch } from "../../web/src/app/datasetsearch";

let list: HTMLElement;
let input: HTMLInputElement;
let empty: HTMLElement;
let search: ReturnType<typeof createDatasetSearch>;

function shown(): string[] {
  return [...list.querySelectorAll<HTMLAnchorElement>("a[data-model]")]
    .filter((link) => !link.closest(".is-filtered"))
    .map((link) => link.dataset.model!);
}

function headings(): string[] {
  return [...list.querySelectorAll<HTMLElement>(".field-group-heading")]
    .filter((heading) => !heading.classList.contains("is-filtered"))
    .map((heading) => heading.textContent!);
}

function type(text: string): void {
  input.value = text;
  input.dispatchEvent(new Event("input"));
}

beforeEach(() => {
  document.body.innerHTML = `
    <div class="model-switch">
      <p class="field-group-heading">Forecast</p>
      <div class="model-row"><a data-model="gfs" href="/gfs"><span class="model-name">GFS</span><small>NOAA 0.25°</small></a><button>Swipe</button></div>
      <a data-model="ecmwf" href="/ecmwf"><span class="model-name">ECMWF</span><small>IFS 0.25°</small></a>
      <p class="field-group-heading">Ocean</p>
      <a data-model="wenhai" href="/wenhai"><span class="model-name">WENHAI-E2E</span><small>问海 全球海洋 1/12°</small></a>
    </div>
    <input id="search" />
    <p id="empty" hidden></p>`;
  list = document.querySelector(".model-switch")!;
  input = document.querySelector("#search")!;
  empty = document.querySelector("#empty")!;
  search = createDatasetSearch({ list, input, empty });
});

describe("the dataset search", () => {
  it("matches the name, the detail and the code, and hides the groups it empties", () => {
    type("问海");
    expect(shown()).toEqual(["wenhai"]);
    expect(headings()).toEqual(["Ocean"]);
    type("ifs");
    expect(shown()).toEqual(["ecmwf"]);
    expect(headings()).toEqual(["Forecast"]);
    type("gfs");
    expect(shown()).toEqual(["gfs"]);
    expect(empty.hidden).toBe(true);
  });

  it("needs every word to match, and says so when nothing does", () => {
    type("0.25 noaa");
    expect(shown()).toEqual(["gfs"]);
    type("nothing here");
    expect(shown()).toEqual([]);
    expect(headings()).toEqual([]);
    expect(empty.hidden).toBe(false);
  });

  it("shows everything again once reset", () => {
    type("wenhai");
    search.reset();
    expect(input.value).toBe("");
    expect(shown()).toEqual(["gfs", "ecmwf", "wenhai"]);
    expect(headings()).toEqual(["Forecast", "Ocean"]);
  });
});

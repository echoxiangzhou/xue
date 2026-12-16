export interface DatasetSearchDeps {
  readonly list: HTMLElement;
  readonly input: HTMLInputElement;
  readonly empty: HTMLElement;
}

function normalize(text: string): string {
  return text.normalize("NFKC").toLowerCase().replace(/\s+/g, " ").trim();
}

function itemText(item: HTMLElement): string {
  const link = item.matches("a") ? item : item.querySelector<HTMLAnchorElement>("a");
  if (!link) return "";
  return normalize(`${link.textContent ?? ""} ${link.dataset.model ?? ""} ${link.getAttribute("href") ?? ""}`);
}

export function createDatasetSearch(deps: DatasetSearchDeps) {
  function apply(): void {
    const terms = normalize(deps.input.value)
      .split(" ")
      .filter((term) => term !== "");
    let heading: HTMLElement | null = null;
    let headingShows = false;
    let anyShown = false;
    const closeGroup = (): void => {
      heading?.classList.toggle("is-filtered", !headingShows);
    };
    for (const child of [...deps.list.children] as HTMLElement[]) {
      if (child.matches(".field-group-heading")) {
        closeGroup();
        heading = child;
        headingShows = false;
        continue;
      }
      const text = itemText(child);
      const shows = text !== "" && terms.every((term) => text.includes(term));
      child.classList.toggle("is-filtered", !shows);
      if (shows) {
        headingShows = true;
        anyShown = true;
      }
    }
    closeGroup();
    deps.empty.hidden = anyShown;
  }

  function reset(): void {
    if (deps.input.value === "") return;
    deps.input.value = "";
    apply();
  }

  deps.input.addEventListener("input", apply);
  deps.input.addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    const first = [...deps.list.querySelectorAll<HTMLAnchorElement>("a[data-model]")].find(
      (link) => link.offsetParent !== null,
    );
    if (!first) return;
    event.preventDefault();
    first.click();
  });

  return { reset };
}

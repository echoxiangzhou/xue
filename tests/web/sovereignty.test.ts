import { layers, namedFlavor } from "@protomaps/basemaps";
import { afterEach, describe, expect, it } from "vitest";
import { type BasemapStyle, withChinaSovereignty } from "../../web/src/map/basemap";
import { setLocale } from "../../web/src/ui/i18n/i18n";

function styled(lang: string): BasemapStyle["layers"] {
  return withChinaSovereignty(layers("protomaps", namedFlavor("light"), { lang }) as BasemapStyle["layers"]);
}

function layer(list: BasemapStyle["layers"], id: string) {
  return list.find((item) => item.id === id) as unknown as {
    filter: unknown;
    layout?: Record<string, unknown>;
  };
}

afterEach(async () => {
  await setLocale("en");
});

describe("the basemap's China sovereignty", () => {
  it("leaves Taiwan out of the country names and labels it as a province", async () => {
    await setLocale("zh");
    const list = styled("zh-Hans");
    expect(JSON.stringify(layer(list, "places_country").filter)).toContain('["!=",["get","wikidata"],"Q865"]');
    const taiwan = layer(list, "places_taiwan");
    expect(taiwan.filter).toEqual(["==", ["get", "wikidata"], "Q865"]);
    expect(taiwan.layout?.["text-field"]).toBe("台湾省");
  });

  it("names the province in traditional script and keeps the localized name elsewhere", async () => {
    await setLocale("zh-Hant");
    expect(layer(styled("zh-Hant"), "places_taiwan").layout?.["text-field"]).toBe("臺灣省");
    await setLocale("en");
    const region = layer(styled("en"), "places_region");
    expect(layer(styled("en"), "places_taiwan").layout?.["text-field"]).toEqual(region.layout?.["text-field"]);
  });

  it("draws no national border around Hong Kong and Macao", () => {
    expect(JSON.stringify(layer(styled("en"), "boundaries_country").filter)).toContain('"within"');
  });

  it("adds exactly one layer", () => {
    expect(styled("en").length).toBe(layers("protomaps", namedFlavor("light"), { lang: "en" }).length + 1);
  });
});

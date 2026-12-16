import { describe, expect, it } from "vitest";
import { chartRow, vectorMaxMagnitude } from "../../web/src/data/charts";
import { identityForBundleId, identityForParameter, identityForParameterPair } from "../../web/src/data/identity";
import { familyLevels, familyOf } from "../../web/src/data/levels";
import {
  formatOceanDepth,
  isOceanDepthFamily,
  OCEAN_DEPTH_BUNDLE_IDS,
  oceanDepthBundleId,
  oceanDepthIndices,
  oceanDepthMetres,
  oceanDepthOfBundle,
} from "../../web/src/data/oceandepth";
import { REGISTRY } from "../../web/src/data/registry";
import { variableSpec } from "../../web/src/data/variables";
import { profileDepthY, profileStats, profileValueRange } from "../../web/src/features/probe/depthprofile";

type Parameter = Parameters<typeof identityForParameter>[0];

function parameter(id: string): Parameter {
  return (REGISTRY.variables as unknown as Record<string, { parameter: Parameter }>)[id]!.parameter;
}

describe("the ocean depth levels", () => {
  it("reads fifty temperature and salinity levels and forty current levels off the registry", () => {
    expect(oceanDepthIndices("seatemp")).toHaveLength(50);
    expect(oceanDepthIndices("seasalt")).toHaveLength(50);
    expect(oceanDepthIndices("seacur")).toHaveLength(40);
    expect(OCEAN_DEPTH_BUNDLE_IDS).toHaveLength(49 + 49 + 39);
  });

  it("names the surface member first and each level by its index", () => {
    expect(oceanDepthBundleId("seatemp", 1)).toBe("sst");
    expect(oceanDepthBundleId("seasalt", 1)).toBe("sss");
    expect(oceanDepthBundleId("seacur", 1)).toBe("current");
    expect(oceanDepthBundleId("seatemp", 7)).toBe("thetao07");
    expect(oceanDepthBundleId("seacur", 40)).toBe("cur40");
    expect(oceanDepthOfBundle("so50")).toEqual({ family: "seasalt", index: 50 });
    expect(oceanDepthOfBundle("cur41")).toBeNull();
    expect(oceanDepthOfBundle("thetao1")).toBeNull();
  });

  it("takes each depth from the level's own parameter block", () => {
    expect(oceanDepthMetres("seatemp", 1)).toBe(0);
    expect(oceanDepthMetres("seatemp", 18)).toBeCloseTo(47.37369, 5);
    expect(oceanDepthMetres("seatemp", 50)).toBeCloseTo(5727.917, 3);
    expect(oceanDepthMetres("seacur", 40)).toBeCloseTo(1941.893, 3);
    expect(formatOceanDepth(1.541375)).toBe("1.5");
    expect(formatOceanDepth(47.37369)).toBe("47");
  });

  it("identifies a level from its parameter block and back from its id", () => {
    expect(identityForParameter(parameter("thetao18"))).toEqual({ family: "thetao", level: 18, vector: false });
    expect(identityForParameter(parameter("so02"))).toEqual({ family: "so", level: 2, vector: false });
    expect(identityForParameterPair(parameter("uo33"), parameter("vo33"))).toEqual({
      family: "current",
      level: 33,
      vector: true,
    });
    expect(identityForParameterPair(parameter("uo"), parameter("vo"))).toEqual({
      family: "current",
      level: null,
      vector: true,
    });
    expect(identityForBundleId("thetao18")).toEqual({ family: "thetao", level: 18, vector: false });
    expect(variableSpec("cur05")?.family).toBe("seacur");
  });

  it("puts each level behind its surface member's tile", () => {
    expect(familyOf("sst")).toBe("seatemp");
    expect(familyOf("thetao30")).toBe("seatemp");
    expect(familyOf("cur10")).toBe("seacur");
    expect(isOceanDepthFamily("seasalt")).toBe(true);
    expect(isOceanDepthFamily("tmp")).toBe(false);
    const published = new Set(["sst", "thetao02", "thetao50"]);
    expect(familyLevels("seatemp", (id) => published.has(id)).filter((id) => published.has(id))).toEqual([
      "sst",
      "thetao02",
      "thetao50",
    ]);
  });

  it("narrows the ramps and the current ceiling with depth", () => {
    expect(chartRow("thetao")?.range(2)).toEqual([-2, 34]);
    expect(chartRow("thetao")?.range(50)).toEqual([-2, 5]);
    expect(chartRow("so")?.range(50)).toEqual([34, 35.5]);
    expect(chartRow("thetao")?.ticks(50)).toHaveLength(6);
    expect(vectorMaxMagnitude("current", 2)).toBe(2);
    expect(vectorMaxMagnitude("current", 40)).toBe(0.2);
    expect(vectorMaxMagnitude("current", null)).toBe(2);
  });
});

describe("the depth profile", () => {
  it("spaces the depth axis by its square root", () => {
    expect(profileDepthY(0, 4000, 10, 100)).toBe(10);
    expect(profileDepthY(4000, 4000, 10, 100)).toBe(110);
    expect(profileDepthY(1000, 4000, 10, 100)).toBeCloseTo(60, 6);
  });

  it("pads the value range and keeps a flat profile drawable", () => {
    const [low, high] = profileValueRange([2, 12]);
    expect(low).toBeLessThan(2);
    expect(high).toBeGreaterThan(12);
    expect(profileValueRange([5, 5])[1]).toBeGreaterThan(profileValueRange([5, 5])[0]);
  });

  it("summarises the levels read", () => {
    expect(profileStats([1, 2, 6])).toEqual({ mean: 3, min: 1, max: 6 });
    expect(profileStats([])).toBeNull();
  });
});

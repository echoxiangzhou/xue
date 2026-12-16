import type { BundleParameter } from "./bundlemetadata";
import { REGISTRY } from "./registry";

export type OceanDepthFamily = "seatemp" | "seasalt" | "seacur";

export type OceanDepthChart = "thetao" | "so" | "current";

interface OceanDepthKind {
  family: OceanDepthFamily;
  chart: OceanDepthChart;
  surface: "sst" | "sss" | "current";
  prefix: "thetao" | "so" | "cur";
  component: "thetao" | "so" | "uo";
}

export const OCEAN_DEPTH_KINDS: Readonly<Record<OceanDepthFamily, OceanDepthKind>> = {
  seatemp: { family: "seatemp", chart: "thetao", surface: "sst", prefix: "thetao", component: "thetao" },
  seasalt: { family: "seasalt", chart: "so", surface: "sss", prefix: "so", component: "so" },
  seacur: { family: "seacur", chart: "current", surface: "current", prefix: "cur", component: "uo" },
};

export const OCEAN_DEPTH_FAMILIES: readonly OceanDepthFamily[] = ["seatemp", "seasalt", "seacur"];

export function isOceanDepthFamily(family: string | null): family is OceanDepthFamily {
  return family !== null && (OCEAN_DEPTH_FAMILIES as readonly string[]).includes(family);
}

const DEPTH_SURFACE = 160;

type RegistryVariables = Record<string, { parameter?: BundleParameter }>;

function registryVariables(): RegistryVariables {
  return REGISTRY.variables as unknown as RegistryVariables;
}

function pad(index: number): string {
  return String(index).padStart(2, "0");
}

function componentParameter(kind: OceanDepthKind, index: number): BundleParameter | null {
  return registryVariables()[`${kind.component}${pad(index)}`]?.parameter ?? null;
}

function surfaceMetres(parameter: BundleParameter): number | null {
  const scaled = parameter.scaledValueOfFirstFixedSurface;
  const factor = parameter.scaleFactorOfFirstFixedSurface;
  if (scaled === null || scaled === undefined || factor === null || factor === undefined) return null;
  return scaled / 10 ** factor;
}

const indicesCache = new Map<OceanDepthFamily, readonly number[]>();

export function oceanDepthIndices(family: OceanDepthFamily): readonly number[] {
  const cached = indicesCache.get(family);
  if (cached) return cached;
  const kind = OCEAN_DEPTH_KINDS[family];
  const indices = [1];
  for (let index = 2; componentParameter(kind, index) !== null; index += 1) indices.push(index);
  indicesCache.set(family, indices);
  return indices;
}

export function oceanDepthBundleId(family: OceanDepthFamily, index: number): string {
  const kind = OCEAN_DEPTH_KINDS[family];
  return index === 1 ? kind.surface : `${kind.prefix}${pad(index)}`;
}

export function oceanDepthMetres(family: OceanDepthFamily, index: number): number {
  if (index === 1) return 0;
  const parameter = componentParameter(OCEAN_DEPTH_KINDS[family], index);
  return (parameter && surfaceMetres(parameter)) ?? 0;
}

export function oceanDepthOfBundle(id: string): { family: OceanDepthFamily; index: number } | null {
  for (const family of OCEAN_DEPTH_FAMILIES) {
    const kind = OCEAN_DEPTH_KINDS[family];
    if (id === kind.surface) return { family, index: 1 };
    const suffix = id.slice(kind.prefix.length);
    if (!id.startsWith(kind.prefix) || suffix.length !== 2 || !/^\d\d$/.test(suffix)) continue;
    const index = Number(suffix);
    if (oceanDepthIndices(family).includes(index) && index > 1) return { family, index };
  }
  return null;
}

function sameQuantity(parameter: BundleParameter, other: BundleParameter): boolean {
  return (
    parameter.discipline === other.discipline &&
    parameter.parameterCategory === other.parameterCategory &&
    parameter.parameterNumber === other.parameterNumber &&
    parameter.typeOfFirstFixedSurface === other.typeOfFirstFixedSurface
  );
}

export function oceanDepthIndexForParameter(parameter: BundleParameter, family: OceanDepthFamily): number | null {
  if (parameter.typeOfFirstFixedSurface !== DEPTH_SURFACE) return null;
  const metres = surfaceMetres(parameter);
  if (metres === null) return null;
  const kind = OCEAN_DEPTH_KINDS[family];
  for (const index of oceanDepthIndices(family)) {
    if (index === 1) continue;
    const registered = componentParameter(kind, index);
    if (registered && sameQuantity(parameter, registered) && surfaceMetres(registered) === metres) return index;
  }
  return null;
}

export function formatOceanDepth(metres: number): string {
  if (metres === 0) return "0";
  return metres < 10 ? metres.toFixed(1) : String(Math.round(metres));
}

export function oceanTemperatureDomain(metres: number): readonly [number, number] {
  if (metres <= 50) return [-2, 34];
  if (metres <= 200) return [-2, 30];
  if (metres <= 500) return [-2, 22];
  if (metres <= 1000) return [-2, 14];
  if (metres <= 2000) return [-2, 8];
  return [-2, 5];
}

export function oceanSalinityDomain(metres: number): readonly [number, number] {
  if (metres <= 200) return [30, 40];
  if (metres <= 1000) return [33, 37];
  return [34, 35.5];
}

export function oceanCurrentCeiling(metres: number): number {
  if (metres <= 200) return 2;
  if (metres <= 1000) return 0.5;
  return 0.2;
}

export const OCEAN_DEPTH_BUNDLE_IDS: readonly string[] = OCEAN_DEPTH_FAMILIES.flatMap((family) =>
  oceanDepthIndices(family)
    .filter((index) => index > 1)
    .map((index) => oceanDepthBundleId(family, index)),
);

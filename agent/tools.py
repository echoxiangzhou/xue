"""Direct local Zarr v3 & real-time observation tools for xue-agent.

Reads published data straight from ``DATA_DIR`` (default ``/data/published``)
so every number returned to the LLM comes from real decoded model/observation
grids rather than hallucination.
"""

from __future__ import annotations

import json
import math
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import zarr

DATA_DIR = Path(os.environ.get("XUE_DATA_DIR", "/data/published"))

# Map user-friendly source id -> pointer filename
GRID_POINTERS: dict[str, str] = {
    "gfs": "latest.json",
    "sflux": "latest-sflux.json",
    "ecmwf": "latest-ecmwf.json",
    "ifs": "latest-ifs.json",
    "aifs": "latest-aifs.json",
    "cmageps": "latest-cmageps.json",
    "gsm": "latest-gsm.json",
    "cfs": "latest-cfs.json",
    "gefsaero": "latest-gefsaero.json",
    "cmadust": "latest-cmadust.json",
    "hrrr": "latest-hrrr.json",
    "mrms": "latest-mrms.json",
    "cmemsphy": "latest-cmemsphy.json",
    "cmemswav": "latest-cmemswav.json",
    "wenhai": "latest-wenhai.json",
}

POINT_POINTERS: dict[str, str] = {
    "airport": "latest-airport.json",
    "synop": "latest-synop.json",
    "tc": "latest-tc.json",
    "fire": "latest-fire.json",
    "aq": "latest-aq.json",
    "alerts": "latest-alerts.json",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_manifest(source: str) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    source = source.lower().strip()
    ptr_name = GRID_POINTERS.get(source)
    if not ptr_name:
        raise ValueError(f"Unknown gridded source '{source}'. Available: {', '.join(sorted(GRID_POINTERS))}")
    ptr_path = DATA_DIR / ptr_name
    if not ptr_path.exists():
        raise FileNotFoundError(f"Live pointer not found for '{source}' ({ptr_name})")
    ptr = _read_json(ptr_path)
    manifest_rel = ptr.get("manifestPath") or (ptr.get("manifest") or {}).get("path")
    if not manifest_rel:
        raise ValueError(f"Pointer {ptr_name} has no manifestPath")
    manifest_path = DATA_DIR / manifest_rel
    manifest = _read_json(manifest_path)
    return ptr, manifest_path.parent, manifest


def _find_bundle(manifest: dict[str, Any], variable: str) -> dict[str, Any]:
    target = variable.lower().strip()
    aliases = {
        "oceansst": "sst",
        "thetao": "sst",
        "ssh": "zos",
        "salinity": "sss",
        "so": "sss",
        "mlotst": "mld",
        "currents": "current",
        "waves": "wave",
        "wind": "wind10m",
        "temp": "tmp2m",
        "precip": "prate",
    }
    target = aliases.get(target, target)
    bundles = manifest.get("bundles") or {}
    if isinstance(bundles, dict):
        if target in bundles:
            entry = dict(bundles[target])
            entry.setdefault("id", target)
            return entry
        avail = sorted(bundles.keys())
    else:
        for b in bundles:
            if b.get("variable") == target or b.get("id") == target:
                return b
        avail = [b.get("variable") or b.get("id") for b in bundles]
    raise ValueError(f"Variable '{variable}' not found in {manifest.get('model')}. Available: {', '.join(avail)}")


def _open_zarr_group(run_dir: Path, bundle: dict[str, Any]) -> tuple[zarr.Group, dict[str, Any]]:
    zarr_info = bundle.get("zarr") or {}
    rel_path = zarr_info.get("path") or "bundles.zarr"
    store_path = Path(rel_path)
    if not store_path.is_absolute():
        store_path = run_dir / rel_path
    if not store_path.exists():
        # Fall back to run_dir/bundles.zarr if path was prefixed
        alt = run_dir / Path(rel_path).name
        if alt.exists():
            store_path = alt
    group = zarr.open_group(str(store_path), mode="r")
    meta = dict(group.attrs)
    return group, meta


def _decode_codes(codes: np.ndarray, quant: dict[str, Any], var_id: str) -> np.ndarray:
    """Decode quantized uint8/uint16 codes into physical float64 with NaN for nodata/land."""
    nodata = quant.get("nodataCode", 255)
    max_code = quant.get("maximumCode", 254)
    qtype = quant.get("type", "linear")
    arr = codes.astype(np.float64)
    mask = (codes == nodata) | (codes > max_code)

    if qtype == "linear":
        offset = float(quant.get("offset", 0.0))
        scale = float(quant.get("scale", 1.0))
        vals = offset + arr * scale
        # Ocean scalar land sentinel is at code 0 (bottom of codebook)
        if var_id in ("sst", "zos", "sss", "mld"):
            mask = mask | (codes == 0)
    else:
        # Logarithmic (log1p) codebook
        trace = float(quant.get("trace", 0.01))
        scale = float(quant.get("scale", 0.05))
        maximum = float(quant.get("maximum", 128.0))
        overflow = quant.get("overflowCode", 254)
        lo = math.log1p(trace / scale)
        hi = math.log1p(maximum / scale)
        span = max(1, max_code - 1)
        vals = np.zeros_like(arr)
        pos = (codes > 0) & (codes <= max_code)
        unit = (arr[pos] - 1.0) / span
        vals[pos] = scale * np.expm1(lo + unit * (hi - lo))
        vals[codes == overflow] = maximum

    vals[mask] = np.nan
    return vals


def _bundle_var_meta(
    group: zarr.Group, bundle_id: str, manifest: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read xue metadata (grid, time, variables) from zarr group attrs."""
    # Consolidated Xue Zarr v3 store (xue_profile 2): per-bundle metadata in xue_bundles[bundle_id]
    xue_bundles = group.attrs.get("xue_bundles")
    if isinstance(xue_bundles, dict) and bundle_id in xue_bundles:
        bmeta = xue_bundles[bundle_id]
        if isinstance(bmeta, dict) and "variables" in bmeta:
            return bmeta, bmeta["variables"]
    # Legacy single-bundle store: group.attrs["xue"]
    xue = group.attrs.get("xue")
    if not xue and bundle_id in group:
        sub = group[bundle_id]
        xue = sub.attrs.get("xue")
    if isinstance(xue, dict) and "variables" in xue:
        return xue, xue["variables"]
    raise ValueError(f"Could not locate xue variable metadata for bundle '{bundle_id}'")


def _get_array(group: zarr.Group, bundle_id: str, var_id: str) -> zarr.Array:
    if var_id in group:
        return group[var_id]
    if bundle_id in group and var_id in group[bundle_id]:
        return group[bundle_id][var_id]
    raise KeyError(f"Array '{var_id}' not found in Zarr store for bundle '{bundle_id}'")


def _frame_times(meta: dict[str, Any], manifest: dict[str, Any], n_frames: int) -> list[str]:
    run_str = meta.get("runTime") or manifest.get("runTime") or "1970-01-01T00:00:00Z"
    run_dt = datetime.fromisoformat(run_str.replace("Z", "+00:00")).astimezone(UTC)
    tmeta = meta.get("time") or manifest.get("time") or {}
    unit_s = int(tmeta.get("unitSeconds", 3600))
    first_off = int(tmeta.get("firstFrameOffset", 0))
    step = int(tmeta.get("frameStep", 1))
    offsets = tmeta.get("frameOffsets")
    result = []
    for i in range(n_frames):
        off = int(offsets[i]) if offsets and i < len(offsets) else first_off + i * step
        dt = run_dt + timedelta(seconds=off * unit_s)
        result.append(dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    return result


def _grid_coords(meta: dict[str, Any], manifest: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    grid = meta.get("grid") or manifest.get("grid") or {}
    w = int(grid["width"])
    h = int(grid["height"])
    lon0 = float(grid["firstLongitude"])
    lat0 = float(grid["firstLatitude"])
    dlon = float(grid["longitudeStep"])
    dlat = float(grid["latitudeStep"])
    lons = lon0 + np.arange(w, dtype=np.float64) * dlon
    lats = lat0 + np.arange(h, dtype=np.float64) * dlat
    return lats, lons


def _normalize_lon_for_grid(lon: float, lons: np.ndarray) -> float:
    if lons.min() >= 0.0 and lon < 0.0:
        return lon + 360.0
    if lons.min() < 0.0 and lon >= 180.0:
        return lon - 360.0
    return lon


def list_sources() -> dict[str, Any]:
    """List all currently published live gridded models and point observation products."""
    gridded = []
    for src_id, ptr_name in GRID_POINTERS.items():
        p = DATA_DIR / ptr_name
        if not p.exists():
            continue
        try:
            ptr = _read_json(p)
            mpath = DATA_DIR / ptr["manifestPath"]
            m = _read_json(mpath) if mpath.exists() else {}
            bundles = m.get("bundles") or {}
            var_list = sorted(bundles.keys()) if isinstance(bundles, dict) else [b.get("variable") for b in bundles]
            tmeta = m.get("time") or {}
            gridded.append(
                {
                    "source": src_id,
                    "model": ptr.get("model"),
                    "run": ptr.get("run"),
                    "runTime": ptr.get("runTime"),
                    "frameCount": tmeta.get("frameCount"),
                    "frameStepHours": tmeta.get("frameStep"),
                    "variables": var_list,
                }
            )
        except Exception as exc:
            gridded.append({"source": src_id, "error": str(exc)})

    points = []
    for pid, ptr_name in POINT_POINTERS.items():
        p = DATA_DIR / ptr_name
        if not p.exists():
            continue
        try:
            ptr = _read_json(p)
            points.append(
                {
                    "product": pid,
                    "updated": ptr.get("round") or ptr.get("issue") or ptr.get("updatedAt") or ptr.get("runTime"),
                }
            )
        except Exception as exc:
            points.append({"product": pid, "error": str(exc)})

    return {
        "serverTimeUtc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "griddedCount": len(gridded),
        "gridded": gridded,
        "pointProducts": points,
    }


def query_point_timeseries(
    source: str,
    variable: str,
    lat: float,
    lon: float,
    max_frames: int = 24,
) -> dict[str, Any]:
    """Sample a single point's forecast time series from a gridded Zarr v3 model."""
    ptr, run_dir, manifest = _load_manifest(source)
    bundle = _find_bundle(manifest, variable)
    bundle_id = bundle.get("id") or bundle.get("variable") or variable
    group, _ = _open_zarr_group(run_dir, bundle)
    xue_meta, vars_meta = _bundle_var_meta(group, bundle_id, manifest)
    lats, lons = _grid_coords(xue_meta, manifest)

    qlon = _normalize_lon_for_grid(float(lon), lons)
    if lat < min(lats[0], lats[-1]) - 0.5 or lat > max(lats[0], lats[-1]) + 0.5:
        raise ValueError(
            f"Latitude {lat} outside {source} domain [{min(lats[0], lats[-1]):.2f}, {max(lats[0], lats[-1]):.2f}]"
        )

    iy = int(np.argmin(np.abs(lats - lat)))
    ix = int(np.argmin(np.abs(lons - qlon)))
    actual_lat = round(float(lats[iy]), 4)
    actual_lon = round(float(lons[ix]), 4)

    is_vector = len(vars_meta) == 2
    if is_vector:
        u_meta, v_meta = vars_meta[0], vars_meta[1]
        u_arr = _get_array(group, bundle_id, u_meta["id"])
        v_arr = _get_array(group, bundle_id, v_meta["id"])
        n_frames = int(u_arr.shape[0])
        times = _frame_times(xue_meta, manifest, n_frames)
        step = max(1, math.ceil(n_frames / max(1, max_frames)))
        indices = list(range(0, n_frames, step))
        u_codes = np.asarray(u_arr[indices, iy, ix])
        v_codes = np.asarray(v_arr[indices, iy, ix])
        u_vals = _decode_codes(u_codes, u_meta["quantization"], u_meta["id"])
        v_vals = _decode_codes(v_codes, v_meta["quantization"], v_meta["id"])
        spd = np.hypot(u_vals, v_vals)
        # Direction toward (for currents) / standard meteorological angle
        ang = (np.degrees(np.arctan2(u_vals, v_vals)) + 360.0) % 360.0
        series = []
        valid_spd = []
        for k, idx in enumerate(indices):
            s = None if not np.isfinite(spd[k]) else round(float(spd[k]), 3)
            d = None if not np.isfinite(ang[k]) else round(float(ang[k]), 1)
            if s is not None:
                valid_spd.append(s)
            series.append(
                {
                    "frame": idx,
                    "validTime": times[idx],
                    "magnitude": s,
                    "directionDeg": d,
                    "u": None if not np.isfinite(u_vals[k]) else round(float(u_vals[k]), 3),
                    "v": None if not np.isfinite(v_vals[k]) else round(float(v_vals[k]), 3),
                }
            )
        return {
            "source": source,
            "model": ptr.get("model"),
            "runTime": ptr.get("runTime"),
            "variable": bundle_id,
            "kind": "vector",
            "unit": u_meta.get("unit", ""),
            "gridPoint": {"lat": actual_lat, "lon": actual_lon},
            "summary": {
                "min": min(valid_spd) if valid_spd else None,
                "max": max(valid_spd) if valid_spd else None,
                "mean": round(sum(valid_spd) / len(valid_spd), 3) if valid_spd else None,
            },
            "series": series,
        }
    else:
        v_meta = vars_meta[0]
        arr = _get_array(group, bundle_id, v_meta["id"])
        n_frames = int(arr.shape[0])
        times = _frame_times(xue_meta, manifest, n_frames)
        step = max(1, math.ceil(n_frames / max(1, max_frames)))
        indices = list(range(0, n_frames, step))
        codes = np.asarray(arr[indices, iy, ix])
        vals = _decode_codes(codes, v_meta["quantization"], v_meta["id"])
        series = []
        valid = []
        for k, idx in enumerate(indices):
            v = None if not np.isfinite(vals[k]) else round(float(vals[k]), 3)
            if v is not None:
                valid.append(v)
            series.append({"frame": idx, "validTime": times[idx], "value": v})
        return {
            "source": source,
            "model": ptr.get("model"),
            "runTime": ptr.get("runTime"),
            "variable": bundle_id,
            "kind": "scalar",
            "unit": v_meta.get("unit", ""),
            "gridPoint": {"lat": actual_lat, "lon": actual_lon},
            "summary": {
                "min": min(valid) if valid else None,
                "max": max(valid) if valid else None,
                "mean": round(sum(valid) / len(valid), 3) if valid else None,
            },
            "series": series,
        }


def _slice_plane(
    source: str,
    variable: str,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    frame_index: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    ptr, run_dir, manifest = _load_manifest(source)
    bundle = _find_bundle(manifest, variable)
    bundle_id = bundle.get("id") or bundle.get("variable") or variable
    group, _ = _open_zarr_group(run_dir, bundle)
    xue_meta, vars_meta = _bundle_var_meta(group, bundle_id, manifest)
    lats, lons = _grid_coords(xue_meta, manifest)

    lo_lat, hi_lat = min(lat_min, lat_max), max(lat_min, lat_max)
    lo_lon = _normalize_lon_for_grid(min(lon_min, lon_max), lons)
    hi_lon = _normalize_lon_for_grid(max(lon_min, lon_max), lons)
    if lo_lon > hi_lon:
        lo_lon, hi_lon = hi_lon, lo_lon

    y_idx = np.where((lats >= lo_lat) & (lats <= hi_lat))[0]
    x_idx = np.where((lons >= lo_lon) & (lons <= hi_lon))[0]
    if y_idx.size == 0 or x_idx.size == 0:
        raise ValueError(f"Bounding box [{lo_lat},{hi_lat}] x [{lo_lon},{hi_lon}] has no grid cells in {source}")
    y0, y1 = int(y_idx[0]), int(y_idx[-1]) + 1
    x0, x1 = int(x_idx[0]), int(x_idx[-1]) + 1

    is_vector = len(vars_meta) == 2
    ref_arr = _get_array(group, bundle_id, vars_meta[0]["id"])
    n_frames = int(ref_arr.shape[0])
    fidx = max(0, min(frame_index, n_frames - 1))
    times = _frame_times(xue_meta, manifest, n_frames)

    if is_vector:
        u_meta, v_meta = vars_meta[0], vars_meta[1]
        u = _decode_codes(
            np.asarray(_get_array(group, bundle_id, u_meta["id"])[fidx, y0:y1, x0:x1]),
            u_meta["quantization"],
            u_meta["id"],
        )
        v = _decode_codes(
            np.asarray(_get_array(group, bundle_id, v_meta["id"])[fidx, y0:y1, x0:x1]),
            v_meta["quantization"],
            v_meta["id"],
        )
        field = np.hypot(u, v)
        if bundle_id in ("current", "wave", "windwave", "swell"):
            field[field == 0.0] = np.nan
        unit = u_meta.get("unit", "")
    else:
        v_meta = vars_meta[0]
        field = _decode_codes(np.asarray(ref_arr[fidx, y0:y1, x0:x1]), v_meta["quantization"], v_meta["id"])
        unit = v_meta.get("unit", "")

    info = {
        "source": source,
        "model": ptr.get("model"),
        "runTime": ptr.get("runTime"),
        "variable": bundle_id,
        "unit": unit,
        "frameIndex": fidx,
        "frameCount": n_frames,
        "validTime": times[fidx],
    }
    return field, lats[y0:y1], lons[x0:x1], info


def query_region_stats(
    source: str,
    variable: str,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    frame_index: int = 0,
) -> dict[str, Any]:
    """Compute min, max (with coordinates), mean, and p90 over a geographic bounding box."""
    field, sub_lats, sub_lons, info = _slice_plane(source, variable, lat_min, lat_max, lon_min, lon_max, frame_index)
    valid = np.isfinite(field)
    valid_count = int(valid.sum())
    if valid_count == 0:
        return {**info, "validCells": 0, "message": "No valid ocean/data cells in this bounding box."}

    vals = field[valid]
    flat_max = int(np.nanargmax(field))
    max_y, max_x = divmod(flat_max, field.shape[1])
    flat_min = int(np.nanargmin(field))
    min_y, min_x = divmod(flat_min, field.shape[1])

    return {
        **info,
        "bbox": [lat_min, lat_max, lon_min, lon_max],
        "validCells": valid_count,
        "totalCells": int(field.size),
        "min": round(float(vals.min()), 3),
        "minLocation": {"lat": round(float(sub_lats[min_y]), 3), "lon": round(float(sub_lons[min_x]), 3)},
        "max": round(float(vals.max()), 3),
        "maxLocation": {"lat": round(float(sub_lats[max_y]), 3), "lon": round(float(sub_lons[max_x]), 3)},
        "mean": round(float(vals.mean()), 3),
        "p90": round(float(np.percentile(vals, 90)), 3),
    }


def compare_models(
    source_a: str,
    source_b: str,
    variable: str,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    frame_index_a: int = 0,
    frame_index_b: int = 0,
) -> dict[str, Any]:
    """Compare two models over a region (e.g. wenhai vs cmemsphy, or gfs vs ecmwf)."""
    fa, lats_a, lons_a, info_a = _slice_plane(source_a, variable, lat_min, lat_max, lon_min, lon_max, frame_index_a)
    fb, lats_b, lons_b, info_b = _slice_plane(source_b, variable, lat_min, lat_max, lon_min, lon_max, frame_index_b)

    # Align shapes via nearest-neighbor sampling when grids differ
    if fa.shape != fb.shape:
        yi = np.clip(
            np.searchsorted(
                lats_b if lats_b[0] < lats_b[-1] else -lats_b, lats_a if lats_b[0] < lats_b[-1] else -lats_a
            ),
            0,
            fb.shape[0] - 1,
        )
        xi = np.clip(np.searchsorted(lons_b, lons_a), 0, fb.shape[1] - 1)
        fb_aligned = fb[np.ix_(yi, xi)]
    else:
        fb_aligned = fb

    both = np.isfinite(fa) & np.isfinite(fb_aligned)
    n = int(both.sum())
    if n == 0:
        return {"sourceA": info_a, "sourceB": info_b, "overlapCells": 0, "message": "No overlapping valid cells."}

    diff = fa[both] - fb_aligned[both]
    return {
        "sourceA": info_a,
        "sourceB": info_b,
        "bbox": [lat_min, lat_max, lon_min, lon_max],
        "overlapCells": n,
        "meanA": round(float(fa[both].mean()), 3),
        "meanB": round(float(fb_aligned[both].mean()), 3),
        "maxA": round(float(fa[both].max()), 3),
        "maxB": round(float(fb_aligned[both].max()), 3),
        "biasAminusB": round(float(diff.mean()), 3),
        "mae": round(float(np.abs(diff).mean()), 3),
        "rmse": round(float(np.sqrt(np.mean(diff**2))), 3),
        "maxAbsDiff": round(float(np.abs(diff).max()), 3),
    }


def assess_operation_window(
    lat: float,
    lon: float,
    max_wave_m: float | None = 2.5,
    max_wind_ms: float | None = 15.0,
    max_current_ms: float | None = None,
) -> dict[str, Any]:
    """Evaluate offshore/maritime operational safety windows at (lat, lon) across wave, wind, and current models."""
    checks: dict[str, Any] = {}
    if max_wave_m is not None:
        try:
            res = query_point_timeseries("cmemswav", "wave", lat, lon, max_frames=25)
            exceed = [p for p in res["series"] if p.get("magnitude") is not None and p["magnitude"] > max_wave_m]
            checks["wave_cmemswav"] = {
                "threshold_m": max_wave_m,
                "max_m": res["summary"]["max"],
                "passRatio": round(1.0 - len(exceed) / max(1, len(res["series"])), 2),
                "exceedCount": len(exceed),
                "firstExceed": exceed[0]["validTime"] if exceed else None,
            }
        except Exception as exc:
            checks["wave_cmemswav"] = {"error": str(exc)}

    if max_wind_ms is not None:
        try:
            res = query_point_timeseries("gfs", "wind10m", lat, lon, max_frames=25)
            exceed = [p for p in res["series"] if p.get("magnitude") is not None and p["magnitude"] > max_wind_ms]
            checks["wind10m_gfs"] = {
                "threshold_ms": max_wind_ms,
                "max_ms": res["summary"]["max"],
                "passRatio": round(1.0 - len(exceed) / max(1, len(res["series"])), 2),
                "exceedCount": len(exceed),
                "firstExceed": exceed[0]["validTime"] if exceed else None,
            }
        except Exception as exc:
            checks["wind10m_gfs"] = {"error": str(exc)}

    if max_current_ms is not None:
        try:
            res = query_point_timeseries("cmemsphy", "current", lat, lon, max_frames=25)
            exceed = [p for p in res["series"] if p.get("magnitude") is not None and p["magnitude"] > max_current_ms]
            checks["current_cmemsphy"] = {
                "threshold_ms": max_current_ms,
                "max_ms": res["summary"]["max"],
                "passRatio": round(1.0 - len(exceed) / max(1, len(res["series"])), 2),
                "exceedCount": len(exceed),
                "firstExceed": exceed[0]["validTime"] if exceed else None,
            }
        except Exception as exc:
            checks["current_cmemsphy"] = {"error": str(exc)}

    return {"location": {"lat": lat, "lon": lon}, "checks": checks}


def query_realtime_obs(
    product: str,
    lat: float | None = None,
    lon: float | None = None,
    radius_deg: float = 5.0,
    limit: int = 10,
) -> dict[str, Any]:
    """Query live tropical cyclones, weather alerts, airports, or surface stations."""
    prod = product.lower().strip()
    ptr_name = POINT_POINTERS.get(prod)
    if not ptr_name:
        raise ValueError(f"Unknown product '{product}'. Available: {', '.join(sorted(POINT_POINTERS))}")
    ptr_path = DATA_DIR / ptr_name
    if not ptr_path.exists():
        return {"product": prod, "items": [], "message": "No published data yet."}
    ptr = _read_json(ptr_path)
    idx_rel = ptr.get("indexPath") or ptr.get("path") or ptr.get("manifestPath")
    if not idx_rel:
        return {"product": prod, "pointer": ptr}
    idx_path = DATA_DIR / idx_rel
    if not idx_path.exists():
        return {"product": prod, "pointer": ptr, "message": f"Index file missing: {idx_rel}"}
    data = _read_json(idx_path)

    # Normalize list extraction across tc / alerts / airport / synop / fire / aq
    items = (
        data.get("storms")
        or data.get("alerts")
        or data.get("features")
        or data.get("stations")
        or data.get("airports")
        or data.get("items")
        or []
    )
    if lat is not None and lon is not None and isinstance(items, list):
        filtered = []
        for it in items:
            ilat = it.get("lat") or it.get("latitude")
            ilon = it.get("lon") or it.get("longitude")
            if ilat is None and isinstance(it.get("geometry"), dict):
                coords = it["geometry"].get("coordinates")
                if isinstance(coords, list) and len(coords) >= 2 and isinstance(coords[0], (int, float)):
                    ilon, ilat = coords[0], coords[1]
            if ilat is not None and ilon is not None:
                if abs(float(ilat) - lat) <= radius_deg and abs(float(ilon) - lon) <= radius_deg:
                    filtered.append(it)
        items = filtered

    return {
        "product": prod,
        "updated": ptr.get("round") or ptr.get("issue") or ptr.get("updatedAt"),
        "totalMatched": len(items) if isinstance(items, list) else 0,
        "items": items[:limit] if isinstance(items, list) else items,
    }


# OpenAI-compatible Tool Definitions for Qwen4-35B Function Calling
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_sources",
            "description": "List all live weather and ocean models currently published on this server (run times, forecast length, available variables) plus real-time observation products.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_point_timeseries",
            "description": "Query the real forecast time series at a specific latitude/longitude from any gridded model (e.g. cmemsphy, cmemswav, wenhai, gfs, ecmwf, ifs, aifs, hrrr).",
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "Model id, e.g. cmemsphy, cmemswav, wenhai, gfs, ecmwf, ifs, aifs",
                    },
                    "variable": {
                        "type": "string",
                        "description": "Variable id, e.g. sst, current, zos, sss, mld, wave, windwave, swell, perpw, tmp2m, wind10m, prate, prmsl",
                    },
                    "lat": {"type": "number", "description": "Latitude in degrees (-80 to 90)"},
                    "lon": {"type": "number", "description": "Longitude in degrees (-180 to 180)"},
                    "max_frames": {"type": "integer", "description": "Max frames to return (default 24)"},
                },
                "required": ["source", "variable", "lat", "lon"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_region_stats",
            "description": "Compute regional statistics (min, max with exact coordinates, mean, 90th percentile) over a geographic bounding box at a given forecast frame.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "variable": {"type": "string"},
                    "lat_min": {"type": "number"},
                    "lat_max": {"type": "number"},
                    "lon_min": {"type": "number"},
                    "lon_max": {"type": "number"},
                    "frame_index": {
                        "type": "integer",
                        "description": "0-based forecast frame index (0 = analysis/initial time)",
                    },
                },
                "required": ["source", "variable", "lat_min", "lat_max", "lon_min", "lon_max"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_models",
            "description": "Quantitatively compare two models over a region (bias, MAE, RMSE, peak difference), e.g. wenhai vs cmemsphy on sst/current/zos/sss, or gfs vs ecmwf on tmp2m/wind10m.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source_a": {"type": "string"},
                    "source_b": {"type": "string"},
                    "variable": {"type": "string"},
                    "lat_min": {"type": "number"},
                    "lat_max": {"type": "number"},
                    "lon_min": {"type": "number"},
                    "lon_max": {"type": "number"},
                    "frame_index_a": {"type": "integer"},
                    "frame_index_b": {"type": "integer"},
                },
                "required": ["source_a", "source_b", "variable", "lat_min", "lat_max", "lon_min", "lon_max"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "assess_operation_window",
            "description": "Assess offshore/maritime operational safety windows at a point against wave height (m), 10m wind (m/s), and ocean current (m/s) thresholds.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lat": {"type": "number"},
                    "lon": {"type": "number"},
                    "max_wave_m": {
                        "type": "number",
                        "description": "Max safe significant wave height in meters (default 2.5)",
                    },
                    "max_wind_ms": {"type": "number", "description": "Max safe 10m wind speed in m/s (default 15.0)"},
                    "max_current_ms": {
                        "type": "number",
                        "description": "Optional max safe surface current speed in m/s",
                    },
                },
                "required": ["lat", "lon"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_realtime_obs",
            "description": "Query live real-time observation products: tc (tropical cyclones), alerts (weather warnings), airport (METAR/TAF), synop (surface stations), fire, aq.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {"type": "string", "enum": ["tc", "alerts", "airport", "synop", "fire", "aq"]},
                    "lat": {"type": "number"},
                    "lon": {"type": "number"},
                    "radius_deg": {"type": "number"},
                    "limit": {"type": "integer"},
                },
                "required": ["product"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "map_control",
            "description": "Control the live web map in the user's browser: switch dataset/model, switch variable layer, jump to a forecast frame index, fly to a coordinate/zoom, and optionally drop a probe pin.",
            "parameters": {
                "type": "object",
                "properties": {
                    "model": {
                        "type": "string",
                        "description": "Dataset id to switch to, e.g. cmemsphy, cmemswav, wenhai, gfs, ecmwf, ifs, aifs",
                    },
                    "variable": {
                        "type": "string",
                        "description": "Bundle id to activate, e.g. sst, current, zos, sss, mld, wave, windwave, swell, perpw, tmp2m, prate, wind10m",
                    },
                    "frame_index": {"type": "integer", "description": "0-based timeline frame index to jump to"},
                    "lat": {"type": "number", "description": "Target latitude to fly to"},
                    "lon": {"type": "number", "description": "Target longitude to fly to"},
                    "zoom": {
                        "type": "number",
                        "description": "Target map zoom level (e.g. 4.5 for regional sea, 6 for coastal)",
                    },
                    "drop_probe": {
                        "type": "boolean",
                        "description": "If true and lat/lon are provided, drop a probe pin at (lat, lon)",
                    },
                    "label": {"type": "string", "description": "Short Chinese/English label describing this map view"},
                },
                "required": [],
            },
        },
    },
]

TOOL_HANDLERS = {
    "list_sources": list_sources,
    "query_point_timeseries": query_point_timeseries,
    "query_region_stats": query_region_stats,
    "compare_models": compare_models,
    "assess_operation_window": assess_operation_window,
    "query_realtime_obs": query_realtime_obs,
}

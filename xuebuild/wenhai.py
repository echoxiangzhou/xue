"""WenHai E2E (问海端到端全球海洋大模型) 1/12° daily ocean forecast fetched from
the internal THREDDS Data Server into classic CF NetCDF series files.

Catalog root:
    ``http://22.1.0.70:8080/thredds/catalog/oceandata/Wenhai_e2e/forecast/``

Each forecast cycle lives under ``<YYYY>/<MM>/<YYYYMMDD>/`` with daily files
``WenHai_E2E_<RUN_YYYYMMDD>-<VALID_YYYYMMDD>_R<ISSUE_YYYYMMDD>.nc`` containing
full-depth 3D fields (``thetao``, ``so``, ``uo``, ``vo``) and 2D ``zos`` on the
1/12° global regular grid (4320 x 2041). Only the surface layer is extracted
from each file; the temporary multi-gigabyte NetCDF-4 file is deleted right
after extraction.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
import threading
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from .cmadust import write_series
from .errors import DownloadError
from .model import GfsRun
from .sources import SourceSpec
from .variables import OCEAN_SHALLOW_LIMIT_M, VARIABLES, ocean_depth_level, ocean_depth_m

LOG = logging.getLogger(__name__)

MODEL = "wenhai"
DEFAULT_THREDDS_BASE = "http://22.1.0.70:8080/thredds"
CATALOG_PREFIX = "oceandata/Wenhai_e2e/forecast"

_NS = {
    "c": "http://www.unidata.ucar.edu/namespaces/thredds/InvCatalog/v1.0",
    "x": "http://www.w3.org/1999/xlink",
}
_FILE_RE = re.compile(r"^WenHai_E2E_(\d{8})-(\d{8})_R\d{8}\.nc$")

#: Map Xue variable id -> (hdf5 var name, long_name, units)
VARIABLE_MAP: dict[str, tuple[str, str, str]] = {
    "sst": ("thetao", "Sea surface temperature", "degC"),
    "uo": ("uo", "Eastward sea water velocity", "m/s"),
    "vo": ("vo", "Northward sea water velocity", "m/s"),
    "zos": ("zos", "Sea surface height above geoid", "m"),
    "sss": ("so", "Sea surface salinity", "PSU"),
}

_SCALAR_FLOORS: dict[str, float] = {
    "sst": -2.0,
    "zos": -2.1,
    "sss": 0.5,
}


def _thredds_base() -> str:
    return os.environ.get("XUE_WENHAI_THREDDS_BASE", DEFAULT_THREDDS_BASE).rstrip("/")


def _catalog_files_for_run(run: GfsRun) -> dict[str, str]:
    """Return ``{valid_YYYYMMDD: fileServer_url}`` for ``run`` from THREDDS XML."""
    y = run.time.strftime("%Y")
    m = run.time.strftime("%m")
    ymd = run.time.strftime("%Y%m%d")
    base = _thredds_base()
    cat_url = f"{base}/catalog/{CATALOG_PREFIX}/{y}/{m}/{ymd}/catalog.xml"
    try:
        data = urllib.request.urlopen(cat_url, timeout=20).read()
    except Exception as exc:
        raise DownloadError(f"failed to fetch WenHai THREDDS catalog {cat_url}: {exc}") from exc
    root = ET.fromstring(data)
    files: dict[str, str] = {}
    for ds in root.findall(".//c:dataset", _NS):
        name = ds.attrib.get("name", "")
        url_path = ds.attrib.get("urlPath", "")
        match = _FILE_RE.match(name)
        if not match or not url_path:
            continue
        run_ymd, valid_ymd = match.group(1), match.group(2)
        if run_ymd != ymd:
            continue
        files[valid_ymd] = f"{base}/fileServer/{url_path.lstrip('/')}"
    return files


def run_is_complete(spec: SourceSpec, run: GfsRun, hours: int) -> bool:
    """Check whether THREDDS holds every daily file covering ``run`` through ``hours``."""
    try:
        files = _catalog_files_for_run(run)
    except DownloadError:
        return False
    for h in spec.forecast_hours(hours):
        valid_ymd = (run.time + timedelta(hours=h)).strftime("%Y%m%d")
        if valid_ymd not in files:
            return False
    return True


_DEPTH_UNITS: dict[str, str] = {"thetao": "degC", "so": "PSU", "uo": "m/s", "vo": "m/s"}
_DEEP_SALINITY_FLOOR = 25.1


def _variable_source(var_id: str) -> tuple[str, int | None]:
    if var_id in VARIABLE_MAP:
        h5_name = VARIABLE_MAP[var_id][0]
        return h5_name, None if h5_name == "zos" else 0
    level = ocean_depth_level(var_id)
    if level is None:
        raise DownloadError(f"unknown wenhai variable: {var_id}")
    prefix, index = level
    return prefix, index - 1


def _variable_text(var_id: str) -> tuple[str, str]:
    if var_id in VARIABLE_MAP:
        _, long_name, units = VARIABLE_MAP[var_id]
        return long_name, units
    level = ocean_depth_level(var_id)
    assert level is not None
    return VARIABLES[var_id].label, _DEPTH_UNITS[level[0]]


def _finish_plane(var_id: str, plane: np.ndarray) -> np.ndarray:
    level = ocean_depth_level(var_id)
    prefix = level[0] if level else VARIABLE_MAP[var_id][0]
    if prefix in ("uo", "vo"):
        return np.where(np.isfinite(plane), plane, np.float32(0.0)).astype(np.float32, copy=False)
    if level is None:
        floor = _SCALAR_FLOORS.get(var_id)
    elif prefix == "thetao":
        floor = _SCALAR_FLOORS["sst"]
    else:
        floor = _SCALAR_FLOORS["sss"] if ocean_depth_m(level[1]) <= OCEAN_SHALLOW_LIMIT_M else _DEEP_SALINITY_FLOOR
    if floor is None:
        return plane
    finite = np.isfinite(plane)
    return np.where(finite, np.maximum(plane, np.float32(floor)), np.float32(np.nan)).astype(np.float32, copy=False)


def _download(url: str) -> Path:
    fd, tmp_name = tempfile.mkstemp(prefix="wenhai_", suffix=".nc")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        LOG.info("downloading %s", url)
        with urllib.request.urlopen(url, timeout=300) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


def _grid_of(f: Any) -> tuple[np.ndarray, np.ndarray, bool, int]:
    lat = np.asarray(f["lat"][:], dtype=np.float64)
    lon = np.asarray(f["lon"][:], dtype=np.float64)
    flip_lat = bool(lat.size > 1 and lat[0] > lat[-1])
    if flip_lat:
        lat = lat[::-1].copy()
    roll_lon = 0
    if lon.size > 1 and lon[0] >= 0.0 and lon[-1] > 180.0:
        lon = np.where(lon >= 180.0, lon - 360.0, lon)
        roll_lon = int(np.argmin(lon))
        lon = np.roll(lon, -roll_lon)
    return lat, lon, flip_lat, roll_lon


def _extract_day(
    url: str,
    var_ids: tuple[str, ...],
    sink: Callable[[str, np.ndarray], None],
) -> tuple[np.ndarray, np.ndarray]:
    """Download one WenHai daily NetCDF-4 file, hand every requested plane to
    ``sink`` with latitude ascending and longitude in [-180, 180), and delete
    the temporary file."""
    try:
        import h5py
    except ImportError as exc:
        raise DownloadError("h5py is required to read WenHai NetCDF-4 files") from exc

    by_name: dict[str, list[tuple[str, int | None]]] = {}
    for var_id in var_ids:
        h5_name, depth_index = _variable_source(var_id)
        by_name.setdefault(h5_name, []).append((var_id, depth_index))

    tmp_path = _download(url)
    try:
        with h5py.File(tmp_path, "r") as f:
            lat, lon, flip_lat, roll_lon = _grid_of(f)
            for h5_name, wanted in by_name.items():
                ds = f[h5_name]
                deepest = max((index for _, index in wanted if index is not None), default=None)
                if ds.ndim == 3:
                    if deepest is None:
                        raise DownloadError(f"WenHai {h5_name} has a depth axis")
                    block = np.asarray(ds[: deepest + 1, :, :], dtype=np.float32)
                elif ds.ndim == 2:
                    block = np.asarray(ds[:, :], dtype=np.float32)[np.newaxis]
                else:
                    raise DownloadError(f"unexpected ndim={ds.ndim} for WenHai {h5_name}")
                for var_id, depth_index in wanted:
                    plane = block[0 if depth_index is None else depth_index]
                    if flip_lat:
                        plane = plane[::-1, :]
                    if roll_lon:
                        plane = np.roll(plane, -roll_lon, axis=1)
                    sink(var_id, np.ascontiguousarray(_finish_plane(var_id, plane), dtype=np.float32))
                del block
        return lat, lon
    finally:
        tmp_path.unlink(missing_ok=True)


def fetch_run(
    spec: SourceSpec,
    run: GfsRun,
    hours: int,
    raw_root: Path,
    *,
    force: bool = False,
    input_ids: tuple[str, ...] | None = None,
) -> list[Path]:
    """Fetch requested WenHai variables for ``run`` and write classic CF NetCDF
    series files ``wenhai.<run>.<var>.nc``."""
    selected = tuple(input_ids) if input_ids is not None else spec.input_variable_ids
    run_dir = raw_root / f"{spec.id}.{run.id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[Path] = []
    missing_vars: list[str] = []
    for var_id in selected:
        _variable_source(var_id)
        out_path = run_dir / f"{spec.id}.{run.id}.{var_id}.nc"
        outputs.append(out_path)
        if not out_path.exists() or force:
            missing_vars.append(var_id)

    if not missing_vars:
        return outputs

    axis_hours = list(spec.forecast_hours(hours))
    files = _catalog_files_for_run(run)
    day_urls: list[tuple[int, str]] = []
    for idx, h in enumerate(axis_hours):
        valid_ymd = (run.time + timedelta(hours=h)).strftime("%Y%m%d")
        if valid_ymd not in files:
            raise DownloadError(f"WenHai run {run.id} missing forecast day {valid_ymd} (+{h}h)")
        day_urls.append((idx, files[valid_ymd]))

    var_tuple = tuple(missing_vars)
    n_frames = len(axis_hours)
    stack_dir = run_dir / ".stacks"
    stack_dir.mkdir(exist_ok=True)
    stacks: dict[str, np.memmap] = {}
    grid: dict[str, np.ndarray] = {}
    stacks_lock = threading.Lock()

    def stack_for(var_id: str, shape: tuple[int, ...]) -> np.memmap:
        with stacks_lock:
            if var_id not in stacks:
                stacks[var_id] = np.memmap(
                    stack_dir / f"{var_id}.f32", dtype=np.float32, mode="w+", shape=(n_frames, *shape)
                )
            return stacks[var_id]

    workers = max(1, min(spec.fetch_concurrency, len(day_urls)))
    LOG.info(
        "fetching WenHai run %s (%d daily frames, %d series) with %d workers",
        run.id,
        n_frames,
        len(var_tuple),
        workers,
    )
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _extract_day,
                    url,
                    var_tuple,
                    lambda var_id, plane, idx=idx: stack_for(var_id, plane.shape).__setitem__(idx, plane),
                ): idx
                for idx, url in day_urls
            }
            for future in as_completed(futures):
                lat, lon = future.result()
                if "lat" not in grid:
                    grid["lat"], grid["lon"] = lat, lon

        attributes = {
            "source": "WenHai E2E Global Ocean Forecast",
            "institution": "Laoshan Laboratory / WenHai",
            "forecast_reference_time": run.time.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        for var_id in var_tuple:
            long_name, units = _variable_text(var_id)
            out_path = run_dir / f"{spec.id}.{run.id}.{var_id}.nc"
            write_series(
                out_path,
                var_id,
                run.time,
                axis_hours,
                grid["lat"],
                grid["lon"],
                np.asarray(stacks[var_id]),
                attributes,
                long_name=long_name,
                units=units,
            )
            del stacks[var_id]
            (stack_dir / f"{var_id}.f32").unlink(missing_ok=True)
            LOG.info("wrote %s (%d frames)", out_path, n_frames)
    finally:
        stacks.clear()
        for leftover in stack_dir.glob("*.f32"):
            leftover.unlink(missing_ok=True)
        stack_dir.rmdir()

    return outputs

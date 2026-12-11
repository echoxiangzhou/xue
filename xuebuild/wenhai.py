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
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from .cmadust import write_series
from .errors import DownloadError
from .model import GfsRun
from .sources import SourceSpec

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


def _extract_day_surface(
    url: str,
    var_ids: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Download one WenHai daily NetCDF-4 file to a temp path, extract the
    surface layer of each requested variable with ``h5py``, normalize lat/lon
    orientation to ascending latitude and [-180, 180) longitude, and delete
    the temporary file."""
    try:
        import h5py
    except ImportError as exc:
        raise DownloadError("h5py is required to read WenHai NetCDF-4 files") from exc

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

        with h5py.File(tmp_path, "r") as f:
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

            planes: dict[str, np.ndarray] = {}
            for var_id in var_ids:
                h5_name = VARIABLE_MAP[var_id][0]
                ds = f[h5_name]
                if ds.ndim == 3:
                    plane = np.asarray(ds[0, :, :], dtype=np.float32)
                elif ds.ndim == 2:
                    plane = np.asarray(ds[:, :], dtype=np.float32)
                else:
                    raise DownloadError(f"unexpected ndim={ds.ndim} for WenHai {h5_name}")

                if flip_lat:
                    plane = plane[::-1, :]
                if roll_lon:
                    plane = np.roll(plane, -roll_lon, axis=1)

                if var_id in ("uo", "vo"):
                    plane = np.where(np.isfinite(plane), plane, np.float32(0.0))
                else:
                    floor = _SCALAR_FLOORS.get(var_id)
                    if floor is not None:
                        finite = np.isfinite(plane)
                        plane = np.where(finite, np.maximum(plane, np.float32(floor)), np.float32(np.nan))
                planes[var_id] = np.ascontiguousarray(plane, dtype=np.float32)

        return lat, lon, planes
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
    """Fetch requested WenHai surface variables for ``run`` and write classic
    CF NetCDF series files ``wenhai.<run>.<var>.nc``."""
    selected = tuple(input_ids) if input_ids is not None else spec.input_variable_ids
    run_dir = raw_root / f"{spec.id}.{run.id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[Path] = []
    missing_vars: list[str] = []
    for var_id in selected:
        if var_id not in VARIABLE_MAP:
            raise DownloadError(f"unknown wenhai variable: {var_id}")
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
    lat_ref: np.ndarray | None = None
    lon_ref: np.ndarray | None = None
    stacks: dict[str, np.ndarray] = {}

    workers = max(1, min(spec.fetch_concurrency, len(day_urls)))
    LOG.info(
        "fetching WenHai run %s (%d daily frames, %s) with %d workers",
        run.id,
        n_frames,
        ", ".join(var_tuple),
        workers,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_extract_day_surface, url, var_tuple): idx for idx, url in day_urls}
        for future in as_completed(futures):
            idx = futures[future]
            lat, lon, planes = future.result()
            if lat_ref is None:
                lat_ref = lat
                lon_ref = lon
                for var_id in var_tuple:
                    stacks[var_id] = np.empty((n_frames, lat.size, lon.size), dtype=np.float32)
            for var_id in var_tuple:
                stacks[var_id][idx] = planes[var_id]

    assert lat_ref is not None and lon_ref is not None
    attributes = {
        "source": "WenHai E2E Global Ocean Forecast",
        "institution": "Laoshan Laboratory / WenHai",
        "forecast_reference_time": run.time.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    for var_id in var_tuple:
        _, long_name, units = VARIABLE_MAP[var_id]
        out_path = run_dir / f"{spec.id}.{run.id}.{var_id}.nc"
        write_series(
            out_path,
            var_id,
            run.time,
            axis_hours,
            lat_ref,
            lon_ref,
            stacks[var_id],
            attributes,
            long_name=long_name,
            units=units,
        )
        LOG.info("wrote %s (%d frames)", out_path, n_frames)

    return outputs

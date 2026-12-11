"""Copernicus Marine Service (CMEMS) Global Ocean Physics Analysis and Forecast
(``GLOBAL_ANALYSISFORECAST_PHY_001_024``) fetched into classic CF NetCDF series
files that both Xue encoders read.

Hourly surface fields (``thetao``, ``uo``, ``vo``, ``zos``, ``so``) are read
from ``cmems_mod_glo_phy_anfc_0.083deg_PT1H-m`` on the 1/12° global regular
grid (4320 x 2041, -80° to 90° N, -180° to 179.9167° E). Mixed layer depth
(``mlotst``) is published daily in ``cmems_mod_glo_phy_anfc_0.083deg_P1D-m``
on the same grid and matched to each hourly timestamp by nearest UTC day.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from .cmadust import write_series
from .errors import DownloadError
from .model import GfsRun
from .sources import SourceSpec

LOG = logging.getLogger(__name__)

MODEL = "cmemsphy"
HOURLY_DATASET_ID = "cmems_mod_glo_phy_anfc_0.083deg_PT1H-m"
DAILY_DATASET_ID = "cmems_mod_glo_phy_anfc_0.083deg_P1D-m"

#: Map Xue variable id -> (dataset_id, cmems variable name, long_name, units)
VARIABLE_MAP: dict[str, tuple[str, str, str, str]] = {
    "sst": (HOURLY_DATASET_ID, "thetao", "Sea surface temperature", "degC"),
    "uo": (HOURLY_DATASET_ID, "uo", "Eastward sea water velocity", "m/s"),
    "vo": (HOURLY_DATASET_ID, "vo", "Northward sea water velocity", "m/s"),
    "zos": (HOURLY_DATASET_ID, "zos", "Sea surface height above geoid", "m"),
    "sss": (HOURLY_DATASET_ID, "so", "Sea surface salinity", "PSU"),
    "mld": (DAILY_DATASET_ID, "mlotst", "Ocean mixed layer thickness", "m"),
}

_GRID_LAT = np.linspace(-80.0, 90.0, 2041, dtype=np.float64)
_GRID_LON = np.linspace(-180.0, 180.0 - 1.0 / 12.0, 4320, dtype=np.float64)


def _import_cmems() -> Any:
    try:
        import copernicusmarine
    except ImportError as exc:
        raise DownloadError(
            "copernicusmarine is required to fetch cmemsphy (install with `pip install copernicusmarine`)"
        ) from exc
    return copernicusmarine


def run_is_complete(spec: SourceSpec, run: GfsRun, hours: int) -> bool:
    """Check whether the CMEMS hourly dataset covers ``run`` through ``hours``."""
    cm = _import_cmems()
    try:
        ds = cm.open_dataset(dataset_id=HOURLY_DATASET_ID, variables=["thetao"])
        last_ns = ds["time"].values[-1]
        ds.close()
    except Exception as exc:
        LOG.warning("CMEMS availability check failed for %s: %s", run.id, exc)
        return False
    # numpy datetime64 -> UTC datetime
    last_epoch = (last_ns - np.datetime64("1970-01-01T00:00:00")) / np.timedelta64(1, "s")
    last_time = datetime.fromtimestamp(float(last_epoch), tz=UTC)
    needed_end = run.time + timedelta(hours=hours)
    return last_time >= needed_end


def fetch_run(
    spec: SourceSpec,
    run: GfsRun,
    hours: int,
    raw_root: Path,
    *,
    force: bool = False,
    input_ids: tuple[str, ...] | None = None,
) -> list[Path]:
    """Fetch requested CMEMS variables for ``run`` and write classic CF NetCDF
    series files ``cmemsphy.<run>.<var>.nc`` under ``raw_root / cmemsphy.<run>``."""
    cm = _import_cmems()
    selected = tuple(input_ids) if input_ids is not None else spec.input_variable_ids
    run_dir = raw_root / f"{spec.id}.{run.id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    axis_hours = list(spec.forecast_hours(hours))
    target_times = [np.datetime64((run.time + timedelta(hours=h)).replace(tzinfo=None), "ns") for h in axis_hours]
    start_iso = (run.time - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%S")
    end_iso = (run.time + timedelta(hours=hours + 24)).strftime("%Y-%m-%dT%H:%M:%S")

    # Group missing variables by CMEMS dataset id so each dataset is opened once.
    outputs: list[Path] = []
    by_dataset: dict[str, list[str]] = {}
    for var_id in selected:
        if var_id not in VARIABLE_MAP:
            raise DownloadError(f"unknown cmemsphy variable: {var_id}")
        out_path = run_dir / f"{spec.id}.{run.id}.{var_id}.nc"
        outputs.append(out_path)
        if out_path.exists() and not force:
            continue
        ds_id = VARIABLE_MAP[var_id][0]
        by_dataset.setdefault(ds_id, []).append(var_id)

    attributes = {
        "source": "CMEMS GLOBAL_ANALYSISFORECAST_PHY_001_024",
        "institution": "Copernicus Marine Service",
        "forecast_reference_time": run.time.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    for ds_id, var_ids in by_dataset.items():
        cm_vars = [VARIABLE_MAP[v][1] for v in var_ids]
        LOG.info("opening CMEMS dataset %s for %s (%d frames)", ds_id, ", ".join(var_ids), len(axis_hours))
        ds = cm.open_dataset(
            dataset_id=ds_id,
            variables=cm_vars,
            start_datetime=start_iso,
            end_datetime=end_iso,
        )
        try:
            for var_id in var_ids:
                _, cm_name, long_name, units = VARIABLE_MAP[var_id]
                LOG.info("fetching CMEMS %s (%s) for %d hourly frames...", var_id, cm_name, len(axis_hours))
                da = ds[cm_name]
                if "depth" in da.dims:
                    da = da.isel(depth=0)
                sel = da.sel(time=target_times, method="nearest")
                arr = np.asarray(sel.values, dtype=np.float32)
                if arr.shape != (len(axis_hours), _GRID_LAT.size, _GRID_LON.size):
                    raise DownloadError(
                        f"CMEMS {var_id} shape {arr.shape} != expected {(len(axis_hours), _GRID_LAT.size, _GRID_LON.size)}"
                    )
                if var_id in ("uo", "vo"):
                    # Land cells become 0 m/s so vector magnitude is 0 (transparent, no particles on land).
                    arr = np.where(np.isfinite(arr), arr, np.float32(0.0))
                else:
                    # Keep valid ocean pixels above the codebook's bottom land-sentinel code.
                    floors = {"sst": -2.0, "zos": -2.1, "sss": 0.5, "mld": 4.0}
                    floor = floors.get(var_id)
                    if floor is not None:
                        finite = np.isfinite(arr)
                        arr = np.where(finite, np.maximum(arr, np.float32(floor)), np.float32(np.nan))
                out_path = run_dir / f"{spec.id}.{run.id}.{var_id}.nc"
                write_series(
                    out_path,
                    var_id,
                    run.time,
                    axis_hours,
                    _GRID_LAT,
                    _GRID_LON,
                    arr,
                    attributes,
                    long_name=long_name,
                    units=units,
                )
                LOG.info("wrote %s (%d frames)", out_path, len(axis_hours))
        finally:
            ds.close()

    return outputs

"""Copernicus Marine Service (CMEMS) Global Ocean Waves Analysis and Forecast
(``GLOBAL_ANALYSISFORECAST_WAV_001_027``) fetched into classic CF NetCDF series
files that Xue encodes into wave vector bundles (``wave``, ``windwave``,
``swell``) and wave period scalars (``perpw``, ``wvper``, ``swper``).

Three-hourly fields are read from ``cmems_mod_glo_wav_anfc_0.083deg_PT3H-i`` on
the 1/12° global regular grid (4320 x 2041, -80° to 90° N, -180° to 179.9167° E).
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

MODEL = "cmemswav"
WAVE_DATASET_ID = "cmems_mod_glo_wav_anfc_0.083deg_PT3H-i"

#: Map Xue input variable id -> (cmems variable name, long_name, units)
VARIABLE_MAP: dict[str, tuple[str, str, str]] = {
    "htsgw": ("VHM0", "Significant height of combined wind waves and swell", "m"),
    "dirpw": ("VMDR", "Mean wave direction from", "degree"),
    "perpw": ("VTPK", "Wave period at spectral peak", "s"),
    "wvhgt": ("VHM0_WW", "Significant height of wind waves", "m"),
    "wvdir": ("VMDR_WW", "Mean wind wave direction from", "degree"),
    "wvper": ("VTM01_WW", "Mean period of wind waves", "s"),
    "swhgt": ("VHM0_SW1", "Significant height of primary swell waves", "m"),
    "swdir": ("VMDR_SW1", "Mean primary swell wave direction from", "degree"),
    "swper": ("VTM01_SW1", "Mean period of primary swell waves", "s"),
}

_GRID_LAT = np.linspace(-80.0, 90.0, 2041, dtype=np.float64)
_GRID_LON = np.linspace(-180.0, 180.0 - 1.0 / 12.0, 4320, dtype=np.float64)


def _import_cmems() -> Any:
    try:
        import copernicusmarine
    except ImportError as exc:
        raise DownloadError(
            "copernicusmarine is required to fetch cmemswav (install with `pip install copernicusmarine`)"
        ) from exc
    return copernicusmarine


def run_is_complete(spec: SourceSpec, run: GfsRun, hours: int) -> bool:
    """Check whether the CMEMS wave dataset covers ``run`` through ``hours``."""
    cm = _import_cmems()
    try:
        ds = cm.open_dataset(dataset_id=WAVE_DATASET_ID, variables=["VHM0"])
        last_ns = ds["time"].values[-1]
        ds.close()
    except Exception as exc:
        LOG.warning("CMEMS wave availability check failed for %s: %s", run.id, exc)
        return False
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
    """Fetch requested CMEMS wave variables for ``run`` and write classic CF
    NetCDF series files ``cmemswav.<run>.<var>.nc`` under ``raw_root / cmemswav.<run>``."""
    cm = _import_cmems()
    selected = tuple(input_ids) if input_ids is not None else spec.input_variable_ids
    run_dir = raw_root / f"{spec.id}.{run.id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    axis_hours = list(spec.forecast_hours(hours))
    target_times = [np.datetime64((run.time + timedelta(hours=h)).replace(tzinfo=None), "ns") for h in axis_hours]
    start_iso = (run.time - timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%S")
    end_iso = (run.time + timedelta(hours=hours + 6)).strftime("%Y-%m-%dT%H:%M:%S")

    outputs: list[Path] = []
    missing: list[str] = []
    for var_id in selected:
        if var_id not in VARIABLE_MAP:
            raise DownloadError(f"unknown cmemswav variable: {var_id}")
        out_path = run_dir / f"{spec.id}.{run.id}.{var_id}.nc"
        outputs.append(out_path)
        if not out_path.exists() or force:
            missing.append(var_id)

    if not missing:
        return outputs

    attributes = {
        "source": "CMEMS GLOBAL_ANALYSISFORECAST_WAV_001_027",
        "institution": "Copernicus Marine Service",
        "forecast_reference_time": run.time.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    cm_vars = [VARIABLE_MAP[v][0] for v in missing]
    LOG.info("opening CMEMS wave dataset %s for %s (%d frames)", WAVE_DATASET_ID, ", ".join(missing), len(axis_hours))
    ds = cm.open_dataset(
        dataset_id=WAVE_DATASET_ID,
        variables=cm_vars,
        start_datetime=start_iso,
        end_datetime=end_iso,
    )
    try:
        for var_id in missing:
            cm_name, long_name, units = VARIABLE_MAP[var_id]
            LOG.info("fetching CMEMS wave %s (%s) for %d frames...", var_id, cm_name, len(axis_hours))
            da = ds[cm_name]
            sel = da.sel(time=target_times, method="nearest")
            arr = np.asarray(sel.values, dtype=np.float32)
            if arr.shape != (len(axis_hours), _GRID_LAT.size, _GRID_LON.size):
                raise DownloadError(
                    f"CMEMS wave {var_id} shape {arr.shape} != expected {(len(axis_hours), _GRID_LAT.size, _GRID_LON.size)}"
                )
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

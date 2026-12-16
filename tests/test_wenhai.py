import sys
import tempfile
import types
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

import numpy as np

from tests._support import assert_native_matches, requires_native_source, stored_bundle
from xuebuild import binconvert, wenhai
from xuebuild.model import GfsRun
from xuebuild.sources import SOURCES
from xuebuild.variables import OCEAN_DEPTH_VARIABLE_IDS, VARIABLES, ocean_depth_level


class _Dataset:
    def __init__(self, array: np.ndarray) -> None:
        self.array = array
        self.ndim = array.ndim
        self.reads: list[object] = []

    def __getitem__(self, key: object) -> np.ndarray:
        self.reads.append(key)
        return self.array[key]


def _day(offset: float) -> dict[str, _Dataset]:
    shape3 = (3, 3)
    temperature = np.stack([np.full(shape3, 20.0 - 5 * level + offset, dtype=np.float32) for level in range(4)])
    temperature[:, 0, 0] = np.nan
    temperature[3, 1, 1] = -2.6
    salinity = np.stack([np.full(shape3, 35.0 + 0.1 * level, dtype=np.float32) for level in range(4)])
    salinity[2, 2, 2] = 24.0
    velocity = np.stack([np.full(shape3, 0.5 / (level + 1), dtype=np.float32) for level in range(2)])
    velocity[:, 0, 0] = np.nan
    height = np.arange(9, dtype=np.float32).reshape(shape3)
    return {
        "lat": _Dataset(np.array([1.0, 0.0, -1.0])),
        "lon": _Dataset(np.array([0.0, 120.0, 240.0])),
        "thetao": _Dataset(temperature),
        "so": _Dataset(salinity),
        "uo": _Dataset(velocity),
        "vo": _Dataset(-velocity),
        "zos": _Dataset(height),
    }


class _File:
    files: dict[str, dict[str, _Dataset]] = {}

    def __init__(self, path: Path, mode: str) -> None:
        self.datasets = _File.files[Path(path).name]

    def __enter__(self) -> dict[str, _Dataset]:
        return self.datasets

    def __exit__(self, *exc: object) -> None:
        return None


class WenhaiDepthTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.days = {"day0.nc": _day(0.0), "day1.nc": _day(1.0)}
        _File.files = self.days
        fake = types.ModuleType("h5py")
        fake.File = _File
        self.patches = [
            mock.patch.dict(sys.modules, {"h5py": fake}),
            mock.patch.object(
                wenhai,
                "_catalog_files_for_run",
                return_value={"20261130": "http://x/day0.nc", "20261201": "http://x/day1.nc"},
            ),
            mock.patch.object(wenhai, "_download", side_effect=self._download),
            mock.patch.object(wenhai, "write_series", side_effect=self._write_series),
        ]
        for patch in self.patches:
            patch.start()
        self.written: dict[str, tuple[np.ndarray, str, str, np.ndarray, np.ndarray]] = {}

    def tearDown(self) -> None:
        for patch in reversed(self.patches):
            patch.stop()
        self.tmp.cleanup()

    def _download(self, url: str) -> Path:
        path = self.root / url.rsplit("/", 1)[1]
        path.write_bytes(b"")
        return path

    def _write_series(self, path, var_id, run, hours, lat, lon, frames, attributes, *, long_name, units):
        self.written[var_id] = (np.array(frames), long_name, units, np.array(lat), np.array(lon))
        Path(path).write_bytes(b"series")

    def fetch(self, ids: tuple[str, ...]) -> list[Path]:
        spec = SOURCES["wenhai"]
        run = GfsRun(datetime(2026, 11, 30, tzinfo=UTC))
        return wenhai.fetch_run(spec, run, 24, self.root, input_ids=ids)

    def test_reads_each_field_once_a_day_and_writes_every_level(self) -> None:
        ids = ("sst", "thetao02", "thetao04", "sss", "so03", "uo", "uo02", "vo02", "zos")
        outputs = self.fetch(ids)
        self.assertEqual([path.name for path in outputs], [f"wenhai.2026113000.{i}.nc" for i in ids])
        self.assertEqual(set(self.written), set(ids))
        for day in self.days.values():
            self.assertEqual(len(day["thetao"].reads), 1)
            self.assertEqual(len(day["so"].reads), 1)
        frames, long_name, units, lat, lon = self.written["thetao02"]
        self.assertEqual(frames.shape, (2, 3, 3))
        self.assertEqual(units, "degC")
        self.assertEqual(long_name, VARIABLES["thetao02"].label)
        np.testing.assert_array_equal(lat, [-1.0, 0.0, 1.0])
        np.testing.assert_array_equal(lon, [-120.0, 0.0, 120.0])
        self.assertAlmostEqual(float(frames[0, 1, 1]), 15.0)
        self.assertAlmostEqual(float(frames[1, 1, 1]), 16.0)
        self.assertAlmostEqual(float(self.written["sst"][0][0, 1, 1]), 20.0)
        self.assertTrue(np.isnan(self.written["sst"][0][0, 2, 1]))

    def test_keeps_valid_water_above_each_codebook_floor(self) -> None:
        self.fetch(("thetao04", "so03", "uo02", "vo02"))
        temperature = self.written["thetao04"][0]
        self.assertAlmostEqual(float(temperature[0, 1, 2]), -2.0)
        self.assertAlmostEqual(float(temperature[0, 1, 1]), 5.0)
        self.assertTrue(np.isnan(temperature[0, 2, 1]))
        salinity = self.written["so03"][0]
        self.assertAlmostEqual(float(salinity[0, 0, 0]), 24.0)
        self.assertAlmostEqual(float(salinity[0, 1, 1]), 35.2, places=5)
        u = self.written["uo02"][0]
        self.assertEqual(float(u[0, 2, 1]), 0.0)
        self.assertAlmostEqual(float(u[0, 1, 1]), 0.25)
        self.assertAlmostEqual(float(self.written["vo02"][0][0, 1, 1]), -0.25)

    def test_floors_deep_salinity_at_its_own_codebook(self) -> None:
        deep = next(
            variable_id
            for variable_id in OCEAN_DEPTH_VARIABLE_IDS
            if variable_id.startswith("so") and VARIABLES[variable_id].value_range[0] == 25
        )
        level = ocean_depth_level(deep)
        assert level is not None
        self.assertAlmostEqual(
            float(wenhai._finish_plane(deep, np.array([20.0, 34.9], dtype=np.float32))[0]),
            float(np.float32(wenhai._DEEP_SALINITY_FLOOR)),
        )
        self.assertAlmostEqual(float(wenhai._finish_plane("so02", np.array([0.1], dtype=np.float32))[0]), 0.5)

    def test_rejects_an_unknown_variable(self) -> None:
        with self.assertRaises(wenhai.DownloadError):
            self.fetch(("thetao51",))

    def test_leaves_no_stacks_behind(self) -> None:
        self.fetch(("thetao02", "zos"))
        self.assertFalse((self.root / "wenhai.2026113000" / ".stacks").exists())


if __name__ == "__main__":
    unittest.main()


class WenhaiDepthBuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.series_dir = cls.root / "series"
        cls.series_dir.mkdir()
        spec = SOURCES["wenhai"]
        run = datetime(2026, 11, 30, tzinfo=UTC)
        hours = [0, 24]
        lat = np.linspace(-1.0, 1.0, 5)
        lon = np.linspace(110.0, 111.0, 7)
        rows, cols = np.meshgrid(np.arange(5), np.arange(7), indexing="ij")
        for var_id in spec.input_variable_ids:
            level = ocean_depth_level(var_id)
            prefix, index = level if level else (var_id, 1)
            frames = np.empty((len(hours), 5, 7), dtype=np.float32)
            for frame in range(len(hours)):
                if prefix in ("sst", "thetao"):
                    plane = 28.0 - 0.5 * index + 0.1 * rows + 0.05 * cols + frame
                    plane = np.where(cols == 0, np.nan, np.maximum(plane, -2.0))
                elif prefix in ("sss", "so"):
                    plane = 34.0 + 0.02 * index + 0.01 * rows
                    plane = np.where(cols == 0, np.nan, plane)
                elif prefix in ("uo", "vo"):
                    plane = (0.4 / index) * np.cos(rows + cols + frame)
                    plane = np.where(cols == 0, 0.0, plane)
                else:
                    plane = 0.1 * rows - 0.05 * cols
                frames[frame] = plane
            long_name, units = wenhai._variable_text(var_id)
            wenhai.write_series(
                cls.series_dir / f"wenhai.2026113000.{var_id}.nc",
                var_id,
                run,
                hours,
                lat,
                lon,
                frames,
                {"forecast_reference_time": "2026-11-30T00:00:00Z"},
                long_name=long_name,
                units=units,
            )
        with mock.patch.dict("os.environ", {"XUE_ENCODER": "python"}):
            cls.report = binconvert.convert_bin(
                cls.series_dir,
                cls.root / "out",
                model="wenhai",
                work_root=cls.root / "work",
                run_id="2026113000",
                manifest_path=cls.root / "out" / "manifest.json",
            )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_publishes_every_depth_level(self) -> None:
        published = {bundle["variable"] for bundle in self.report["bundles"]}
        spec = SOURCES["wenhai"]
        self.assertEqual(published, set(spec.bundle_scalar_ids) | set(spec.bundle_vector_ids))
        self.assertIn("thetao50", published)
        self.assertIn("so02", published)
        self.assertIn("cur40", published)

    def test_each_level_carries_its_depth(self) -> None:
        variable = stored_bundle(self.root / "out", "thetao18").metadata["variables"][0]
        parameter = variable["parameter"]
        self.assertEqual(
            (parameter["discipline"], parameter["parameterCategory"], parameter["parameterNumber"]), (10, 4, 18)
        )
        self.assertEqual(parameter["typeOfFirstFixedSurface"], 160)
        depth = parameter["scaledValueOfFirstFixedSurface"] / 10 ** parameter["scaleFactorOfFirstFixedSurface"]
        self.assertAlmostEqual(depth, 47.37369, places=5)
        members = [item["id"] for item in stored_bundle(self.root / "out", "cur07").metadata["variables"]]
        self.assertEqual(members, ["uo07", "vo07"])

    @requires_native_source("wenhai")
    def test_the_native_encoder_writes_the_same_bytes(self) -> None:
        assert_native_matches(
            self, self.series_dir, self.root / "out", self.report, self.root / "native", model="wenhai"
        )

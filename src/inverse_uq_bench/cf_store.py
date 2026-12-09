"""CF-1.8 compliant xarray/NetCDF4/Zarr/HDF5 field archive and Parquet/DuckDB benchmark ledger."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import xarray as xr


@dataclass(frozen=True)
class CfRoundTripReport:
    netcdf_max_abs_diff: float
    zarr_max_abs_diff: float
    hdf5_max_abs_diff: float
    parquet_rows: int
    duckdb_min_l2_error: float


def write_and_verify_cf_archive(
    field_u: np.ndarray,
    convergence_rows: list[dict[str, Any]],
    out_dir: Path,
) -> CfRoundTripReport:
    """
    Writes a 2D PDE solution field to CF-1.8 NetCDF4, Zarr, and HDF5 and checks bit-exact
    float64 round-trip fidelity, then writes convergence records to Parquet and queries via DuckDB.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    n_y, n_x = field_u.shape
    coords_x = np.linspace(0.0, 1.0, n_x, dtype=np.float64)
    coords_y = np.linspace(0.0, 1.0, n_y, dtype=np.float64)

    ds = xr.Dataset(
        data_vars={
            "temperature_perturbation": (
                ("y", "x"),
                field_u.astype(np.float64),
                {
                    "standard_name": "air_temperature_anomaly",
                    "long_name": "2D P1 FEM elliptic solution field",
                    "units": "K",
                },
            )
        },
        coords={
            "x": ("x", coords_x, {"standard_name": "projection_x_coordinate", "units": "m"}),
            "y": ("y", coords_y, {"standard_name": "projection_y_coordinate", "units": "m"}),
        },
        attrs={
            "Conventions": "CF-1.8",
            "title": "inverse-uq-bench 2D FEM reference field",
            "source": "inverse_uq_bench",
        },
    )

    nc_path = out_dir / "fields.nc"
    ds.to_netcdf(nc_path, engine="netcdf4")
    with xr.open_dataset(nc_path, engine="netcdf4") as ds_nc:
        nc_diff = float(np.max(np.abs(ds_nc["temperature_perturbation"].values - field_u)))

    zarr_path = out_dir / "fields.zarr"
    ds.to_zarr(zarr_path, mode="w")
    with xr.open_dataset(zarr_path, engine="zarr") as ds_zarr:
        zarr_diff = float(np.max(np.abs(ds_zarr["temperature_perturbation"].values - field_u)))

    h5_path = out_dir / "fields.h5"
    with h5py.File(h5_path, "w") as h5f:
        dset = h5f.create_dataset("temperature_perturbation", data=field_u.astype(np.float64))
        dset.attrs["units"] = "K"
        h5f.attrs["Conventions"] = "CF-1.8"
    with h5py.File(h5_path, "r") as h5f:
        h5_diff = float(np.max(np.abs(h5f["temperature_perturbation"][:] - field_u)))

    parquet_path = out_dir / "ledger.parquet"
    table = pa.Table.from_pylist(convergence_rows)
    pq.write_table(table, parquet_path)

    con = duckdb.connect()
    try:
        row_count = int(
            con.execute("SELECT COUNT(*) FROM read_parquet(?)", [str(parquet_path)]).fetchone()[0]
        )
        min_l2 = float(
            con.execute(
                "SELECT MIN(l2_error) FROM read_parquet(?)", [str(parquet_path)]
            ).fetchone()[0]
        )
    finally:
        con.close()

    return CfRoundTripReport(
        netcdf_max_abs_diff=nc_diff,
        zarr_max_abs_diff=zarr_diff,
        hdf5_max_abs_diff=h5_diff,
        parquet_rows=row_count,
        duckdb_min_l2_error=min_l2,
    )

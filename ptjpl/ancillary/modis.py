"""
MODIS Ancillary Data for PT-JPL

This module provides access to MODIS-derived ancillary datasets required
by the PT-JPL algorithm:

1. Topt (Optimal Temperature): Temperature at which photosynthesis is maximized
2. fAPARmax: Maximum fraction of absorbed PAR over the growing season

These are typically static or slowly-varying datasets derived from
long-term MODIS observations.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry


# Default values when ancillary data is not available
DEFAULT_TOPT_C = 25.0  # Celsius - typical temperate vegetation
DEFAULT_FAPAR_MAX = 0.85  # Typical maximum fAPAR


class MODISAncillary:
    """
    Access MODIS-derived ancillary data for PT-JPL.

    This class provides methods to retrieve Topt (optimal temperature)
    and fAPARmax (maximum fAPAR) values from either:
    - Local raster files
    - Default constant values
    - Computed from other MODIS products

    Parameters
    ----------
    topt_path : str or Path, optional
        Path to Topt raster file (GeoTIFF)
    fapar_max_path : str or Path, optional
        Path to fAPARmax raster file (GeoTIFF)

    Notes
    -----
    The OpenET PT-JPL implementation uses pre-computed Topt and fAPARmax
    maps stored as GEE assets. For standalone use, these need to be
    downloaded or approximated.

    Topt is derived from the temperature at maximum EVI/NDVI from MODIS.
    fAPARmax is the maximum observed fAPAR from MODIS over multiple years.

    Example
    -------
    >>> modis = MODISAncillary(
    ...     topt_path="/data/ancillary/topt_conus.tif",
    ...     fapar_max_path="/data/ancillary/fapar_max_conus.tif"
    ... )
    >>> topt = modis.get_topt(lon=-120.5, lat=45.0)
    >>> fapar_max = modis.get_fapar_max(lon=-120.5, lat=45.0)
    """

    def __init__(
        self,
        topt_path: str | Path | None = None,
        fapar_max_path: str | Path | None = None,
    ):
        self.topt_path = Path(topt_path) if topt_path else None
        self.fapar_max_path = Path(fapar_max_path) if fapar_max_path else None

        # Cached datasets
        self._topt_ds: xr.DataArray | None = None
        self._fapar_max_ds: xr.DataArray | None = None

        # Load datasets if paths provided
        if self.topt_path and self.topt_path.exists():
            self._topt_ds = xr.open_dataarray(self.topt_path, engine="rasterio")
            if "band" in self._topt_ds.dims:
                self._topt_ds = self._topt_ds.squeeze("band", drop=True)

        if self.fapar_max_path and self.fapar_max_path.exists():
            self._fapar_max_ds = xr.open_dataarray(self.fapar_max_path, engine="rasterio")
            if "band" in self._fapar_max_ds.dims:
                self._fapar_max_ds = self._fapar_max_ds.squeeze("band", drop=True)

    def get_topt(
        self,
        lon: float | None = None,
        lat: float | None = None,
        geometry: BaseGeometry | None = None,
    ) -> float | xr.DataArray:
        """
        Get optimal temperature for photosynthesis.

        Parameters
        ----------
        lon : float, optional
            Longitude for point extraction
        lat : float, optional
            Latitude for point extraction
        geometry : BaseGeometry, optional
            Geometry for spatial extraction

        Returns
        -------
        float or xr.DataArray
            Topt value(s) in Celsius. Returns float for point,
            DataArray for spatial extraction.

        Notes
        -----
        If no Topt data is available, returns default value of 25°C.
        Topt is typically floored at the air temperature (Ta) in the
        PT-JPL algorithm, so values below Ta are effectively unused.
        """
        if self._topt_ds is None:
            # No data available, return default
            if geometry is not None:
                # Would need to create a constant raster matching geometry
                return DEFAULT_TOPT_C
            return DEFAULT_TOPT_C

        if lon is not None and lat is not None:
            # Point extraction
            try:
                value = self._topt_ds.sel(
                    x=lon, y=lat, method="nearest"
                ).values.item()
                return float(value)
            except Exception:
                return DEFAULT_TOPT_C

        if geometry is not None:
            # Spatial extraction
            minx, miny, maxx, maxy = geometry.bounds
            try:
                subset = self._topt_ds.sel(
                    x=slice(minx, maxx),
                    y=slice(maxy, miny),  # Y typically decreasing
                )
                return subset
            except Exception:
                return DEFAULT_TOPT_C

        return DEFAULT_TOPT_C

    def get_fapar_max(
        self,
        lon: float | None = None,
        lat: float | None = None,
        geometry: BaseGeometry | None = None,
    ) -> float | xr.DataArray:
        """
        Get maximum fAPAR (fraction of absorbed PAR).

        Parameters
        ----------
        lon : float, optional
            Longitude for point extraction
        lat : float, optional
            Latitude for point extraction
        geometry : BaseGeometry, optional
            Geometry for spatial extraction

        Returns
        -------
        float or xr.DataArray
            fAPARmax value(s) (0-1). Returns float for point,
            DataArray for spatial extraction.

        Notes
        -----
        If no fAPARmax data is available, returns default value of 0.85.
        fAPARmax represents the maximum fAPAR observed over the annual
        cycle, used to compute the plant moisture constraint (fM).
        """
        if self._fapar_max_ds is None:
            # No data available, return default
            if geometry is not None:
                return DEFAULT_FAPAR_MAX
            return DEFAULT_FAPAR_MAX

        if lon is not None and lat is not None:
            # Point extraction
            try:
                value = self._fapar_max_ds.sel(
                    x=lon, y=lat, method="nearest"
                ).values.item()
                return float(value)
            except Exception:
                return DEFAULT_FAPAR_MAX

        if geometry is not None:
            # Spatial extraction
            minx, miny, maxx, maxy = geometry.bounds
            try:
                subset = self._fapar_max_ds.sel(
                    x=slice(minx, maxx),
                    y=slice(maxy, miny),
                )
                return subset
            except Exception:
                return DEFAULT_FAPAR_MAX

        return DEFAULT_FAPAR_MAX

    def get_topt_array(
        self,
        template: xr.DataArray,
        ta_c: xr.DataArray | None = None,
        floor_to_ta: bool = True,
    ) -> xr.DataArray:
        """
        Get Topt as an array matching a template.

        Parameters
        ----------
        template : xr.DataArray
            Template array to match shape and coordinates
        ta_c : xr.DataArray, optional
            Air temperature (Celsius) for flooring Topt
        floor_to_ta : bool, optional
            If True, floor Topt at air temperature (default True)

        Returns
        -------
        xr.DataArray
            Topt values matching template shape
        """
        if self._topt_ds is None:
            # Create constant array
            topt = xr.DataArray(
                np.full(template.shape, DEFAULT_TOPT_C),
                coords=template.coords,
                dims=template.dims,
            )
        else:
            # Reproject/resample Topt to match template
            # This is a simplified version - full implementation would
            # use rioxarray reproject_match
            try:
                import rioxarray  # noqa: F401
                topt = self._topt_ds.rio.reproject_match(template)
            except Exception:
                # Fall back to nearest neighbor interpolation
                topt = self._topt_ds.interp(
                    x=template.coords.get("x", template.coords.get("lon")),
                    y=template.coords.get("y", template.coords.get("lat")),
                    method="nearest",
                )

        # Floor Topt at air temperature
        if floor_to_ta and ta_c is not None:
            topt = xr.where(topt < ta_c, ta_c, topt)

        return topt

    def get_fapar_max_array(
        self,
        template: xr.DataArray,
    ) -> xr.DataArray:
        """
        Get fAPARmax as an array matching a template.

        Parameters
        ----------
        template : xr.DataArray
            Template array to match shape and coordinates

        Returns
        -------
        xr.DataArray
            fAPARmax values matching template shape
        """
        if self._fapar_max_ds is None:
            # Create constant array
            return xr.DataArray(
                np.full(template.shape, DEFAULT_FAPAR_MAX),
                coords=template.coords,
                dims=template.dims,
            )

        # Reproject/resample to match template
        try:
            import rioxarray  # noqa: F401
            return self._fapar_max_ds.rio.reproject_match(template)
        except Exception:
            # Fall back to nearest neighbor interpolation
            return self._fapar_max_ds.interp(
                x=template.coords.get("x", template.coords.get("lon")),
                y=template.coords.get("y", template.coords.get("lat")),
                method="nearest",
            )

    def close(self):
        """Close open datasets."""
        if self._topt_ds is not None:
            self._topt_ds.close()
        if self._fapar_max_ds is not None:
            self._fapar_max_ds.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


def estimate_topt_from_ndvi_timeseries(
    ndvi_timeseries: xr.DataArray,
    temperature_timeseries: xr.DataArray,
) -> xr.DataArray:
    """
    Estimate Topt from NDVI and temperature time series.

    Finds the temperature corresponding to maximum NDVI.

    Parameters
    ----------
    ndvi_timeseries : xr.DataArray
        NDVI time series with 'time' dimension
    temperature_timeseries : xr.DataArray
        Temperature time series matching NDVI

    Returns
    -------
    xr.DataArray
        Estimated Topt values

    Notes
    -----
    This is a simplified estimation. The OpenET implementation uses
    a more sophisticated approach with MODIS data over multiple years.
    """
    # Find time index of maximum NDVI
    max_ndvi_idx = ndvi_timeseries.argmax(dim="time")

    # Get temperature at maximum NDVI
    topt = temperature_timeseries.isel(time=max_ndvi_idx)

    return topt


def estimate_fapar_max_from_timeseries(
    fapar_timeseries: xr.DataArray,
    percentile: float = 95.0,
) -> xr.DataArray:
    """
    Estimate fAPARmax from fAPAR time series.

    Parameters
    ----------
    fapar_timeseries : xr.DataArray
        fAPAR time series with 'time' dimension
    percentile : float, optional
        Percentile to use for maximum (default 95 to avoid outliers)

    Returns
    -------
    xr.DataArray
        Estimated fAPARmax values

    Notes
    -----
    Uses a percentile rather than absolute maximum to avoid
    artifacts from cloud contamination or other noise.
    """
    return fapar_timeseries.quantile(percentile / 100.0, dim="time")

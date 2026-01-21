"""
GridMET Meteorological Data Access

GridMET provides daily high-resolution (~4km) meteorological data for
the contiguous United States.

Data Source: https://www.climatologylab.org/gridmet.html
THREDDS Server: http://thredds.northwestknowledge.net:8080/thredds/

Variables used by PT-JPL:
    - tmmx: Maximum air temperature (K)
    - tmmn: Minimum air temperature (K)
    - srad: Shortwave radiation (W m⁻²)
    - vs: Wind speed (m s⁻¹)
    - sph: Specific humidity (kg kg⁻¹)
    - etr: Reference ET (ASCE alfalfa, mm)
    - eto: Reference ET (ASCE grass, mm)
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

# GridMET THREDDS OPeNDAP base URL
GRIDMET_THREDDS_URL = (
    "http://thredds.northwestknowledge.net:8080/thredds/dodsC/agg_met_{var}_1979_CurrentYear_CONUS.nc"
)

# Variable descriptions and units
GRIDMET_VARIABLES = {
    "tmmx": {"long_name": "Maximum Temperature", "units": "K"},
    "tmmn": {"long_name": "Minimum Temperature", "units": "K"},
    "srad": {"long_name": "Shortwave Radiation", "units": "W m-2"},
    "vs": {"long_name": "Wind Speed", "units": "m s-1"},
    "sph": {"long_name": "Specific Humidity", "units": "kg kg-1"},
    "etr": {"long_name": "Reference ET (Alfalfa)", "units": "mm"},
    "eto": {"long_name": "Reference ET (Grass)", "units": "mm"},
    "rmax": {"long_name": "Maximum Relative Humidity", "units": "%"},
    "rmin": {"long_name": "Minimum Relative Humidity", "units": "%"},
    "pr": {"long_name": "Precipitation", "units": "mm"},
}

# Mapping from short variable names to actual names in GridMET datasets
VAR_NAME_MAPPING = {
    "tmmx": "daily_maximum_temperature",
    "tmmn": "daily_minimum_temperature",
    "srad": "daily_mean_shortwave_radiation_at_surface",
    "vs": "daily_mean_wind_speed",
    "sph": "daily_mean_specific_humidity",
    "etr": "daily_mean_reference_evapotranspiration_alfalfa",
    "eto": "daily_mean_reference_evapotranspiration_grass",
    "rmax": "daily_maximum_relative_humidity",
    "rmin": "daily_minimum_relative_humidity",
    "pr": "precipitation_amount",
}


class GridMETSource:
    """
    Access GridMET meteorological data.

    This class provides methods to fetch GridMET data for specific
    locations and dates, supporting both point extraction and
    spatial subsetting.

    Parameters
    ----------
    cache_dir : str or Path, optional
        Directory to cache downloaded data. If None, no caching.

    Example
    -------
    >>> gridmet = GridMETSource()
    >>> met_data = gridmet.get_daily_meteorology(
    ...     lon=-120.5, lat=45.0,
    ...     date="2020-07-15"
    ... )
    >>> print(met_data["tmax_c"])
    """

    def __init__(self, cache_dir: str | Path | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Cache for open datasets
        self._datasets: dict[str, xr.Dataset] = {}

    def _get_dataset(self, variable: str) -> xr.Dataset:
        """Get or open a GridMET dataset for a variable."""
        if variable not in self._datasets:
            url = GRIDMET_THREDDS_URL.format(var=variable)
            try:
                ds = xr.open_dataset(url, engine="netcdf4")
                self._datasets[variable] = ds
            except Exception as e:
                raise RuntimeError(
                    f"Failed to open GridMET dataset for {variable}. "
                    f"Check network connection. Error: {e}"
                ) from e
        return self._datasets[variable]

    def _get_cached_path(self, variable: str, date: datetime) -> Path | None:
        """Get cache file path for a variable and date."""
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"gridmet_{variable}_{date.strftime('%Y%m%d')}.nc"

    def get_point_value(
        self,
        variable: str,
        lon: float,
        lat: float,
        date: str | datetime,
    ) -> float:
        """
        Get a single value at a point location and date.

        Parameters
        ----------
        variable : str
            GridMET variable name (tmmx, tmmn, srad, vs, sph, etr, eto)
        lon : float
            Longitude (degrees, negative for West)
        lat : float
            Latitude (degrees)
        date : str or datetime
            Date (YYYY-MM-DD string or datetime object)

        Returns
        -------
        float
            Variable value at the point and date
        """
        if isinstance(date, str):
            date = datetime.strptime(date, "%Y-%m-%d")

        ds = self._get_dataset(variable)

        # Get actual variable name in the dataset
        var_name = VAR_NAME_MAPPING.get(variable, variable)

        # Select nearest point and time
        # GridMET uses 'day' for time dimension and stores as days since epoch
        value = ds[var_name].sel(
            lon=lon,
            lat=lat,
            day=date,
            method="nearest",
        ).values.item()

        return float(value)

    def get_daily_meteorology(
        self,
        lon: float,
        lat: float,
        date: str | datetime,
        include_et_ref: bool = False,
    ) -> dict[str, float]:
        """
        Get all meteorological variables needed for PT-JPL at a point.

        Parameters
        ----------
        lon : float
            Longitude (degrees)
        lat : float
            Latitude (degrees)
        date : str or datetime
            Date
        include_et_ref : bool, optional
            If True, also fetch reference ET (etr, eto). Default False.
            These are not required for ETf calculation but useful for
            converting to actual ET (mm/day).

        Returns
        -------
        dict
            Dictionary with keys:
            - tmax_k: Maximum temperature (Kelvin)
            - tmin_k: Minimum temperature (Kelvin)
            - tmax_c: Maximum temperature (Celsius)
            - tmin_c: Minimum temperature (Celsius)
            - ta_c: Mean temperature (Celsius)
            - srad: Shortwave radiation (W m⁻²)
            - wind_speed: Wind speed (m s⁻¹)
            - specific_humidity: Specific humidity (kg kg⁻¹)
            - ea_kpa: Actual vapor pressure (kPa)
            - svp_kpa: Saturation vapor pressure (kPa)
            - rh: Relative humidity (0-1)
            - etr: Reference ET alfalfa (mm day⁻¹) [if include_et_ref]
            - eto: Reference ET grass (mm day⁻¹) [if include_et_ref]
        """
        if isinstance(date, str):
            date = datetime.strptime(date, "%Y-%m-%d")

        # Fetch required variables
        tmax_k = self.get_point_value("tmmx", lon, lat, date)
        tmin_k = self.get_point_value("tmmn", lon, lat, date)
        srad = self.get_point_value("srad", lon, lat, date)
        wind_speed = self.get_point_value("vs", lon, lat, date)
        sph = self.get_point_value("sph", lon, lat, date)

        # Optionally fetch reference ET
        etr = None
        eto = None
        if include_et_ref:
            etr = self.get_point_value("etr", lon, lat, date)
            eto = self.get_point_value("eto", lon, lat, date)

        # Convert temperatures
        tmax_c = tmax_k - 273.15
        tmin_c = tmin_k - 273.15
        ta_c = (tmax_c + tmin_c) / 2

        # Compute vapor pressure from specific humidity
        # Assuming standard pressure of 101.325 kPa
        # ea = sph * P / (0.622 + 0.378 * sph)
        pressure_kpa = 101.325
        ea_kpa = sph * pressure_kpa / (0.622 + 0.378 * sph)

        # Saturation vapor pressure at mean temperature (matching OpenET)
        svp_kpa = 0.611 * np.exp(17.27 * ta_c / (ta_c + 237.7))
        svp_kpa = max(svp_kpa, 1.0)  # Floor at 1 kPa

        # Relative humidity
        rh = min(ea_kpa / svp_kpa, 1.0)

        result = {
            "tmax_k": tmax_k,
            "tmin_k": tmin_k,
            "tmax_c": tmax_c,
            "tmin_c": tmin_c,
            "ta_c": ta_c,
            "ta_k": ta_c + 273.15,
            "srad": srad,
            "sw_in": srad,  # Alias for convenience
            "wind_speed": wind_speed,
            "specific_humidity": sph,
            "ea_kpa": ea_kpa,
            "ea_pa": ea_kpa * 1000,
            "svp_kpa": svp_kpa,
            "rh": rh,
        }

        if include_et_ref:
            result["etr"] = etr
            result["eto"] = eto

        return result

    def get_spatial_subset(
        self,
        variable: str,
        geometry: BaseGeometry,
        date: str | datetime,
        buffer: float = 0.1,
    ) -> xr.DataArray:
        """
        Get a spatial subset of GridMET data.

        Parameters
        ----------
        variable : str
            GridMET variable name
        geometry : BaseGeometry
            Shapely geometry for the area of interest
        date : str or datetime
            Date
        buffer : float, optional
            Buffer in degrees to add around geometry bounds, default 0.1

        Returns
        -------
        xr.DataArray
            Spatial subset of the variable
        """
        if isinstance(date, str):
            date = datetime.strptime(date, "%Y-%m-%d")

        ds = self._get_dataset(variable)

        # Get actual variable name in the dataset
        var_name = VAR_NAME_MAPPING.get(variable, variable)

        # Get geometry bounds
        minx, miny, maxx, maxy = geometry.bounds

        # Add buffer
        minx -= buffer
        miny -= buffer
        maxx += buffer
        maxy += buffer

        # Select spatial and temporal subset
        subset = ds[var_name].sel(
            lon=slice(minx, maxx),
            lat=slice(maxy, miny),  # Lat is typically decreasing
            day=date,
            method="nearest",
        )

        return subset

    def get_meteorology_raster(
        self,
        geometry: BaseGeometry,
        date: str | datetime,
        buffer: float = 0.1,
    ) -> dict[str, xr.DataArray]:
        """
        Get all meteorological variables as rasters for an area.

        Parameters
        ----------
        geometry : BaseGeometry
            Area of interest
        date : str or datetime
            Date
        buffer : float, optional
            Buffer in degrees

        Returns
        -------
        dict[str, xr.DataArray]
            Dictionary of variable rasters
        """
        variables = ["tmmx", "tmmn", "srad", "vs", "sph", "etr", "eto"]
        result = {}

        for var in variables:
            result[var] = self.get_spatial_subset(var, geometry, date, buffer)

        # Compute derived variables
        result["ta_k"] = (result["tmmx"] + result["tmmn"]) / 2
        result["ta_c"] = result["ta_k"] - 273.15

        # Vapor pressure from specific humidity
        pressure_kpa = 101.325
        result["ea_kpa"] = (
            result["sph"] * pressure_kpa / (0.622 + 0.378 * result["sph"])
        )
        result["ea_pa"] = result["ea_kpa"] * 1000

        # SVP and RH (matching OpenET coefficients)
        result["svp_kpa"] = 0.611 * np.exp(
            17.27 * result["ta_c"] / (result["ta_c"] + 237.7)
        )
        result["svp_kpa"] = result["svp_kpa"].clip(min=1.0)  # Floor at 1 kPa
        result["rh"] = (result["ea_kpa"] / result["svp_kpa"]).clip(0, 1)

        return result

    def close(self):
        """Close all open datasets."""
        for ds in self._datasets.values():
            ds.close()
        self._datasets.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

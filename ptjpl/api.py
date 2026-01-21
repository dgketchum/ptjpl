"""
High-Level API for PT-JPL ET Fraction Computation

This module provides the main entry points for computing ET fractions
from Landsat imagery using the PT-JPL algorithm.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from ptjpl import model
from ptjpl.image import LandsatImage
from ptjpl.zonal import compute_zonal_stats

if TYPE_CHECKING:
    import geopandas as gpd
    from shapely.geometry.base import BaseGeometry

    from ptjpl.ancillary.gridmet import GridMETSource
    from ptjpl.ancillary.modis import MODISAncillary
    from ptjpl.sources.base import DataSource


def compute_etf(
    image: LandsatImage,
    meteorology: dict[str, float | xr.DataArray] | None = None,
    topt: float | xr.DataArray | None = None,
    fapar_max: float | xr.DataArray | None = None,
    floor_topt: bool = True,
    sw_in: float | xr.DataArray | None = None,
) -> xr.DataArray:
    """
    Compute ET fraction for a single Landsat image.

    This is the core function that applies the PT-JPL algorithm to
    compute the evaporative fraction (ET/PET) or ET fraction (ET/ETr).

    Parameters
    ----------
    image : LandsatImage
        Landsat image with derived products (NDVI, LST, albedo, etc.)
    meteorology : dict, optional
        Meteorological data with keys:
        - ta_c or ta_k: Air temperature (Celsius or Kelvin)
        - ea_kpa or ea_pa: Actual vapor pressure (kPa or Pa)
        - sw_in or srad: Incoming shortwave radiation (W m⁻²)
        - rh: Relative humidity (0-1, optional if ea provided)
        If None, will use default/estimated values.
    topt : float or xr.DataArray, optional
        Optimal temperature for photosynthesis (Celsius).
        If None, uses default value or estimates from air temperature.
    fapar_max : float or xr.DataArray, optional
        Maximum fAPAR for the vegetation type.
        If None, uses default value of 0.85.
    floor_topt : bool, optional
        If True, floor Topt at air temperature (default True)
    sw_in : float or xr.DataArray, optional
        Incoming shortwave radiation (W m⁻²).
        Can also be provided via meteorology dict.

    Returns
    -------
    xr.DataArray
        ET fraction (evaporative fraction) values.
        Masked to NaN for cloud/shadow/fill pixels.

    Example
    -------
    >>> from ptjpl import LandsatImage, LocalFileSource, compute_etf
    >>> source = LocalFileSource("/data/landsat")
    >>> image = LandsatImage(source, "LC08_L2SP_042030_20200715_...")
    >>> etf = compute_etf(image, meteorology={"ta_c": 25.0, "rh": 0.5})
    >>> print(f"Mean ETf: {float(etf.mean()):.3f}")
    """
    # Get image-derived products
    ndvi = image.ndvi.values
    lst_k = image.lst.values
    albedo = image.albedo.values
    emissivity = image.emissivity.values
    fapar_arr = image.fapar.values
    fipar_arr = image.fipar.values
    lai_arr = image.lai.values
    water_mask = image.water_mask.values
    qa_mask = image.qa_mask.values

    # Process meteorology
    if meteorology is None:
        meteorology = {}

    # Air temperature
    if "ta_c" in meteorology:
        ta_c = _to_array(meteorology["ta_c"], ndvi.shape)
    elif "ta_k" in meteorology:
        ta_c = _to_array(meteorology["ta_k"], ndvi.shape) - 273.15
    else:
        # Estimate from LST (rough approximation)
        ta_c = lst_k - 273.15 - 5.0  # LST typically warmer than air

    ta_k = ta_c + 273.15

    # Vapor pressure
    if "ea_kpa" in meteorology:
        ea_kpa = _to_array(meteorology["ea_kpa"], ndvi.shape)
    elif "ea_pa" in meteorology:
        ea_kpa = _to_array(meteorology["ea_pa"], ndvi.shape) / 1000.0
    elif "rh" in meteorology:
        rh = _to_array(meteorology["rh"], ndvi.shape)
        svp_kpa = model.saturation_vapor_pressure(ta_c)
        ea_kpa = rh * svp_kpa
    else:
        # Default to 50% relative humidity
        svp_kpa = model.saturation_vapor_pressure(ta_c)
        ea_kpa = 0.5 * svp_kpa

    ea_pa = ea_kpa * 1000.0

    # Saturation vapor pressure and related
    svp_kpa = model.saturation_vapor_pressure(ta_c)
    vpd_kpa = model.vapor_pressure_deficit(ea_kpa, svp_kpa)
    rh = model.relative_humidity(ea_kpa, svp_kpa)

    # Shortwave radiation
    if sw_in is not None:
        sw_in_arr = _to_array(sw_in, ndvi.shape)
    elif "sw_in" in meteorology:
        sw_in_arr = _to_array(meteorology["sw_in"], ndvi.shape)
    elif "srad" in meteorology:
        sw_in_arr = _to_array(meteorology["srad"], ndvi.shape)
    else:
        # Estimate clear-sky radiation (rough approximation)
        # Use ~800 W/m² as typical midday value
        sw_in_arr = np.full(ndvi.shape, 800.0)

    # Topt (optimal temperature)
    if topt is None:
        topt_c = np.full(ndvi.shape, 25.0)  # Default
    else:
        topt_c = _to_array(topt, ndvi.shape)

    if floor_topt:
        topt_c = np.maximum(topt_c, ta_c)

    # fAPARmax
    if fapar_max is None:
        fapar_max_arr = np.full(ndvi.shape, 0.85)
    else:
        fapar_max_arr = _to_array(fapar_max, ndvi.shape)

    # ==== Radiation calculations ====

    # Shortwave
    sw_out = model.shortwave_out(sw_in_arr, albedo)
    sw_net = model.shortwave_net(sw_in_arr, albedo)

    # Longwave
    lw_in = model.longwave_in(ta_k, ea_pa)
    lw_out = model.longwave_out(lst_k, emissivity)

    # Net radiation
    rn = model.net_radiation(sw_in_arr, albedo, lw_in, lw_out)
    rns = model.net_radiation_soil(rn, lai_arr, water_mask)
    rnc = model.net_radiation_canopy(rn, rns, water_mask)

    # Soil heat flux
    g = model.soil_heat_flux(rn, fipar_arr, rns, water_mask)

    # ==== Constraint functions ====

    delta = model.delta_svp(ta_c)
    eps = model.epsilon(delta)

    fwet = model.constraint_wetness(rh)
    fg = model.constraint_green_canopy(fapar_arr, fipar_arr)
    fm = model.constraint_plant_moisture(fapar_arr, fapar_max_arr)
    fsm = model.constraint_soil_moisture(rh, vpd_kpa)
    ft = model.constraint_temperature(ta_c, topt_c)

    # ==== Latent heat flux components ====

    lec = model.canopy_transpiration(fwet, fg, ft, fm, eps, rnc)
    les = model.soil_evaporation(fwet, fsm, eps, rns, g)
    lei = model.interception_evaporation(fwet, eps, rnc)

    # Potential ET
    pet = model.potential_et(eps, rn, g)

    # Total latent heat
    le = model.latent_heat_flux(lec, les, lei, pet, water_mask)

    # Evaporative fraction
    ef = model.evaporative_fraction(le, rn, g)

    # Apply mask
    ef = np.where(qa_mask, ef, np.nan)

    # Clip to reasonable range (can exceed 1 in wet conditions)
    ef = np.clip(ef, 0.0, 1.5)

    # Create output DataArray
    return xr.DataArray(
        ef,
        coords=image.ndvi.coords,
        dims=image.ndvi.dims,
        attrs={
            "long_name": "Evaporative Fraction",
            "units": "",
            "algorithm": "PT-JPL",
            "scene_id": image.scene_id,
            "date": image.date.isoformat(),
        },
    )


def compute_etf_timeseries(
    source: DataSource,
    geometries: gpd.GeoDataFrame,
    start_date: str,
    end_date: str,
    field_id_column: str = "fid",
    max_cloud_cover: float = 70.0,
    gridmet: GridMETSource | None = None,
    modis: MODISAncillary | None = None,
) -> pd.DataFrame:
    """
    Compute ET fraction time series for field geometries.

    This is the main high-level function for batch processing multiple
    Landsat scenes and extracting field-level statistics.

    Parameters
    ----------
    source : DataSource
        Data source for loading Landsat imagery
    geometries : gpd.GeoDataFrame
        Field polygons to extract statistics for
    start_date : str
        Start date (YYYY-MM-DD)
    end_date : str
        End date (YYYY-MM-DD)
    field_id_column : str, optional
        Column name for field IDs, default "fid"
    max_cloud_cover : float, optional
        Maximum cloud cover percentage, default 70
    gridmet : GridMETSource, optional
        GridMET source for meteorological data.
        If None, uses estimated values.
    modis : MODISAncillary, optional
        MODIS source for Topt and fAPARmax.
        If None, uses default values.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        - field_id: Field identifier
        - date: Acquisition date
        - scene_id: Landsat scene identifier
        - etf_mean: Mean ET fraction
        - etf_std: Standard deviation
        - valid_fraction: Fraction of valid pixels
        - lst_mean: Mean land surface temperature (K)

    Example
    -------
    >>> import geopandas as gpd
    >>> from ptjpl import STACSource, compute_etf_timeseries
    >>>
    >>> source = STACSource(
    ...     catalog_url="https://planetarycomputer.microsoft.com/api/stac/v1"
    ... )
    >>> fields = gpd.read_file("fields.shp")
    >>>
    >>> results = compute_etf_timeseries(
    ...     source=source,
    ...     geometries=fields,
    ...     start_date="2020-01-01",
    ...     end_date="2020-12-31",
    ...     field_id_column="field_id"
    ... )
    >>> print(results.head())
    """
    # Get combined geometry for scene search
    combined_geom = geometries.unary_union

    # Search for scenes
    scene_ids = source.search_scenes(
        geometry=combined_geom,
        start_date=start_date,
        end_date=end_date,
        max_cloud_cover=max_cloud_cover,
    )

    if not scene_ids:
        return pd.DataFrame(columns=[
            "field_id", "date", "scene_id", "etf_mean", "etf_std",
            "valid_fraction", "lst_mean"
        ])

    all_results = []

    for scene_id in scene_ids:
        try:
            # Load image
            image = LandsatImage(source, scene_id)

            # Get meteorology
            meteorology = None
            if gridmet is not None:
                centroid = combined_geom.centroid
                try:
                    meteorology = gridmet.get_daily_meteorology(
                        lon=centroid.x,
                        lat=centroid.y,
                        date=image.date,
                    )
                except Exception:
                    pass  # Use defaults

            # Get ancillary data
            topt = None
            fapar_max = None
            if modis is not None:
                centroid = combined_geom.centroid
                topt = modis.get_topt(lon=centroid.x, lat=centroid.y)
                fapar_max = modis.get_fapar_max(lon=centroid.x, lat=centroid.y)

            # Compute ET fraction
            etf = compute_etf(
                image,
                meteorology=meteorology,
                topt=topt,
                fapar_max=fapar_max,
            )

            # Extract zonal statistics
            stats = compute_zonal_stats(
                image,
                etf,
                geometries,
                field_id_column=field_id_column,
                additional_vars={"lst": image.lst},
            )

            # Add scene ID
            stats["scene_id"] = scene_id

            all_results.append(stats)

        except Exception as e:
            # Log error but continue with other scenes
            print(f"Error processing {scene_id}: {e}")
            continue

    if not all_results:
        return pd.DataFrame(columns=[
            "field_id", "date", "scene_id", "etf_mean", "etf_std",
            "valid_fraction", "lst_mean"
        ])

    result = pd.concat(all_results, ignore_index=True)

    # Sort by field and date
    result = result.sort_values(["field_id", "date"]).reset_index(drop=True)

    return result


def compute_daily_et(
    image: LandsatImage,
    et_reference: float | xr.DataArray,
    meteorology: dict[str, float | xr.DataArray] | None = None,
    topt: float | xr.DataArray | None = None,
    fapar_max: float | xr.DataArray | None = None,
) -> xr.DataArray:
    """
    Compute daily actual ET in mm/day.

    Parameters
    ----------
    image : LandsatImage
        Landsat image
    et_reference : float or xr.DataArray
        Reference ET (mm/day), e.g., from GridMET ETr
    meteorology : dict, optional
        Meteorological data (see compute_etf)
    topt : float or xr.DataArray, optional
        Optimal temperature
    fapar_max : float or xr.DataArray, optional
        Maximum fAPAR

    Returns
    -------
    xr.DataArray
        Daily ET (mm/day)
    """
    # Compute ET fraction
    etf = compute_etf(image, meteorology, topt, fapar_max)

    # Compute actual ET
    et_reference = _to_array(et_reference, etf.shape)
    et = etf * et_reference

    return et.assign_attrs(
        long_name="Daily Evapotranspiration",
        units="mm/day",
    )


def _to_array(value: float | xr.DataArray | np.ndarray, shape: tuple) -> np.ndarray:
    """Convert scalar or array to numpy array of given shape."""
    if isinstance(value, xr.DataArray):
        return value.values
    elif isinstance(value, np.ndarray):
        return value
    else:
        return np.full(shape, float(value))

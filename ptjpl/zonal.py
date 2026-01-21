"""
Zonal Statistics Extraction

This module provides functions for extracting field-level statistics
from raster ET products using vector geometries.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np
import pandas as pd
import xarray as xr

if TYPE_CHECKING:
    import geopandas as gpd

    from ptjpl.image import LandsatImage


def compute_zonal_stats(
    image: LandsatImage,
    etf: xr.DataArray,
    geometries: gpd.GeoDataFrame,
    field_id_column: str = "fid",
    additional_vars: dict[str, xr.DataArray] | None = None,
    stats: Sequence[str] = ("mean", "std", "count"),
) -> pd.DataFrame:
    """
    Extract zonal statistics for each geometry.

    Parameters
    ----------
    image : LandsatImage
        The Landsat image (used for date and masking)
    etf : xr.DataArray
        ET fraction raster to extract statistics from
    geometries : gpd.GeoDataFrame
        GeoDataFrame with field polygons
    field_id_column : str, optional
        Column name containing field IDs, default "fid"
    additional_vars : dict[str, xr.DataArray], optional
        Additional variables to include in output (e.g., {"lst": lst_array})
    stats : Sequence[str], optional
        Statistics to compute, default ("mean", "std", "count")

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        - field_id: Field identifier
        - date: Acquisition date
        - etf_mean: Mean ET fraction
        - etf_std: Standard deviation
        - etf_count: Number of valid pixels
        - valid_fraction: Fraction of pixels that are valid
        - Additional columns for any additional_vars

    Example
    -------
    >>> import geopandas as gpd
    >>> from ptjpl import LandsatImage, compute_zonal_stats
    >>>
    >>> fields = gpd.read_file("fields.shp")
    >>> image = LandsatImage(source, scene_id)
    >>> etf = compute_etf(image)  # Your ET fraction computation
    >>>
    >>> stats = compute_zonal_stats(image, etf, fields, field_id_column="field_id")
    >>> print(stats)
    """
    try:
        import rasterio.features
        from rasterio.transform import from_bounds
    except ImportError:
        raise ImportError(
            "rasterio is required for zonal statistics. "
            "Install with: pip install rasterio"
        )

    # Ensure geometries are in same CRS as raster
    if hasattr(etf, "rio") and etf.rio.crs is not None:
        raster_crs = etf.rio.crs
        if geometries.crs is not None and geometries.crs != raster_crs:
            geometries = geometries.to_crs(raster_crs)

    # Get raster properties
    if hasattr(etf, "rio"):
        transform = etf.rio.transform()
        bounds = etf.rio.bounds()
    else:
        # Estimate transform from coordinates
        y_coords = etf.coords["y"].values
        x_coords = etf.coords["x"].values
        res_y = abs(y_coords[1] - y_coords[0]) if len(y_coords) > 1 else 30
        res_x = abs(x_coords[1] - x_coords[0]) if len(x_coords) > 1 else 30
        bounds = (x_coords.min(), y_coords.min(), x_coords.max(), y_coords.max())
        transform = from_bounds(*bounds, len(x_coords), len(y_coords))

    # Get valid mask from image
    qa_mask = image.qa_mask.values if hasattr(image, "qa_mask") else None

    # Apply mask to etf
    etf_values = etf.values.copy()
    if qa_mask is not None:
        etf_values = np.where(qa_mask, etf_values, np.nan)

    # Prepare additional variables
    add_vars_values = {}
    if additional_vars:
        for name, arr in additional_vars.items():
            vals = arr.values.copy()
            if qa_mask is not None:
                vals = np.where(qa_mask, vals, np.nan)
            add_vars_values[name] = vals

    # Extract statistics for each geometry
    results = []
    date = image.date

    for idx, row in geometries.iterrows():
        field_id = row[field_id_column] if field_id_column in row.index else idx
        geom = row.geometry

        if geom is None or geom.is_empty:
            continue

        # Rasterize geometry to create mask
        try:
            geom_mask = rasterio.features.geometry_mask(
                [geom],
                out_shape=etf_values.shape,
                transform=transform,
                invert=True,  # True inside polygon
            )
        except Exception:
            # Geometry might be outside raster bounds
            continue

        # Extract values within geometry
        masked_values = etf_values[geom_mask]

        # Filter out NaN values
        valid_values = masked_values[~np.isnan(masked_values)]

        # Count pixels
        total_pixels = geom_mask.sum()
        valid_count = len(valid_values)
        valid_fraction = valid_count / total_pixels if total_pixels > 0 else 0

        # Compute statistics
        result = {
            "field_id": field_id,
            "date": date,
            "etf_count": valid_count,
            "valid_fraction": valid_fraction,
        }

        if valid_count > 0:
            if "mean" in stats:
                result["etf_mean"] = np.mean(valid_values)
            if "std" in stats:
                result["etf_std"] = np.std(valid_values)
            if "median" in stats:
                result["etf_median"] = np.median(valid_values)
            if "min" in stats:
                result["etf_min"] = np.min(valid_values)
            if "max" in stats:
                result["etf_max"] = np.max(valid_values)
        else:
            if "mean" in stats:
                result["etf_mean"] = np.nan
            if "std" in stats:
                result["etf_std"] = np.nan
            if "median" in stats:
                result["etf_median"] = np.nan
            if "min" in stats:
                result["etf_min"] = np.nan
            if "max" in stats:
                result["etf_max"] = np.nan

        # Extract additional variables
        for name, vals in add_vars_values.items():
            masked = vals[geom_mask]
            valid = masked[~np.isnan(masked)]
            if len(valid) > 0:
                result[f"{name}_mean"] = np.mean(valid)
            else:
                result[f"{name}_mean"] = np.nan

        results.append(result)

    return pd.DataFrame(results)


def compute_batch_zonal_stats(
    images: Sequence[LandsatImage],
    etf_arrays: Sequence[xr.DataArray],
    geometries: gpd.GeoDataFrame,
    field_id_column: str = "fid",
    additional_vars: Sequence[dict[str, xr.DataArray]] | None = None,
) -> pd.DataFrame:
    """
    Compute zonal statistics for multiple images.

    Parameters
    ----------
    images : Sequence[LandsatImage]
        List of Landsat images
    etf_arrays : Sequence[xr.DataArray]
        List of ET fraction arrays corresponding to images
    geometries : gpd.GeoDataFrame
        Field polygons
    field_id_column : str, optional
        Column name for field IDs
    additional_vars : Sequence[dict], optional
        Additional variables for each image

    Returns
    -------
    pd.DataFrame
        Combined DataFrame with all zonal statistics
    """
    all_results = []

    for i, (image, etf) in enumerate(zip(images, etf_arrays)):
        add_vars = additional_vars[i] if additional_vars else None
        stats = compute_zonal_stats(
            image, etf, geometries, field_id_column, add_vars
        )
        all_results.append(stats)

    if not all_results:
        return pd.DataFrame()

    return pd.concat(all_results, ignore_index=True)


def extract_point_values(
    etf: xr.DataArray,
    points: gpd.GeoDataFrame,
    point_id_column: str = "id",
    date: str | None = None,
) -> pd.DataFrame:
    """
    Extract ET fraction values at point locations.

    Parameters
    ----------
    etf : xr.DataArray
        ET fraction raster
    points : gpd.GeoDataFrame
        GeoDataFrame with point geometries
    point_id_column : str, optional
        Column name for point IDs
    date : str, optional
        Date string to include in output

    Returns
    -------
    pd.DataFrame
        DataFrame with point_id, date, etf columns
    """
    results = []

    for idx, row in points.iterrows():
        point_id = row[point_id_column] if point_id_column in row.index else idx
        geom = row.geometry

        if geom is None:
            continue

        # Get coordinates
        x, y = geom.x, geom.y

        # Extract value
        try:
            value = etf.sel(x=x, y=y, method="nearest").values.item()
        except Exception:
            value = np.nan

        results.append({
            "point_id": point_id,
            "date": date,
            "etf": value,
        })

    return pd.DataFrame(results)

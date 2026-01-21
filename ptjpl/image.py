"""
Landsat Image Abstraction Layer

This module provides the LandsatImage class that abstracts a single Landsat scene
and provides derived products needed for the PT-JPL algorithm.

Supports:
    - Landsat 5 TM (Collection 2 Level 2)
    - Landsat 7 ETM+ (Collection 2 Level 2)
    - Landsat 8 OLI/TIRS (Collection 2 Level 2)
    - Landsat 9 OLI-2/TIRS-2 (Collection 2 Level 2)

All products are computed lazily on first access and cached.
"""

from __future__ import annotations

from datetime import datetime
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr

from ptjpl import model

if TYPE_CHECKING:
    from ptjpl.sources.base import DataSource

# Landsat Collection 2 Level 2 band name mappings
# Maps generic band names to sensor-specific band names
LANDSAT_BAND_NAMES = {
    "landsat_5": {
        "blue": "SR_B1",
        "green": "SR_B2",
        "red": "SR_B3",
        "nir": "SR_B4",
        "swir1": "SR_B5",
        "swir2": "SR_B7",
        "thermal": "ST_B6",
        "qa_pixel": "QA_PIXEL",
        "qa_radsat": "QA_RADSAT",
    },
    "landsat_7": {
        "blue": "SR_B1",
        "green": "SR_B2",
        "red": "SR_B3",
        "nir": "SR_B4",
        "swir1": "SR_B5",
        "swir2": "SR_B7",
        "thermal": "ST_B6",
        "qa_pixel": "QA_PIXEL",
        "qa_radsat": "QA_RADSAT",
    },
    "landsat_8": {
        "blue": "SR_B2",
        "green": "SR_B3",
        "red": "SR_B4",
        "nir": "SR_B5",
        "swir1": "SR_B6",
        "swir2": "SR_B7",
        "thermal": "ST_B10",
        "qa_pixel": "QA_PIXEL",
        "qa_radsat": "QA_RADSAT",
    },
    "landsat_9": {
        "blue": "SR_B2",
        "green": "SR_B3",
        "red": "SR_B4",
        "nir": "SR_B5",
        "swir1": "SR_B6",
        "swir2": "SR_B7",
        "thermal": "ST_B10",
        "qa_pixel": "QA_PIXEL",
        "qa_radsat": "QA_RADSAT",
    },
}

# Surface reflectance scaling factors for Collection 2 Level 2
SR_SCALE = 0.0000275
SR_OFFSET = -0.2

# Surface temperature scaling factors for Collection 2 Level 2
ST_SCALE = 0.00341802
ST_OFFSET = 149.0

# QA_PIXEL bit positions for cloud masking
# Bit 1: Dilated Cloud
# Bit 3: Cloud
# Bit 4: Cloud Shadow
# Bit 5: Snow
QA_CLOUD_BITS = (1 << 1) | (1 << 3) | (1 << 4)  # Dilated cloud, cloud, shadow
QA_SNOW_BIT = 1 << 5
QA_FILL_BIT = 1 << 0

# Albedo coefficients for broadband albedo from Landsat bands
# Based on Liang (2001) and adapted for Landsat 8/9
# albedo = c1*blue + c2*green + c3*red + c4*nir + c5*swir1 + c6*swir2 + c7
ALBEDO_COEFFICIENTS = {
    "landsat_5": {
        "blue": 0.356,
        "green": 0.0,
        "red": 0.130,
        "nir": 0.373,
        "swir1": 0.085,
        "swir2": 0.072,
        "offset": -0.0018,
    },
    "landsat_7": {
        "blue": 0.356,
        "green": 0.0,
        "red": 0.130,
        "nir": 0.373,
        "swir1": 0.085,
        "swir2": 0.072,
        "offset": -0.0018,
    },
    "landsat_8": {
        "blue": 0.356,
        "green": 0.0,
        "red": 0.130,
        "nir": 0.373,
        "swir1": 0.085,
        "swir2": 0.072,
        "offset": -0.0018,
    },
    "landsat_9": {
        "blue": 0.356,
        "green": 0.0,
        "red": 0.130,
        "nir": 0.373,
        "swir1": 0.085,
        "swir2": 0.072,
        "offset": -0.0018,
    },
}


def parse_scene_id(scene_id: str) -> dict[str, Any]:
    """
    Parse a Landsat scene ID to extract metadata.

    Parameters
    ----------
    scene_id : str
        Landsat scene ID in format:
        - Collection 2: LC08_L2SP_042030_20200116_20200823_02_T1
        - Short format: lc08_042030_20200116

    Returns
    -------
    dict
        Dictionary with keys: sensor, path, row, acquisition_date, landsat_version
    """
    scene_id = scene_id.upper()

    # Try Collection 2 format first
    if "_L2SP_" in scene_id or "_L2SR_" in scene_id:
        parts = scene_id.split("_")
        sensor_code = parts[0]
        path_row = parts[2]
        date_str = parts[3]
    else:
        # Short format: lc08_042030_20200116
        parts = scene_id.lower().split("_")
        sensor_code = parts[0].upper()
        path_row = parts[1]
        date_str = parts[2]

    # Parse sensor
    sensor_map = {
        "LT05": ("landsat_5", 5),
        "LE07": ("landsat_7", 7),
        "LC08": ("landsat_8", 8),
        "LC09": ("landsat_9", 9),
        "LT04": ("landsat_5", 4),  # Treat Landsat 4 like 5
    }
    sensor_name, landsat_version = sensor_map.get(sensor_code, ("landsat_8", 8))

    # Parse path/row
    path = int(path_row[:3])
    row = int(path_row[3:])

    # Parse date
    acquisition_date = datetime.strptime(date_str, "%Y%m%d")

    return {
        "sensor": sensor_name,
        "path": path,
        "row": row,
        "acquisition_date": acquisition_date,
        "landsat_version": landsat_version,
        "scene_id": scene_id,
    }


class LandsatImage:
    """
    Represents a single Landsat scene with lazy-loaded derived products.

    This class provides a unified interface to Landsat imagery regardless of
    the underlying data source. Derived products (NDVI, LAI, albedo, etc.)
    are computed on first access and cached.

    Parameters
    ----------
    source : DataSource
        Data source for loading bands (LocalFileSource, STACSource, etc.)
    scene_id : str
        Landsat scene identifier
    geometry : BaseGeometry, optional
        If provided, clip all bands to this geometry's bounding box

    Attributes
    ----------
    metadata : dict
        Scene metadata including sensor, path, row, date, sun angles
    ndvi : xr.DataArray
        Normalized Difference Vegetation Index
    lai : xr.DataArray
        Leaf Area Index
    albedo : xr.DataArray
        Broadband surface albedo
    lst : xr.DataArray
        Land Surface Temperature (Kelvin)
    emissivity : xr.DataArray
        Surface emissivity
    qa_mask : xr.DataArray
        Boolean mask (True = valid pixel, False = cloud/shadow/fill)

    Example
    -------
    >>> from ptjpl import LocalFileSource, LandsatImage
    >>> source = LocalFileSource("/path/to/landsat")
    >>> image = LandsatImage(source, "LC08_L2SP_042030_20200116_20200823_02_T1")
    >>> print(image.ndvi.mean())
    """

    def __init__(self, source: DataSource, scene_id: str, geometry=None):
        self._source = source
        self._scene_id = scene_id
        self._geometry = geometry
        self._parsed = parse_scene_id(scene_id)
        self._sensor = self._parsed["sensor"]
        self._band_names = LANDSAT_BAND_NAMES[self._sensor]

        # Cached bands (raw)
        self._bands: dict[str, xr.DataArray] = {}

    @property
    def scene_id(self) -> str:
        """Return the scene ID."""
        return self._scene_id

    @cached_property
    def metadata(self) -> dict[str, Any]:
        """
        Get scene metadata.

        Returns
        -------
        dict
            Metadata including: sensor, path, row, acquisition_date,
            landsat_version, scene_id, and source-provided metadata.
        """
        source_metadata = self._source.get_metadata(self._scene_id)
        return {**self._parsed, **source_metadata}

    @property
    def date(self) -> datetime:
        """Return the acquisition date."""
        return self._parsed["acquisition_date"]

    @property
    def doy(self) -> int:
        """Return the day of year."""
        return self.date.timetuple().tm_yday

    def _load_band(self, band_key: str) -> xr.DataArray:
        """Load a band from the source, with caching."""
        if band_key not in self._bands:
            band_name = self._band_names[band_key]
            # Pass geometry to source if supported
            if hasattr(self._source, 'load_band'):
                import inspect
                sig = inspect.signature(self._source.load_band)
                if 'geometry' in sig.parameters:
                    self._bands[band_key] = self._source.load_band(
                        self._scene_id, band_name, geometry=self._geometry
                    )
                else:
                    self._bands[band_key] = self._source.load_band(
                        self._scene_id, band_name
                    )
            else:
                self._bands[band_key] = self._source.load_band(
                    self._scene_id, band_name
                )
        return self._bands[band_key]

    def _scale_sr_band(self, da: xr.DataArray) -> xr.DataArray:
        """Scale surface reflectance band to 0-1 range if needed."""
        # Check if data is already scaled (values in 0-2 range indicate scaled data)
        # Raw Landsat C2 L2 DNs are typically 7000-50000 range
        max_val = float(da.max())
        if max_val < 2.0:
            # Already scaled to reflectance
            return da.clip(0.0, 1.0)
        else:
            # Apply scaling: DN * 0.0000275 - 0.2
            scaled = da.astype(np.float32) * SR_SCALE + SR_OFFSET
            return scaled.clip(0.0, 1.0)

    def _scale_st_band(self, da: xr.DataArray) -> xr.DataArray:
        """Scale surface temperature band to Kelvin if needed."""
        # Check if data is already scaled (values 200-400 K range indicate scaled)
        # Raw Landsat C2 L2 ST DNs are typically 20000-50000 range
        max_val = float(da.max())
        if max_val < 400:
            # Already scaled to Kelvin
            return da
        else:
            # Apply scaling: DN * 0.00341802 + 149.0
            return da.astype(np.float32) * ST_SCALE + ST_OFFSET

    @cached_property
    def blue(self) -> xr.DataArray:
        """Blue band surface reflectance (0-1)."""
        return self._scale_sr_band(self._load_band("blue"))

    @cached_property
    def green(self) -> xr.DataArray:
        """Green band surface reflectance (0-1)."""
        return self._scale_sr_band(self._load_band("green"))

    @cached_property
    def red(self) -> xr.DataArray:
        """Red band surface reflectance (0-1)."""
        return self._scale_sr_band(self._load_band("red"))

    @cached_property
    def nir(self) -> xr.DataArray:
        """NIR band surface reflectance (0-1)."""
        return self._scale_sr_band(self._load_band("nir"))

    @cached_property
    def swir1(self) -> xr.DataArray:
        """SWIR1 band surface reflectance (0-1)."""
        return self._scale_sr_band(self._load_band("swir1"))

    @cached_property
    def swir2(self) -> xr.DataArray:
        """SWIR2 band surface reflectance (0-1)."""
        return self._scale_sr_band(self._load_band("swir2"))

    @cached_property
    def lst(self) -> xr.DataArray:
        """
        Land Surface Temperature (Kelvin).

        Scaled from Collection 2 Level 2 thermal band.
        """
        return self._scale_st_band(self._load_band("thermal"))

    @cached_property
    def qa_pixel(self) -> xr.DataArray:
        """QA_PIXEL band (raw values)."""
        return self._load_band("qa_pixel")

    @cached_property
    def qa_mask(self) -> xr.DataArray:
        """
        Quality mask where True = valid pixel.

        Masks out:
            - Fill pixels (bit 0)
            - Dilated cloud (bit 1)
            - Cloud (bit 3)
            - Cloud shadow (bit 4)
        """
        qa = self.qa_pixel.astype(np.uint16)

        # Check for fill
        fill = (qa & QA_FILL_BIT) != 0

        # Check for clouds/shadows
        cloud = (qa & QA_CLOUD_BITS) != 0

        # Valid = not fill and not cloud
        valid = ~fill & ~cloud

        return valid

    @cached_property
    def snow_mask(self) -> xr.DataArray:
        """Snow mask where True = snow pixel."""
        qa = self.qa_pixel.astype(np.uint16)
        return (qa & QA_SNOW_BIT) != 0

    @cached_property
    def water_mask(self) -> xr.DataArray:
        """
        Water mask where True = water pixel.

        Uses NDWI (Normalized Difference Water Index) threshold.
        """
        # NDWI = (green - nir) / (green + nir)
        ndwi = (self.green - self.nir) / (self.green + self.nir + 1e-10)
        return ndwi > 0.0

    @cached_property
    def ndvi(self) -> xr.DataArray:
        """
        Normalized Difference Vegetation Index.

        Formula: NDVI = (NIR - RED) / (NIR + RED)
        Range: -1 to 1
        """
        nir = self.nir
        red = self.red
        ndvi = (nir - red) / (nir + red + 1e-10)
        return ndvi.clip(-1.0, 1.0)

    @cached_property
    def savi(self) -> xr.DataArray:
        """
        Soil-Adjusted Vegetation Index (PT-JPL formulation).

        Formula: SAVI = NDVI × 0.45 + 0.132
        """
        return xr.DataArray(
            model.savi(self.ndvi.values),
            coords=self.ndvi.coords,
            dims=self.ndvi.dims,
            attrs={"long_name": "Soil-Adjusted Vegetation Index", "units": ""},
        )

    @cached_property
    def fapar(self) -> xr.DataArray:
        """
        Fraction of Absorbed Photosynthetically Active Radiation.

        Formula: fAPAR = SAVI × 1.3632 - 0.048
        Range: 0 to 1
        """
        return xr.DataArray(
            model.fapar(self.savi.values),
            coords=self.ndvi.coords,
            dims=self.ndvi.dims,
            attrs={
                "long_name": "Fraction of Absorbed PAR",
                "units": "",
            },
        )

    @cached_property
    def fipar(self) -> xr.DataArray:
        """
        Fraction of Intercepted Photosynthetically Active Radiation.

        Formula: fIPAR = NDVI - 0.05
        Range: 0 to 1
        """
        return xr.DataArray(
            model.fipar(self.ndvi.values),
            coords=self.ndvi.coords,
            dims=self.ndvi.dims,
            attrs={
                "long_name": "Fraction of Intercepted PAR",
                "units": "",
            },
        )

    @cached_property
    def lai(self) -> xr.DataArray:
        """
        Leaf Area Index.

        Computed using Beer's Law from fIPAR.
        Formula: LAI = -ln(1 - fIPAR) / KPAR
        Units: m² m⁻²
        """
        return xr.DataArray(
            model.lai(self.ndvi.values, self.fipar.values),
            coords=self.ndvi.coords,
            dims=self.ndvi.dims,
            attrs={
                "long_name": "Leaf Area Index",
                "units": "m2 m-2",
            },
        )

    @cached_property
    def albedo(self) -> xr.DataArray:
        """
        Broadband surface albedo.

        Computed from visible and shortwave bands using empirical coefficients.
        Based on Liang (2001).
        """
        coeffs = ALBEDO_COEFFICIENTS[self._sensor]

        albedo = (
            coeffs["blue"] * self.blue
            + coeffs["green"] * self.green
            + coeffs["red"] * self.red
            + coeffs["nir"] * self.nir
            + coeffs["swir1"] * self.swir1
            + coeffs["swir2"] * self.swir2
            + coeffs["offset"]
        )

        return albedo.clip(0.0, 1.0).assign_attrs(
            long_name="Broadband Surface Albedo",
            units="",
        )

    @cached_property
    def emissivity(self) -> xr.DataArray:
        """
        Surface emissivity.

        Computed from NDVI using empirical relationship.
        Following Sobrino et al. (2004) and ASTER GED.
        """
        ndvi = self.ndvi.values

        # Emissivity varies with vegetation cover
        # Bare soil: ~0.96
        # Full vegetation: ~0.99
        # Mixed: interpolated based on fractional vegetation cover

        # Fractional vegetation cover from NDVI
        ndvi_min = 0.2
        ndvi_max = 0.86
        pv = np.clip((ndvi - ndvi_min) / (ndvi_max - ndvi_min), 0.0, 1.0) ** 2

        # Emissivity components
        emis_soil = 0.96
        emis_veg = 0.99

        # Cavity effect correction
        cavity = 0.005 * pv

        emissivity = emis_soil * (1 - pv) + emis_veg * pv + cavity

        return xr.DataArray(
            emissivity,
            coords=self.ndvi.coords,
            dims=self.ndvi.dims,
            attrs={
                "long_name": "Surface Emissivity",
                "units": "",
            },
        )

    def apply_mask(self, data: xr.DataArray) -> xr.DataArray:
        """
        Apply the QA mask to data, setting invalid pixels to NaN.

        Parameters
        ----------
        data : xr.DataArray
            Data to mask

        Returns
        -------
        xr.DataArray
            Masked data with NaN for cloud/shadow/fill pixels
        """
        return data.where(self.qa_mask)

    def get_hour_of_day(self) -> float:
        """
        Get the approximate hour of day for the scene.

        For Landsat, this is typically around 10:00-11:00 local solar time.
        If metadata includes exact time, use that; otherwise estimate from
        path (longitude).
        """
        if "scene_center_time" in self.metadata:
            time_str = self.metadata["scene_center_time"]
            # Parse time string (format varies)
            if ":" in str(time_str):
                parts = str(time_str).split(":")
                return float(parts[0]) + float(parts[1]) / 60.0

        # Default to approximate Landsat overpass time
        # Landsat crosses the equator at ~10:00 local time
        return 10.5

    def get_latitude(self) -> xr.DataArray:
        """
        Get latitude array for each pixel.

        Returns
        -------
        xr.DataArray
            Latitude values (degrees) for each pixel
        """
        # Check if coordinates already include latitude
        if "y" in self.ndvi.coords:
            y_coords = self.ndvi.coords["y"].values

            # Check if already in geographic coordinates
            if hasattr(self.ndvi, "rio") and self.ndvi.rio.crs is not None:
                crs = self.ndvi.rio.crs
                if crs.is_geographic:
                    # Y coordinates are already latitude
                    lat = np.broadcast_to(
                        y_coords[:, np.newaxis],
                        self.ndvi.shape,
                    )
                    return xr.DataArray(
                        lat,
                        coords=self.ndvi.coords,
                        dims=self.ndvi.dims,
                    )

        # If projected, need to transform coordinates
        # For now, use scene center latitude from metadata
        center_lat = self.metadata.get("center_lat")
        if center_lat is not None:
            return xr.DataArray(
                np.full(self.ndvi.shape, center_lat),
                coords=self.ndvi.coords,
                dims=self.ndvi.dims,
            )

        # Fall back to estimating from path/row
        # Rough approximation: row 30 ≈ 40°N, row decreases ~1° per row
        row = self._parsed["row"]
        estimated_lat = 60.0 - row * 0.7
        return xr.DataArray(
            np.full(self.ndvi.shape, estimated_lat),
            coords=self.ndvi.coords,
            dims=self.ndvi.dims,
        )

    def __repr__(self) -> str:
        return (
            f"LandsatImage({self._scene_id}, "
            f"sensor={self._sensor}, "
            f"date={self.date.strftime('%Y-%m-%d')})"
        )

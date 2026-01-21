"""
Abstract Base Class for Data Sources

This module defines the interface that all data sources must implement.
Data sources are responsible for loading Landsat imagery and metadata
from various backends (local files, STAC APIs, etc.).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import xarray as xr
    from shapely.geometry.base import BaseGeometry


class DataSource(ABC):
    """
    Abstract base class for Landsat data sources.

    Data sources provide a unified interface for loading Landsat imagery
    from different backends. Implementations must provide methods for:
    - Loading individual bands
    - Searching for scenes by location and date
    - Retrieving scene metadata

    All implementations should return xarray DataArrays with CRS and
    transform metadata attached via rioxarray.

    Example
    -------
    >>> class MySource(DataSource):
    ...     def load_band(self, scene_id, band_name):
    ...         # Load band data
    ...         return data
    ...
    ...     def search_scenes(self, geometry, start_date, end_date):
    ...         # Search for scenes
    ...         return scene_ids
    ...
    ...     def get_metadata(self, scene_id):
    ...         # Get metadata
    ...         return metadata
    """

    @abstractmethod
    def load_band(self, scene_id: str, band_name: str) -> xr.DataArray:
        """
        Load a single band for a Landsat scene.

        Parameters
        ----------
        scene_id : str
            Landsat scene identifier
        band_name : str
            Band name (e.g., "SR_B4", "ST_B10", "QA_PIXEL")

        Returns
        -------
        xr.DataArray
            Band data with CRS and transform metadata.
            Should have dimensions (y, x) and coordinates.

        Raises
        ------
        FileNotFoundError
            If the band file cannot be found
        ValueError
            If the scene_id or band_name is invalid
        """
        ...

    @abstractmethod
    def search_scenes(
        self,
        geometry: BaseGeometry,
        start_date: str,
        end_date: str,
        max_cloud_cover: float = 70.0,
    ) -> list[str]:
        """
        Search for Landsat scenes matching the criteria.

        Parameters
        ----------
        geometry : BaseGeometry
            Shapely geometry (Point, Polygon, etc.) defining the area of interest
        start_date : str
            Start date in ISO format (YYYY-MM-DD)
        end_date : str
            End date in ISO format (YYYY-MM-DD)
        max_cloud_cover : float, optional
            Maximum cloud cover percentage (0-100), default 70

        Returns
        -------
        list[str]
            List of scene IDs matching the search criteria,
            sorted by date (oldest first)

        Notes
        -----
        Implementations should filter by:
        - Spatial intersection with geometry
        - Date range (inclusive)
        - Cloud cover threshold
        - Valid processing level (L2SP for thermal, or L2SR for reflectance-only)
        """
        ...

    @abstractmethod
    def get_metadata(self, scene_id: str) -> dict:
        """
        Get metadata for a Landsat scene.

        Parameters
        ----------
        scene_id : str
            Landsat scene identifier

        Returns
        -------
        dict
            Metadata dictionary. Should include at minimum:
            - cloud_cover: float (percentage)
            - sun_elevation: float (degrees)
            - sun_azimuth: float (degrees)

            May also include:
            - scene_center_time: str (HH:MM:SS)
            - center_lat: float (degrees)
            - center_lon: float (degrees)
            - processing_level: str

        Raises
        ------
        ValueError
            If the scene_id is not found
        """
        ...

    def load_bands(
        self,
        scene_id: str,
        band_names: list[str],
    ) -> dict[str, xr.DataArray]:
        """
        Load multiple bands for a scene.

        This is a convenience method that calls load_band for each band.
        Subclasses may override this for more efficient batch loading.

        Parameters
        ----------
        scene_id : str
            Landsat scene identifier
        band_names : list[str]
            List of band names to load

        Returns
        -------
        dict[str, xr.DataArray]
            Dictionary mapping band names to DataArrays
        """
        return {name: self.load_band(scene_id, name) for name in band_names}

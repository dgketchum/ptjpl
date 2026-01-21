"""
STAC API Data Source

Load Landsat imagery from STAC-compliant catalogs such as
Microsoft Planetary Computer, Element 84, etc.
"""

from __future__ import annotations

import warnings
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np
import xarray as xr

from ptjpl.sources.base import DataSource

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

# Optional imports
try:
    import pystac_client
    import planetary_computer
    import stackstac
except ImportError as e:
    _import_error = e
else:
    _import_error = None


# Minimum bounds size in degrees (~500m buffer ensures we get data)
MIN_BOUNDS_SIZE = 0.005


class STACSource(DataSource):
    """
    Load Landsat imagery from a STAC API.

    This source uses pystac-client to search for scenes and stackstac
    to load band data efficiently.

    Parameters
    ----------
    catalog_url : str
        URL of the STAC catalog API endpoint
    collection : str, optional
        STAC collection ID, default "landsat-c2-l2"
    sign_urls : bool, optional
        Whether to sign URLs for authenticated access (e.g., Planetary Computer).
        Default: auto-detect based on URL.

    Example
    -------
    >>> source = STACSource(
    ...     catalog_url="https://planetarycomputer.microsoft.com/api/stac/v1",
    ...     collection="landsat-c2-l2"
    ... )
    >>> scenes = source.search_scenes(geometry, "2020-01-01", "2020-12-31")
    >>> band = source.load_band(scenes[0], "red", geometry=my_polygon)
    """

    # Band name mappings for different Landsat sensors
    # Maps generic names and local file names to STAC asset names
    BAND_MAPPING = {
        'LANDSAT_5': {
            # Generic names
            'blue': 'blue', 'green': 'green', 'red': 'red',
            'nir': 'nir08', 'swir1': 'swir16', 'swir2': 'swir22',
            'thermal': 'lwir', 'qa_pixel': 'qa_pixel', 'qa_radsat': 'qa_radsat',
            # Local file names (Landsat C2 L2)
            'sr_b1': 'blue', 'sr_b2': 'green', 'sr_b3': 'red',
            'sr_b4': 'nir08', 'sr_b5': 'swir16', 'sr_b7': 'swir22',
            'st_b6': 'lwir',
        },
        'LANDSAT_7': {
            # Generic names
            'blue': 'blue', 'green': 'green', 'red': 'red',
            'nir': 'nir08', 'swir1': 'swir16', 'swir2': 'swir22',
            'thermal': 'lwir', 'qa_pixel': 'qa_pixel', 'qa_radsat': 'qa_radsat',
            # Local file names (Landsat C2 L2)
            'sr_b1': 'blue', 'sr_b2': 'green', 'sr_b3': 'red',
            'sr_b4': 'nir08', 'sr_b5': 'swir16', 'sr_b7': 'swir22',
            'st_b6': 'lwir',
        },
        'LANDSAT_8': {
            # Generic names
            'blue': 'blue', 'green': 'green', 'red': 'red',
            'nir': 'nir08', 'swir1': 'swir16', 'swir2': 'swir22',
            'thermal': 'lwir11', 'qa_pixel': 'qa_pixel', 'qa_radsat': 'qa_radsat',
            # Local file names (Landsat C2 L2)
            'sr_b2': 'blue', 'sr_b3': 'green', 'sr_b4': 'red',
            'sr_b5': 'nir08', 'sr_b6': 'swir16', 'sr_b7': 'swir22',
            'st_b10': 'lwir11',
        },
        'LANDSAT_9': {
            # Generic names
            'blue': 'blue', 'green': 'green', 'red': 'red',
            'nir': 'nir08', 'swir1': 'swir16', 'swir2': 'swir22',
            'thermal': 'lwir11', 'qa_pixel': 'qa_pixel', 'qa_radsat': 'qa_radsat',
            # Local file names (Landsat C2 L2)
            'sr_b2': 'blue', 'sr_b3': 'green', 'sr_b4': 'red',
            'sr_b5': 'nir08', 'sr_b6': 'swir16', 'sr_b7': 'swir22',
            'st_b10': 'lwir11',
        },
    }

    def __init__(
        self,
        catalog_url: str = 'https://planetarycomputer.microsoft.com/api/stac/v1',
        collection: str = "landsat-c2-l2",
        sign_urls: Optional[bool] = None,
    ):
        if _import_error is not None:
            raise ImportError(
                "STAC dependencies not installed. Install with: "
                "pip install pystac-client planetary-computer stackstac"
            ) from _import_error

        self.catalog_url = catalog_url
        self.collection = collection

        # Auto-detect Planetary Computer
        self.is_planetary_computer = 'planetarycomputer' in catalog_url
        if sign_urls is None:
            self.sign_urls = self.is_planetary_computer
        else:
            self.sign_urls = sign_urls

        # Initialize STAC client
        self.client = pystac_client.Client.open(catalog_url)

        # Cache for items
        self._item_cache: Dict[str, Any] = {}

    def _get_item(self, scene_id: str) -> Any:
        """Get STAC item by ID, with caching."""
        if scene_id not in self._item_cache:
            search = self.client.search(
                collections=[self.collection],
                ids=[scene_id],
            )
            items = list(search.items())
            if not items:
                raise ValueError(f"Scene not found: {scene_id}")

            item = items[0]

            # Sign URLs if needed
            if self.sign_urls:
                item = planetary_computer.sign(item)

            self._item_cache[scene_id] = item

        return self._item_cache[scene_id]

    def _get_spacecraft_from_item(self, item: Any) -> str:
        """Extract spacecraft ID from STAC item."""
        platform = item.properties.get('platform', '').upper()
        if 'LANDSAT-9' in platform or 'LANDSAT_9' in platform:
            return 'LANDSAT_9'
        elif 'LANDSAT-8' in platform or 'LANDSAT_8' in platform:
            return 'LANDSAT_8'
        elif 'LANDSAT-7' in platform or 'LANDSAT_7' in platform:
            return 'LANDSAT_7'
        elif 'LANDSAT-5' in platform or 'LANDSAT_5' in platform:
            return 'LANDSAT_5'
        else:
            return 'LANDSAT_8'  # Default fallback

    def _resolve_band_name(self, spacecraft: str, band_name: str) -> str:
        """Resolve generic band names to STAC asset names."""
        band_lower = band_name.lower()

        if spacecraft in self.BAND_MAPPING:
            if band_lower in self.BAND_MAPPING[spacecraft]:
                return self.BAND_MAPPING[spacecraft][band_lower]

        # Check if it's already a valid STAC band name
        stac_names = {'blue', 'green', 'red', 'nir08', 'swir16', 'swir22',
                      'lwir', 'lwir11', 'qa_pixel', 'qa_radsat'}
        if band_lower in stac_names:
            return band_lower

        return band_name

    def _ensure_min_bounds(self, bounds: tuple) -> tuple:
        """Ensure bounds are at least MIN_BOUNDS_SIZE in each dimension.

        stackstac can return empty arrays for very small bounds, so we
        buffer small geometries to ensure we get data.
        """
        minx, miny, maxx, maxy = bounds
        width = maxx - minx
        height = maxy - miny

        # Expand bounds if too small
        if width < MIN_BOUNDS_SIZE:
            pad = (MIN_BOUNDS_SIZE - width) / 2
            minx -= pad
            maxx += pad
        if height < MIN_BOUNDS_SIZE:
            pad = (MIN_BOUNDS_SIZE - height) / 2
            miny -= pad
            maxy += pad

        return (minx, miny, maxx, maxy)

    def load_band(
        self,
        scene_id: str,
        band_name: str,
        geometry: Optional[BaseGeometry] = None,
    ) -> xr.DataArray:
        """
        Load a single band from STAC using stackstac.

        Parameters
        ----------
        scene_id : str
            STAC item ID
        band_name : str
            Band name (generic or STAC asset name)
        geometry : BaseGeometry, optional
            If provided, clip to geometry's bounding box

        Returns
        -------
        xr.DataArray
            Band data with spatial coordinates and CRS
        """
        item = self._get_item(scene_id)
        spacecraft = self._get_spacecraft_from_item(item)
        resolved_band = self._resolve_band_name(spacecraft, band_name)

        # Get bounds for clipping (in lat/lon), ensuring minimum size
        bounds = None
        if geometry is not None:
            bounds = self._ensure_min_bounds(geometry.bounds)

        # Use stackstac to load the band
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            da = stackstac.stack(
                [item],
                assets=[resolved_band],
                bounds=bounds,
                epsg=4326,  # Output in WGS84 to match input bounds
                resolution=0.00027,  # ~30m in degrees at mid-latitudes
                chunksize=512,
            )

        # stackstac returns (time, band, y, x), squeeze to (y, x)
        da = da.squeeze(['time', 'band'], drop=True)

        # Compute to load data into memory (avoids dask overhead for small areas)
        da = da.compute()

        return da

    def load_bands(
        self,
        scene_id: str,
        band_names: List[str],
        geometry: Optional[BaseGeometry] = None,
    ) -> xr.Dataset:
        """
        Load multiple bands for a scene from STAC.

        Parameters
        ----------
        scene_id : str
            STAC item ID
        band_names : list of str
            Band names to load
        geometry : BaseGeometry, optional
            If provided, clip to geometry's bounding box

        Returns
        -------
        xr.Dataset
            Dataset with each band as a variable
        """
        item = self._get_item(scene_id)
        spacecraft = self._get_spacecraft_from_item(item)

        # Resolve all band names
        resolved_bands = [
            self._resolve_band_name(spacecraft, bn) for bn in band_names
        ]

        # Get bounds for clipping, ensuring minimum size
        bounds = None
        if geometry is not None:
            bounds = self._ensure_min_bounds(geometry.bounds)

        # Use stackstac to load all bands at once
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            da = stackstac.stack(
                [item],
                assets=resolved_bands,
                bounds=bounds,
                epsg=4326,
                resolution=0.00027,
                chunksize=512,
            )

        # Convert to dataset and compute
        da = da.squeeze('time', drop=True).compute()

        # Create dataset with original band names
        data_vars = {}
        for orig_name, resolved_name in zip(band_names, resolved_bands):
            band_da = da.sel(band=resolved_name)
            data_vars[orig_name] = band_da.drop_vars('band')

        return xr.Dataset(data_vars)

    def search_scenes(
        self,
        geometry: BaseGeometry,
        start_date: str,
        end_date: str,
        max_cloud_cover: float = 70.0,
    ) -> List[str]:
        """
        Search for Landsat scenes in STAC catalog.

        Parameters
        ----------
        geometry : BaseGeometry
            Area of interest
        start_date : str
            Start date in 'YYYY-MM-DD' format
        end_date : str
            End date in 'YYYY-MM-DD' format
        max_cloud_cover : float
            Maximum cloud cover percentage (0-100)

        Returns
        -------
        list of str
            STAC item IDs matching the criteria, sorted by date
        """
        from shapely.geometry import mapping

        # Convert geometry to GeoJSON for STAC
        geojson = mapping(geometry)

        # Build date range
        datetime_range = f"{start_date}/{end_date}"

        # Search STAC catalog
        search = self.client.search(
            collections=[self.collection],
            intersects=geojson,
            datetime=datetime_range,
            query={
                'eo:cloud_cover': {'lt': max_cloud_cover},
            },
        )

        # Collect and sort results
        items = list(search.items())
        items.sort(key=lambda x: x.datetime)

        return [item.id for item in items]

    def get_metadata(self, scene_id: str) -> Dict[str, Any]:
        """
        Get metadata for a scene from STAC.

        Parameters
        ----------
        scene_id : str
            STAC item ID

        Returns
        -------
        dict
            Scene metadata
        """
        item = self._get_item(scene_id)

        metadata = {
            'scene_id': scene_id,
            'spacecraft_id': self._get_spacecraft_from_item(item),
            'acquisition_date': item.datetime,
            'cloud_cover': item.properties.get('eo:cloud_cover'),
            'sun_elevation': item.properties.get('view:sun_elevation'),
            'sun_azimuth': item.properties.get('view:sun_azimuth'),
            'path': item.properties.get('landsat:wrs_path'),
            'row': item.properties.get('landsat:wrs_row'),
        }

        if metadata['acquisition_date']:
            metadata['year'] = metadata['acquisition_date'].year
            metadata['doy'] = metadata['acquisition_date'].timetuple().tm_yday

        return metadata


class PlanetaryComputerSource(STACSource):
    """
    Convenience class for Microsoft Planetary Computer.

    Example
    -------
    >>> source = PlanetaryComputerSource()
    >>> scenes = source.search_scenes(geometry, "2020-01-01", "2020-12-31")
    """

    def __init__(self, collection: str = "landsat-c2-l2"):
        super().__init__(
            catalog_url="https://planetarycomputer.microsoft.com/api/stac/v1",
            collection=collection,
            sign_urls=True,
        )

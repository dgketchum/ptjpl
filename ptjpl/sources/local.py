"""
Local File Data Source

Load Landsat imagery from local GeoTIFF files.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import rioxarray  # noqa: F401 - needed for rio accessor
import xarray as xr

from ptjpl.sources.base import DataSource

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry


class LocalFileSource(DataSource):
    """
    Load Landsat imagery from local GeoTIFF files.

    This source expects a directory structure where each scene is a
    subdirectory containing band files as GeoTIFFs.

    Expected directory structure (flexible):
    ```
    base_path/
    ├── LC08_L2SP_042030_20200116_20200823_02_T1/
    │   ├── LC08_L2SP_042030_20200116_20200823_02_T1_SR_B2.TIF
    │   ├── LC08_L2SP_042030_20200116_20200823_02_T1_SR_B3.TIF
    │   ├── LC08_L2SP_042030_20200116_20200823_02_T1_SR_B4.TIF
    │   ├── LC08_L2SP_042030_20200116_20200823_02_T1_SR_B5.TIF
    │   ├── LC08_L2SP_042030_20200116_20200823_02_T1_SR_B6.TIF
    │   ├── LC08_L2SP_042030_20200116_20200823_02_T1_SR_B7.TIF
    │   ├── LC08_L2SP_042030_20200116_20200823_02_T1_ST_B10.TIF
    │   ├── LC08_L2SP_042030_20200116_20200823_02_T1_QA_PIXEL.TIF
    │   └── LC08_L2SP_042030_20200116_20200823_02_T1_MTL.json
    └── ...
    ```

    Or flat structure:
    ```
    base_path/
    ├── LC08_L2SP_042030_20200116_20200823_02_T1_SR_B2.TIF
    ├── LC08_L2SP_042030_20200116_20200823_02_T1_SR_B3.TIF
    └── ...
    ```

    Parameters
    ----------
    base_path : str or Path
        Base directory containing Landsat scene directories or files

    Example
    -------
    >>> source = LocalFileSource("/data/landsat")
    >>> scenes = source.search_scenes(geometry, "2020-01-01", "2020-12-31")
    >>> band = source.load_band(scenes[0], "SR_B4")
    """

    def __init__(self, base_path: str | Path):
        self.base_path = Path(base_path)
        if not self.base_path.exists():
            raise FileNotFoundError(f"Base path does not exist: {self.base_path}")

        # Cache for scene paths
        self._scene_paths: dict[str, Path] = {}
        self._scan_directory()

    def _scan_directory(self) -> None:
        """Scan the base directory to find scene files."""
        # Pattern for Landsat Collection 2 scene IDs
        scene_pattern = re.compile(
            r"^(L[CETM]0[45789])_L2[A-Z]{2}_(\d{6})_(\d{8})_(\d{8})_02_T[12]$"
        )

        # Check for subdirectory structure
        for item in self.base_path.iterdir():
            if item.is_dir() and scene_pattern.match(item.name):
                self._scene_paths[item.name] = item

        # If no subdirectories found, check for flat structure
        if not self._scene_paths:
            # Look for TIF files and extract scene IDs
            for tif_file in self.base_path.glob("*.TIF"):
                # Extract scene ID from filename
                # e.g., LC08_L2SP_042030_20200116_20200823_02_T1_SR_B4.TIF
                parts = tif_file.stem.rsplit("_", 2)
                if len(parts) >= 2:
                    scene_id = "_".join(parts[:-1])
                    if scene_pattern.match(scene_id.rsplit("_", 1)[0]):
                        # Remove band suffix to get scene ID
                        scene_id = "_".join(tif_file.stem.rsplit("_", 1)[:-1])
                        if scene_id not in self._scene_paths:
                            self._scene_paths[scene_id] = self.base_path

    def _find_band_file(self, scene_id: str, band_name: str) -> Path:
        """Find the file path for a specific band."""
        if scene_id not in self._scene_paths:
            raise ValueError(f"Scene not found: {scene_id}")

        scene_path = self._scene_paths[scene_id]

        # Try various naming conventions
        patterns = [
            f"{scene_id}_{band_name}.TIF",
            f"{scene_id}_{band_name}.tif",
            f"{scene_id}_{band_name.upper()}.TIF",
            f"{scene_id}_{band_name.lower()}.tif",
            f"{band_name}.TIF",
            f"{band_name}.tif",
        ]

        for pattern in patterns:
            if scene_path.is_dir():
                band_path = scene_path / pattern
            else:
                band_path = scene_path / pattern

            if band_path.exists():
                return band_path

        # Try glob as fallback
        if scene_path.is_dir():
            matches = list(scene_path.glob(f"*{band_name}*.[Tt][Ii][Ff]"))
        else:
            matches = list(scene_path.glob(f"*{scene_id}*{band_name}*.[Tt][Ii][Ff]"))

        if matches:
            return matches[0]

        raise FileNotFoundError(
            f"Band file not found: {scene_id}/{band_name} in {scene_path}"
        )

    def load_band(self, scene_id: str, band_name: str) -> xr.DataArray:
        """
        Load a single band from local GeoTIFF file.

        Parameters
        ----------
        scene_id : str
            Landsat scene identifier
        band_name : str
            Band name (e.g., "SR_B4", "ST_B10", "QA_PIXEL")

        Returns
        -------
        xr.DataArray
            Band data with CRS and transform metadata
        """
        band_path = self._find_band_file(scene_id, band_name)

        # Load using rioxarray
        data = xr.open_dataarray(band_path, engine="rasterio")

        # Squeeze out band dimension if present (single band files)
        if "band" in data.dims and data.sizes["band"] == 1:
            data = data.squeeze("band", drop=True)

        return data

    def search_scenes(
        self,
        geometry: BaseGeometry,
        start_date: str,
        end_date: str,
        max_cloud_cover: float = 70.0,
    ) -> list[str]:
        """
        Search for scenes in the local directory.

        For local files, this filters by date range only (no spatial filtering
        or cloud cover filtering without metadata files).

        Parameters
        ----------
        geometry : BaseGeometry
            Ignored for local source (would require reading all files)
        start_date : str
            Start date in ISO format (YYYY-MM-DD)
        end_date : str
            End date in ISO format (YYYY-MM-DD)
        max_cloud_cover : float, optional
            Maximum cloud cover percentage (requires metadata files)

        Returns
        -------
        list[str]
            List of scene IDs matching the date range
        """
        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")

        matching_scenes = []

        for scene_id in self._scene_paths:
            # Parse date from scene ID
            # Format: LC08_L2SP_042030_20200116_20200823_02_T1
            parts = scene_id.split("_")
            if len(parts) >= 4:
                date_str = parts[3]
                try:
                    scene_date = datetime.strptime(date_str, "%Y%m%d")
                    if start <= scene_date <= end:
                        # Check cloud cover if metadata available
                        if max_cloud_cover < 100:
                            metadata = self.get_metadata(scene_id)
                            if metadata.get("cloud_cover", 0) <= max_cloud_cover:
                                matching_scenes.append((scene_date, scene_id))
                            continue
                        matching_scenes.append((scene_date, scene_id))
                except ValueError:
                    continue

        # Sort by date and return just scene IDs
        matching_scenes.sort(key=lambda x: x[0])
        return [scene_id for _, scene_id in matching_scenes]

    def get_metadata(self, scene_id: str) -> dict:
        """
        Get metadata for a scene from MTL file.

        Parameters
        ----------
        scene_id : str
            Landsat scene identifier

        Returns
        -------
        dict
            Metadata dictionary
        """
        if scene_id not in self._scene_paths:
            raise ValueError(f"Scene not found: {scene_id}")

        scene_path = self._scene_paths[scene_id]
        metadata: dict = {}

        # Look for MTL.json file
        mtl_patterns = [
            f"{scene_id}_MTL.json",
            f"{scene_id}_MTL.JSON",
            "MTL.json",
        ]

        mtl_path = None
        for pattern in mtl_patterns:
            if scene_path.is_dir():
                candidate = scene_path / pattern
            else:
                candidate = scene_path / pattern

            if candidate.exists():
                mtl_path = candidate
                break

        if mtl_path is not None:
            with open(mtl_path) as f:
                mtl_data = json.load(f)

            # Extract relevant metadata
            # The structure varies; try common paths
            image_attrs = mtl_data.get("LANDSAT_METADATA_FILE", mtl_data)

            if "IMAGE_ATTRIBUTES" in image_attrs:
                img_attrs = image_attrs["IMAGE_ATTRIBUTES"]
                metadata["cloud_cover"] = img_attrs.get(
                    "CLOUD_COVER_LAND", img_attrs.get("CLOUD_COVER", 0)
                )
                metadata["sun_elevation"] = img_attrs.get("SUN_ELEVATION", 45.0)
                metadata["sun_azimuth"] = img_attrs.get("SUN_AZIMUTH", 135.0)

            if "PROJECTION_ATTRIBUTES" in image_attrs:
                proj_attrs = image_attrs["PROJECTION_ATTRIBUTES"]
                # Calculate center lat/lon from corners
                corners_lat = [
                    proj_attrs.get(f"CORNER_{c}_LAT_PRODUCT", 0)
                    for c in ["UL", "UR", "LL", "LR"]
                ]
                corners_lon = [
                    proj_attrs.get(f"CORNER_{c}_LON_PRODUCT", 0)
                    for c in ["UL", "UR", "LL", "LR"]
                ]
                if all(corners_lat) and all(corners_lon):
                    metadata["center_lat"] = sum(corners_lat) / 4
                    metadata["center_lon"] = sum(corners_lon) / 4

        # Set defaults if not found
        metadata.setdefault("cloud_cover", 0.0)
        metadata.setdefault("sun_elevation", 45.0)
        metadata.setdefault("sun_azimuth", 135.0)

        return metadata

    def list_scenes(self) -> list[str]:
        """List all available scene IDs."""
        return list(self._scene_paths.keys())

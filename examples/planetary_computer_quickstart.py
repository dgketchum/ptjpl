#!/usr/bin/env python3
"""
PT-JPL Quick Start with Microsoft Planetary Computer

This example demonstrates how to:
1. Connect to Planetary Computer's STAC API
2. Search for Landsat scenes over a point of interest
3. Compute PT-JPL ET fraction for a scene
4. Extract values at a specific location

Requirements:
    pip install ptjpl planetary-computer pystac-client

Usage:
    python planetary_computer_quickstart.py
"""

from datetime import datetime


def main():
    # Import ptjpl components
    from ptjpl.api import compute_etf
    from ptjpl.image import LandsatImage
    from ptjpl.sources.stac import PlanetaryComputerSource

    # Shapely for geometry
    from shapely.geometry import Point

    # =========================================================================
    # 1. Define area of interest
    # =========================================================================

    # Crane flux tower site, Oregon (irrigated alfalfa)
    lon, lat = -118.6141, 43.4174
    point = Point(lon, lat)

    print(f"Site: Crane, OR ({lat:.4f}°N, {lon:.4f}°W)")
    print("=" * 50)

    # =========================================================================
    # 2. Connect to Planetary Computer
    # =========================================================================

    print("\nConnecting to Planetary Computer STAC API...")
    source = PlanetaryComputerSource()
    print("  Connected!")

    # =========================================================================
    # 3. Search for Landsat scenes
    # =========================================================================

    print("\nSearching for Landsat scenes...")
    scenes = source.search_scenes(
        geometry=point.buffer(0.01),  # Small buffer around point
        start_date="2020-07-01",
        end_date="2020-07-31",
        max_cloud_cover=30,
    )

    print(f"  Found {len(scenes)} scenes")
    for scene_id in scenes[:5]:
        print(f"    - {scene_id}")

    if not scenes:
        print("No scenes found. Try a different date range or location.")
        return

    # =========================================================================
    # 4. Load a scene and compute ETf
    # =========================================================================

    scene_id = scenes[0]
    print(f"\nLoading scene: {scene_id}")

    image = LandsatImage(source, scene_id)
    print(f"  Sensor: {image.metadata['sensor']}")
    print(f"  Date: {image.date}")
    print(f"  Path/Row: {image.metadata['path']}/{image.metadata['row']}")

    print("\nComputing derived products...")
    print(f"  NDVI range: [{float(image.ndvi.min()):.3f}, {float(image.ndvi.max()):.3f}]")
    print(f"  LST range: [{float(image.lst.min()):.1f}, {float(image.lst.max()):.1f}] K")
    print(f"  Albedo range: [{float(image.albedo.min()):.3f}, {float(image.albedo.max()):.3f}]")

    print("\nRunning PT-JPL algorithm...")

    # Simple meteorology estimate (in practice, use GridMET)
    meteorology = {
        "ta_c": 28.0,  # Air temperature (Celsius)
        "rh": 0.35,    # Relative humidity
        "sw_in": 850.0,  # Shortwave radiation (W/m²)
    }

    etf = compute_etf(image, meteorology=meteorology)

    # Mask to valid pixels only
    etf_masked = etf.where(image.qa_mask)

    print(f"  ETf range: [{float(etf_masked.min()):.3f}, {float(etf_masked.max()):.3f}]")
    print(f"  ETf mean: {float(etf_masked.mean()):.3f}")

    # =========================================================================
    # 5. Extract value at point
    # =========================================================================

    print(f"\nExtracting value at ({lat:.4f}°N, {lon:.4f}°W)...")

    # Get value at point
    etf_at_point = etf.sel(x=lon, y=lat, method="nearest").values.item()
    ndvi_at_point = image.ndvi.sel(x=lon, y=lat, method="nearest").values.item()
    lst_at_point = image.lst.sel(x=lon, y=lat, method="nearest").values.item()

    print(f"  NDVI: {ndvi_at_point:.3f}")
    print(f"  LST: {lst_at_point:.1f} K ({lst_at_point - 273.15:.1f} °C)")
    print(f"  ETf: {etf_at_point:.3f}")

    # =========================================================================
    # 6. Summary
    # =========================================================================

    print("\n" + "=" * 50)
    print("Summary")
    print("=" * 50)
    print(f"Scene: {scene_id}")
    print(f"Date: {image.date.strftime('%Y-%m-%d')}")
    print(f"ET Fraction at site: {etf_at_point:.3f}")
    print(f"  (Interpretation: {etf_at_point*100:.0f}% of potential ET)")

    return {
        "scene_id": scene_id,
        "date": image.date,
        "etf": etf_at_point,
        "ndvi": ndvi_at_point,
        "lst_k": lst_at_point,
    }


if __name__ == "__main__":
    result = main()

#!/usr/bin/env python3
"""
Crane Site Validation: Test PT-JPL algorithm against known EE results.

This script downloads Landsat imagery from Planetary Computer for the Crane
flux site (S2) and compares computed ETf values against known OpenET results.

The Crane site is an irrigated alfalfa field in Oregon (Path 043, Row 030).
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Test fixtures path
FIXTURES_DIR = Path(__file__).parent.parent / 'tests' / 'fixtures' / 'crane'

# Known ETf values from OpenET/EE PT-JPL for mid-summer 2020
# Extracted from: ptjpl_etf_S2_irr_2020.csv
# Format: (short_scene_id, expected_etf)
VALIDATION_SCENES = [
    ('LC08_043030_20200701', 0.8349),  # July 1
    ('LC08_043030_20200717', 0.4875),  # July 17
    ('LC08_043030_20200802', 0.6906),  # Aug 2
    ('LC08_043030_20200818', 0.5922),  # Aug 18
]

# Crane site approximate location (from flux_fields.shp converted to WGS84)
CRANE_LON = -118.6141
CRANE_LAT = 43.4174


def load_crane_geometry():
    """Load Crane site geometry from shapefile."""
    shp_path = FIXTURES_DIR / 'flux_fields.shp'
    if shp_path.exists():
        gdf = gpd.read_file(shp_path)
        # Convert to WGS84
        gdf = gdf.to_crs('EPSG:4326')
        # Get first geometry
        geom = gdf.geometry.iloc[0]
        if geom.geom_type == 'Point':
            # Buffer the point to create an area
            return geom.buffer(0.005)  # ~500m buffer
        return geom
    else:
        # Fallback to known coordinates
        print(f"Shapefile not found at {shp_path}, using known coordinates")
        return Point(CRANE_LON, CRANE_LAT).buffer(0.005)


def search_scene_on_mpc(source, short_id: str, geometry) -> str:
    """Search for a specific scene on MPC and return full STAC ID."""
    parts = short_id.split('_')
    sensor = parts[0]
    date = parts[2]

    # Format date for search
    year = date[:4]
    month = date[4:6]
    day = date[6:8]
    date_str = f"{year}-{month}-{day}"

    # Search for scenes on that date
    scene_ids = source.search_scenes(
        geometry=geometry,
        start_date=date_str,
        end_date=date_str,
        max_cloud_cover=100,  # Accept any cloud cover for validation
    )

    # Find matching sensor
    for sid in scene_ids:
        if sid.startswith(sensor):
            return sid

    return None


def run_validation(use_gridmet: bool = True):
    """Run validation against known ETf values.

    Parameters
    ----------
    use_gridmet : bool
        If True, fetch actual meteorology from GridMET.
        If False, use hardcoded estimates.
    """
    # Import here to allow script to show errors if not installed
    from ptjpl import STACSource, LandsatImage
    from ptjpl.api import compute_etf
    from ptjpl.ancillary.gridmet import GridMETSource

    print("=" * 70)
    print("PT-JPL Crane Site Validation")
    print("=" * 70)

    # Load geometry
    print("\nLoading Crane site geometry...")
    geometry = load_crane_geometry()
    print(f"  Geometry bounds: {geometry.bounds}")

    # Initialize GridMET if requested
    gridmet = None
    if use_gridmet:
        print("\nInitializing GridMET connection...")
        gridmet = GridMETSource()
        print("  GridMET ready")

    # Connect to MPC
    print("\nConnecting to Planetary Computer...")
    source = STACSource()

    # Process each validation scene
    results = []

    for short_id, expected_etf in VALIDATION_SCENES:
        print(f"\n{'=' * 50}")
        print(f"Processing: {short_id}")
        print(f"Expected ETf (OpenET): {expected_etf:.4f}")

        # Find scene on MPC
        scene_id = search_scene_on_mpc(source, short_id, geometry)

        if scene_id is None:
            print(f"  WARNING: Scene not found on MPC")
            results.append({
                'short_id': short_id,
                'scene_id': None,
                'expected_etf': expected_etf,
                'computed_etf': None,
                'difference': None,
                'status': 'NOT_FOUND'
            })
            continue

        print(f"  STAC ID: {scene_id}")

        try:
            # Create LandsatImage with geometry for clipping
            image = LandsatImage(
                source=source,
                scene_id=scene_id,
                geometry=geometry,
            )

            print(f"  Date: {image.date}")
            print(f"  Sensor: {image._sensor}")

            # Compute NDVI
            ndvi = image.ndvi
            ndvi_mean = float(np.nanmean(ndvi.values))
            print(f"  NDVI mean: {ndvi_mean:.4f}")

            # Get meteorology
            if gridmet is not None:
                # Fetch actual meteorology from GridMET
                met = gridmet.get_daily_meteorology(
                    lon=CRANE_LON,
                    lat=CRANE_LAT,
                    date=image.date,
                )
                meteorology = {
                    'ta_c': met['ta_c'],
                    'ea_kpa': met['ea_kpa'],
                    'sw_in': met['srad'],
                    'rh': met['rh'],
                }
                print(f"  GridMET Ta: {met['ta_c']:.1f}°C, RH: {met['rh']:.2f}, SWin: {met['srad']:.0f} W/m²")
            else:
                # Use simple meteorology estimate for validation
                meteorology = {
                    'ta_c': 28.0,   # Approximate summer air temp
                    'rh': 0.35,    # Approximate summer RH
                    'sw_in': 850.0,  # Approximate summer radiation
                }
                print(f"  Using estimated meteorology")

            etf = compute_etf(image, meteorology=meteorology)

            # Apply cloud mask
            etf_masked = etf.where(image.qa_mask)

            # Get mean ETf for the site
            etf_mean = float(np.nanmean(etf_masked.values))
            print(f"  Computed ETf: {etf_mean:.4f}")

            # Compare
            diff = etf_mean - expected_etf
            pct_diff = (diff / expected_etf) * 100 if expected_etf != 0 else 0
            print(f"  Difference: {diff:+.4f} ({pct_diff:+.1f}%)")

            status = 'PASS' if abs(pct_diff) < 15 else 'FAIL'
            print(f"  Status: {status}")

            results.append({
                'short_id': short_id,
                'scene_id': scene_id,
                'expected_etf': expected_etf,
                'computed_etf': etf_mean,
                'difference': diff,
                'pct_diff': pct_diff,
                'ndvi_mean': ndvi_mean,
                'status': status
            })

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                'short_id': short_id,
                'scene_id': scene_id,
                'expected_etf': expected_etf,
                'computed_etf': None,
                'difference': None,
                'status': f'ERROR: {e}'
            })

    # Summary
    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)

    df = pd.DataFrame(results)
    print(df.to_string(index=False))

    # Statistics
    valid = df[df['computed_etf'].notna()]
    if len(valid) > 0:
        print(f"\nMean absolute difference: {valid['difference'].abs().mean():.4f}")
        print(f"Mean percent difference: {valid['pct_diff'].abs().mean():.1f}%")
        print(f"Pass rate: {(valid['status'] == 'PASS').sum()}/{len(valid)}")

    return df


if __name__ == '__main__':
    run_validation()

#!/usr/bin/env python3
"""
Crane Site Validation Workflow

This script validates the ptjpl package against known ET fraction values
from OpenET (Earth Engine-based) for the Crane flux tower site in Oregon.

Site Info:
    - Location: Crane, Oregon (irrigated alfalfa)
    - Coordinates: -118.6141°, 43.4174° (WGS84)
    - Landsat Path/Row: 043/030
    - Field ID: S2

The validation compares computed ETf values from this package against
ETf values extracted from OpenET's PT-JPL implementation.

Requirements:
    pip install ptjpl geopandas pandas planetary-computer pystac-client

Usage:
    python crane_validation.py

    # Or with specific scenes:
    python crane_validation.py --scenes LC08_043030_20200701 LC08_043030_20200717
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


def load_crane_geometry(fixture_path: Path) -> gpd.GeoDataFrame:
    """Load the Crane S2 field geometry."""
    shp_path = fixture_path / "flux_fields.shp"
    gdf = gpd.read_file(shp_path)

    # Filter to S2 field if multiple fields present
    if "FID" in gdf.columns:
        gdf = gdf[gdf["FID"] == "S2"].copy()
    elif len(gdf) > 1:
        # Take first field
        gdf = gdf.iloc[[0]].copy()

    # Ensure we have a field ID column
    gdf["fid"] = "S2"

    return gdf


def load_validation_data(fixture_path: Path, year: int = 2020) -> pd.DataFrame:
    """Load known ETf values from OpenET/EE."""
    csv_path = fixture_path / f"ptjpl_etf_S2_irr_{year}.csv"

    # Read the wide-format CSV
    df = pd.read_csv(csv_path)

    # Melt to long format
    id_col = df.columns[0]  # "site_id"
    scene_cols = [c for c in df.columns if c != id_col]

    records = []
    for col in scene_cols:
        value = df[col].iloc[0]
        if pd.notna(value) and value != "":
            records.append({
                "scene_id": col,
                "etf_openet": float(value),
            })

    result = pd.DataFrame(records)

    # Parse scene info
    result["sensor"] = result["scene_id"].str[:4]
    result["path_row"] = result["scene_id"].str[5:11]
    result["date"] = pd.to_datetime(result["scene_id"].str[12:], format="%Y%m%d")

    return result


def convert_to_stac_id(short_id: str) -> str:
    """
    Convert short scene ID to STAC/Planetary Computer format.

    Example:
        LC08_043030_20200701 -> LC08_L2SP_043030_20200701_02_T1
    """
    parts = short_id.split("_")
    sensor = parts[0]
    path_row = parts[1]
    date = parts[2]

    # Collection 2 format
    return f"{sensor}_L2SP_{path_row}_{date}_02_T1"


def get_midsummer_scenes(validation_df: pd.DataFrame) -> list[str]:
    """Get midsummer scenes (June-August) for validation."""
    summer = validation_df[
        (validation_df["date"].dt.month >= 6) &
        (validation_df["date"].dt.month <= 8) &
        (validation_df["etf_openet"] > 0)  # Skip cloudy/masked scenes
    ]
    return summer["scene_id"].tolist()


def run_validation(
    scenes: list[str] | None = None,
    fixture_path: Path | None = None,
    year: int = 2020,
    tolerance: float = 0.15,
) -> pd.DataFrame:
    """
    Run PT-JPL validation against OpenET values.

    Parameters
    ----------
    scenes : list[str], optional
        Specific scene IDs to validate. If None, uses midsummer scenes.
    fixture_path : Path, optional
        Path to fixtures directory. Defaults to tests/fixtures/crane.
    year : int, optional
        Year of validation data. Default 2020.
    tolerance : float, optional
        Acceptable relative tolerance for validation. Default 0.15 (15%).

    Returns
    -------
    pd.DataFrame
        Validation results with computed vs expected ETf values.
    """
    # Import ptjpl components
    try:
        from ptjpl.api import compute_etf
        from ptjpl.image import LandsatImage
        from ptjpl.sources.stac import PlanetaryComputerSource
        from ptjpl.zonal import compute_zonal_stats
    except ImportError as e:
        print(f"Error importing ptjpl: {e}")
        print("Make sure ptjpl is installed: pip install -e .")
        raise

    # Set fixture path
    if fixture_path is None:
        fixture_path = Path(__file__).parent.parent / "tests" / "fixtures" / "crane"

    # Load geometry and validation data
    print("Loading Crane site geometry...")
    geometry = load_crane_geometry(fixture_path)
    print(f"  Field centroid: {geometry.geometry.centroid.iloc[0]}")

    print("Loading validation data...")
    validation_df = load_validation_data(fixture_path, year)
    print(f"  Found {len(validation_df)} scenes with ETf values")

    # Select scenes to validate
    if scenes is None:
        scenes = get_midsummer_scenes(validation_df)
        print(f"  Selected {len(scenes)} midsummer scenes for validation")

    # Initialize data source
    print("\nConnecting to Planetary Computer...")
    source = PlanetaryComputerSource()

    # Run validation
    results = []

    for short_id in scenes:
        print(f"\nProcessing {short_id}...")

        # Get expected value
        expected = validation_df[validation_df["scene_id"] == short_id]["etf_openet"].iloc[0]

        if expected == 0 or pd.isna(expected):
            print(f"  Skipping (no valid OpenET value)")
            continue

        try:
            # Convert to STAC ID and search
            stac_id = convert_to_stac_id(short_id)

            # Load image
            image = LandsatImage(source, stac_id)
            print(f"  Loaded: {image}")

            # Compute ETf
            # Use default meteorology for now (could fetch from GridMET)
            etf = compute_etf(image)

            # Extract zonal statistics
            stats = compute_zonal_stats(image, etf, geometry, field_id_column="fid")

            if len(stats) > 0 and pd.notna(stats["etf_mean"].iloc[0]):
                computed = stats["etf_mean"].iloc[0]
                valid_frac = stats["valid_fraction"].iloc[0]

                # Compute difference
                diff = computed - expected
                rel_diff = diff / expected if expected != 0 else np.nan
                passed = abs(rel_diff) <= tolerance

                print(f"  OpenET ETf: {expected:.4f}")
                print(f"  Computed ETf: {computed:.4f}")
                print(f"  Difference: {diff:+.4f} ({rel_diff*100:+.1f}%)")
                print(f"  Valid pixels: {valid_frac*100:.1f}%")
                print(f"  Status: {'PASS' if passed else 'FAIL'}")

                results.append({
                    "scene_id": short_id,
                    "date": image.date,
                    "etf_openet": expected,
                    "etf_computed": computed,
                    "difference": diff,
                    "rel_difference": rel_diff,
                    "valid_fraction": valid_frac,
                    "passed": passed,
                })
            else:
                print(f"  No valid pixels in field")
                results.append({
                    "scene_id": short_id,
                    "date": image.date,
                    "etf_openet": expected,
                    "etf_computed": np.nan,
                    "difference": np.nan,
                    "rel_difference": np.nan,
                    "valid_fraction": 0,
                    "passed": False,
                })

        except Exception as e:
            print(f"  Error: {e}")
            results.append({
                "scene_id": short_id,
                "date": None,
                "etf_openet": expected,
                "etf_computed": np.nan,
                "difference": np.nan,
                "rel_difference": np.nan,
                "valid_fraction": 0,
                "passed": False,
                "error": str(e),
            })

    results_df = pd.DataFrame(results)

    # Summary
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    if len(results_df) > 0:
        valid_results = results_df[results_df["etf_computed"].notna()]
        if len(valid_results) > 0:
            n_passed = valid_results["passed"].sum()
            n_total = len(valid_results)
            mean_diff = valid_results["difference"].mean()
            mean_rel = valid_results["rel_difference"].mean() * 100
            rmse = np.sqrt((valid_results["difference"] ** 2).mean())

            print(f"Scenes processed: {n_total}")
            print(f"Scenes passed: {n_passed} ({n_passed/n_total*100:.0f}%)")
            print(f"Mean difference: {mean_diff:+.4f}")
            print(f"Mean relative difference: {mean_rel:+.1f}%")
            print(f"RMSE: {rmse:.4f}")
        else:
            print("No valid results to summarize")
    else:
        print("No scenes were processed")

    return results_df


def main():
    parser = argparse.ArgumentParser(
        description="Validate ptjpl against OpenET for Crane site"
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        help="Specific scene IDs to validate (e.g., LC08_043030_20200701)",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=2020,
        help="Year of validation data (default: 2020)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.15,
        help="Relative tolerance for pass/fail (default: 0.15)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output CSV file for results",
    )

    args = parser.parse_args()

    results = run_validation(
        scenes=args.scenes,
        year=args.year,
        tolerance=args.tolerance,
    )

    if args.output:
        results.to_csv(args.output, index=False)
        print(f"\nResults saved to: {args.output}")

    return results


if __name__ == "__main__":
    main()

"""
PT-JPL Evapotranspiration Algorithm Package

A standalone implementation of the Priestley-Taylor Jet Propulsion Laboratory (PT-JPL)
evapotranspiration model for computing ET fractions from Landsat imagery.

This package is designed to work independently of Google Earth Engine and supports:
- Local Landsat imagery files (GeoTIFF)
- Microsoft Planetary Computer (STAC API)
- Any STAC-compliant data catalog

Algorithm Reference:
    Fisher, J. B., Tu, K. P., & Baldocchi, D. D. (2008). Global estimates of the
    land-atmosphere water flux based on monthly AVHRR and ISLSCP-II data, validated
    at 16 FLUXNET sites. Remote Sensing of Environment, 112(3), 901-919.

Version: 0.1.0
"""

__version__ = "0.1.0"

from ptjpl.model import (
    et_fraction,
    latent_heat_flux,
    canopy_transpiration,
    soil_evaporation,
    interception_evaporation,
    potential_et,
    net_radiation,
    soil_heat_flux,
)
from ptjpl.image import LandsatImage
from ptjpl.sources.base import DataSource
from ptjpl.sources.local import LocalFileSource
from ptjpl.sources.stac import STACSource
from ptjpl.zonal import compute_zonal_stats
from ptjpl.api import compute_etf_timeseries

__all__ = [
    # Algorithm functions
    "et_fraction",
    "latent_heat_flux",
    "canopy_transpiration",
    "soil_evaporation",
    "interception_evaporation",
    "potential_et",
    "net_radiation",
    "soil_heat_flux",
    # Classes
    "LandsatImage",
    "DataSource",
    "LocalFileSource",
    "STACSource",
    # High-level API
    "compute_zonal_stats",
    "compute_etf_timeseries",
]

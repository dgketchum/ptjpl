"""
Ancillary data access for PT-JPL algorithm.

This module provides access to required ancillary datasets:
    - GridMET: Meteorological data (Tmax, Tmin, vapor pressure, etc.)
    - MODIS: Topt (optimal temperature) and fAPARmax products
"""

from ptjpl.ancillary.gridmet import GridMETSource
from ptjpl.ancillary.modis import MODISAncillary

__all__ = ["GridMETSource", "MODISAncillary"]

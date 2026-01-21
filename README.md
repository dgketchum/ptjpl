# PT-JPL

Priestley-Taylor Jet Propulsion Laboratory Evapotranspiration Model

A standalone Python package for computing ET and ET fractions using the PT-JPL algorithm.

## Attribution

This package is a NumPy/xarray port of [openet-ptjpl](https://github.com/Open-ET/openet-ptjpl), the Google Earth Engine implementation developed by the [OpenET](https://openetdata.org/) team. The algorithm logic is derived from openet-ptjpl (Apache 2.0 license).

**Key differences from openet-ptjpl:**
- No Google Earth Engine dependency - runs on local/cloud rasters
- Uses NumPy/xarray instead of ee.Image operations
- Pluggable data sources (local files, STAC APIs)

If you use this package in research, please cite both the original PT-JPL algorithm papers and OpenET.

## Algorithm

PT-JPL retrieves actual ET by reducing potential ET starting with the Priestley-Taylor equation. A series of ecophysiological scalar functions, based on atmospheric vapor pressure deficit, relative humidity, and vegetation indices simultaneously reduce potential ET to actual ET, and partition total ET into three sources:

1. **Canopy transpiration** (LEc)
2. **Soil evaporation** (LEs)
3. **Interception evaporation** (LEi)

PT-JPL runs globally and continuously in space and time with no need for calibration or site-specific parameters.

## Installation

```bash
pip install -e .
```

## Quick Start

```python
from ptjpl import LandsatImage, STACSource

# Connect to Planetary Computer
source = STACSource()

# Search for scenes
scene_ids = source.search_scenes(
    geometry=aoi,
    start_date='2023-06-01',
    end_date='2023-06-30',
    max_cloud_cover=20.0
)

# Process a scene
image = LandsatImage(source, scene_ids[0], geometry=aoi)

# Get ET fraction
etf = image.et_fraction
```

## Package Structure

```
ptjpl/
├── model.py          # Core algorithm (pure numpy)
├── image.py          # LandsatImage class
├── api.py            # High-level API
├── zonal.py          # Zonal statistics
├── sources/
│   ├── base.py       # DataSource ABC
│   ├── local.py      # Local file source
│   └── stac.py       # STAC/Planetary Computer
└── ancillary/
    ├── gridmet.py    # Meteorology
    └── modis.py      # Topt, fAPARmax
```

## References

**Algorithm:**
- Fisher, J. B., Tu, K. P., & Baldocchi, D. D. (2008). Global estimates of the land-atmosphere water flux based on monthly AVHRR and ISLSCP-II data, validated at 16 FLUXNET sites. *Remote Sensing of Environment*, 112(3), 901-919. [doi:10.1016/j.rse.2007.06.025](https://doi.org/10.1016/j.rse.2007.06.025)
- Priestley, C. H. B., & Taylor, R. J. (1972). On the assessment of surface heat flux and evaporation using large-scale parameters. *Monthly Weather Review*, 100(2), 81-92. [doi:10.1175/1520-0493(1972)100<0081:OTAOSH>2.3.CO;2](https://doi.org/10.1175/1520-0493%281972%29100%3C0081%3AOTAOSH%3E2.3.CO%3B2)

**Implementation:**
- [openet-ptjpl](https://github.com/Open-ET/openet-ptjpl) - Original Earth Engine implementation by the OpenET team
- [OpenET](https://openetdata.org/) - Operational satellite-based ET data for the western U.S.

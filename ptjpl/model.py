"""
PT-JPL Algorithm Layer - Pure Mathematical Functions

This module implements the core PT-JPL (Priestley-Taylor Jet Propulsion Laboratory)
evapotranspiration algorithm as pure functions operating on numpy arrays.

No I/O operations, no data source knowledge - just math.

This is a NumPy port of the Google Earth Engine implementation from openet-ptjpl:
https://github.com/Open-ET/openet-ptjpl (Apache 2.0 license)

References
----------
Fisher, J. B., Tu, K. P., & Baldocchi, D. D. (2008). Global estimates of the
land-atmosphere water flux based on monthly AVHRR and ISLSCP-II data, validated
at 16 FLUXNET sites. Remote Sensing of Environment, 112(3), 901-919.
https://doi.org/10.1016/j.rse.2007.06.025

Priestley, C. H. B., & Taylor, R. J. (1972). On the assessment of surface heat
flux and evaporation using large-scale parameters. Monthly Weather Review,
100(2), 81-92.
https://doi.org/10.1175/1520-0493(1972)100<0081:OTAOSH>2.3.CO;2

Constants
---------
STEFAN_BOLTZMANN : float
    Stefan-Boltzmann constant (5.67036713e-8 W m⁻² K⁻⁴)
PT_ALPHA : float
    Priestley-Taylor coefficient (1.26)
BETA : float
    Plant moisture scaling parameter (1.0 kPa)
PSYCHROMETRIC_GAMMA : float
    Psychrometric constant (0.0662 kPa K⁻¹)
KRN : float
    Extinction coefficient for net radiation (0.6)
KPAR : float
    Extinction coefficient for PAR (0.5)
LATENT_HEAT_VAPORIZATION : float
    Latent heat of vaporization (2.45e6 J kg⁻¹)
G_MAX_PROPORTION : float
    Maximum G as fraction of Rns (0.35)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

# Physical constants
STEFAN_BOLTZMANN: float = 5.67036713e-8  # W m⁻² K⁻⁴
PT_ALPHA: float = 1.26  # Priestley-Taylor coefficient (dimensionless)
BETA: float = 1.0  # Plant moisture scaling parameter (kPa)
PSYCHROMETRIC_GAMMA: float = 0.0662  # Psychrometric constant (kPa K⁻¹)
KRN: float = 0.6  # Extinction coefficient for net radiation
KPAR: float = 0.5  # Extinction coefficient for PAR
LATENT_HEAT_VAPORIZATION: float = 2.45e6  # J kg⁻¹
G_MAX_PROPORTION: float = 0.35  # Maximum G as fraction of Rns


# =============================================================================
# Vegetation Index Functions
# =============================================================================


def savi(ndvi: ArrayLike) -> NDArray:
    """
    Compute Soil-Adjusted Vegetation Index from NDVI.

    Parameters
    ----------
    ndvi : array_like
        Normalized Difference Vegetation Index (-1 to 1)

    Returns
    -------
    ndarray
        SAVI values (dimensionless)

    Notes
    -----
    Formula: SAVI = NDVI × 0.45 + 0.132
    This is a simplified empirical relationship used in PT-JPL.
    """
    ndvi = np.asarray(ndvi)
    return ndvi * 0.45 + 0.132


def fapar(savi_arr: ArrayLike) -> NDArray:
    """
    Compute fraction of Absorbed Photosynthetically Active Radiation.

    Parameters
    ----------
    savi_arr : array_like
        SAVI values (dimensionless)

    Returns
    -------
    ndarray
        fAPAR values clamped to [0, 1]

    Notes
    -----
    Formula: fAPAR = SAVI × 1.3632 - 0.048
    """
    savi_arr = np.asarray(savi_arr)
    result = savi_arr * 1.3632 - 0.048
    return np.clip(result, 0.0, 1.0)


def fipar(ndvi: ArrayLike) -> NDArray:
    """
    Compute fraction of Intercepted Photosynthetically Active Radiation.

    Parameters
    ----------
    ndvi : array_like
        NDVI values (-1 to 1)

    Returns
    -------
    ndarray
        fIPAR values clamped to [0, 1]

    Notes
    -----
    Formula: fIPAR = NDVI - 0.05
    """
    ndvi = np.asarray(ndvi)
    result = ndvi - 0.05
    return np.clip(result, 0.0, 1.0)


def lai(ndvi: ArrayLike, fipar_arr: ArrayLike | None = None) -> NDArray:
    """
    Compute Leaf Area Index from NDVI using Beer's Law.

    Parameters
    ----------
    ndvi : array_like
        NDVI values (-1 to 1)
    fipar_arr : array_like, optional
        Pre-computed fIPAR values. If None, computed from NDVI.

    Returns
    -------
    ndarray
        LAI values (m² m⁻²)

    Notes
    -----
    Formula: LAI = -ln(1 - fIPAR) / KPAR
    Where KPAR = 0.5 (extinction coefficient for PAR)
    """
    ndvi = np.asarray(ndvi)
    if fipar_arr is None:
        fipar_arr = fipar(ndvi)
    else:
        fipar_arr = np.asarray(fipar_arr)

    # Prevent log(0) by capping fIPAR below 1
    fipar_safe = np.clip(fipar_arr, 0.0, 0.9999)
    return -np.log(1.0 - fipar_safe) / KPAR


# =============================================================================
# Radiation Functions
# =============================================================================


def shortwave_out(sw_in: ArrayLike, albedo: ArrayLike) -> NDArray:
    """
    Compute outgoing shortwave radiation.

    Parameters
    ----------
    sw_in : array_like
        Incoming shortwave radiation (W m⁻²)
    albedo : array_like
        Surface albedo (0 to 1)

    Returns
    -------
    ndarray
        Outgoing shortwave radiation (W m⁻²)

    Notes
    -----
    Formula: SWout = SWin × albedo
    """
    return np.asarray(sw_in) * np.asarray(albedo)


def shortwave_net(sw_in: ArrayLike, albedo: ArrayLike) -> NDArray:
    """
    Compute net shortwave radiation.

    Parameters
    ----------
    sw_in : array_like
        Incoming shortwave radiation (W m⁻²)
    albedo : array_like
        Surface albedo (0 to 1)

    Returns
    -------
    ndarray
        Net shortwave radiation (W m⁻²)

    Notes
    -----
    Formula: SWnet = SWin × (1 - albedo)
    """
    return np.asarray(sw_in) * (1.0 - np.asarray(albedo))


def longwave_in(ta_k: ArrayLike, ea_pa: ArrayLike) -> NDArray:
    """
    Compute incoming longwave radiation from atmosphere.

    Parameters
    ----------
    ta_k : array_like
        Air temperature (Kelvin)
    ea_pa : array_like
        Actual vapor pressure (Pascal)

    Returns
    -------
    ndarray
        Incoming longwave radiation (W m⁻²)

    Notes
    -----
    Uses Brutsaert (1975) atmospheric emissivity formulation:
        η = 0.465 × Ea_Pa / Ta_K
        ε_atm = 1 - (1 + η) × exp(-√(1.2 + 3η))
        LWin = ε_atm × σ × Ta_K⁴
    """
    ta_k = np.asarray(ta_k)
    ea_pa = np.asarray(ea_pa)

    # Brutsaert atmospheric emissivity
    eta = 0.465 * ea_pa / ta_k
    emissivity_atm = 1.0 - (1.0 + eta) * np.exp(-np.sqrt(1.2 + 3.0 * eta))

    return emissivity_atm * STEFAN_BOLTZMANN * np.power(ta_k, 4)


def longwave_out(lst_k: ArrayLike, emissivity: ArrayLike) -> NDArray:
    """
    Compute outgoing longwave radiation from surface.

    Parameters
    ----------
    lst_k : array_like
        Land surface temperature (Kelvin)
    emissivity : array_like
        Surface emissivity (0 to 1)

    Returns
    -------
    ndarray
        Outgoing longwave radiation (W m⁻²)

    Notes
    -----
    Formula: LWout = ε × σ × LST⁴
    """
    lst_k = np.asarray(lst_k)
    emissivity = np.asarray(emissivity)
    return emissivity * STEFAN_BOLTZMANN * np.power(lst_k, 4)


def longwave_net(lw_in: ArrayLike, lw_out: ArrayLike) -> NDArray:
    """
    Compute net longwave radiation.

    Parameters
    ----------
    lw_in : array_like
        Incoming longwave radiation (W m⁻²)
    lw_out : array_like
        Outgoing longwave radiation (W m⁻²)

    Returns
    -------
    ndarray
        Net longwave radiation (W m⁻²)

    Notes
    -----
    Formula: LWnet = LWin - LWout (negative indicates surface cooling)
    """
    return np.asarray(lw_in) - np.asarray(lw_out)


def net_radiation(
    sw_in: ArrayLike,
    albedo: ArrayLike,
    lw_in: ArrayLike,
    lw_out: ArrayLike,
) -> NDArray:
    """
    Compute net radiation at the surface.

    Parameters
    ----------
    sw_in : array_like
        Incoming shortwave radiation (W m⁻²)
    albedo : array_like
        Surface albedo (0 to 1)
    lw_in : array_like
        Incoming longwave radiation (W m⁻²)
    lw_out : array_like
        Outgoing longwave radiation (W m⁻²)

    Returns
    -------
    ndarray
        Net radiation (W m⁻²)

    Notes
    -----
    Formula: Rn = (SWin - SWout) + (LWin - LWout)
               = SWin(1 - albedo) + LWin - LWout
    """
    sw_net = shortwave_net(sw_in, albedo)
    lw_net = longwave_net(lw_in, lw_out)
    return sw_net + lw_net


def net_radiation_soil(
    rn: ArrayLike,
    lai_arr: ArrayLike,
    water_mask: ArrayLike | None = None,
) -> NDArray:
    """
    Compute net radiation reaching the soil surface.

    Parameters
    ----------
    rn : array_like
        Total net radiation (W m⁻²)
    lai_arr : array_like
        Leaf area index (m² m⁻²)
    water_mask : array_like, optional
        Boolean mask where True indicates water pixels.
        Water pixels receive full Rn.

    Returns
    -------
    ndarray
        Net radiation to soil (W m⁻²)

    Notes
    -----
    Formula: Rns = Rn × exp(-KRN × LAI)
    Where KRN = 0.6 is the extinction coefficient for net radiation.
    Over water, Rns = Rn.
    """
    rn = np.asarray(rn)
    lai_arr = np.asarray(lai_arr)

    rns = rn * np.exp(-KRN * lai_arr)

    if water_mask is not None:
        water_mask = np.asarray(water_mask)
        rns = np.where(water_mask, rn, rns)

    return rns


def net_radiation_canopy(
    rn: ArrayLike,
    rns: ArrayLike,
    water_mask: ArrayLike | None = None,
) -> NDArray:
    """
    Compute net radiation absorbed by the canopy.

    Parameters
    ----------
    rn : array_like
        Total net radiation (W m⁻²)
    rns : array_like
        Net radiation to soil (W m⁻²)
    water_mask : array_like, optional
        Boolean mask where True indicates water pixels.
        Water pixels have zero canopy radiation.

    Returns
    -------
    ndarray
        Net radiation to canopy (W m⁻²)

    Notes
    -----
    Formula: Rnc = Rn - Rns
    Over water, Rnc = 0.
    """
    rn = np.asarray(rn)
    rns = np.asarray(rns)

    rnc = rn - rns

    if water_mask is not None:
        water_mask = np.asarray(water_mask)
        rnc = np.where(water_mask, 0.0, rnc)

    return rnc


def daily_net_radiation(
    rn_inst: ArrayLike,
    hour_of_day: ArrayLike,
    sunrise_hour: ArrayLike,
    daylight_hours: ArrayLike,
) -> NDArray:
    """
    Convert instantaneous net radiation to daily average.

    Parameters
    ----------
    rn_inst : array_like
        Instantaneous net radiation at satellite overpass (W m⁻²)
    hour_of_day : array_like
        Hour of day (0-24, decimal)
    sunrise_hour : array_like
        Local sunrise hour (0-24, decimal)
    daylight_hours : array_like
        Length of daylight period (hours)

    Returns
    -------
    ndarray
        Daily average net radiation (W m⁻²)

    Notes
    -----
    Assumes sinusoidal distribution of net radiation over daylight period:
        Rnd = (1.6/π) × Rn / sin(π(hour - sunrise)/daylight_hours)

    The factor 1.6/π ≈ 0.509 converts between instantaneous and daily average.
    """
    rn_inst = np.asarray(rn_inst)
    hour_of_day = np.asarray(hour_of_day)
    sunrise_hour = np.asarray(sunrise_hour)
    daylight_hours = np.asarray(daylight_hours)

    # Time since sunrise as fraction of daylight period
    time_fraction = (hour_of_day - sunrise_hour) / daylight_hours

    # Sinusoidal correction factor
    sin_factor = np.sin(np.pi * time_fraction)

    # Avoid division by zero near sunrise/sunset
    sin_factor = np.maximum(sin_factor, 0.01)

    return (1.6 / np.pi) * rn_inst / sin_factor


# =============================================================================
# Heat Flux Functions
# =============================================================================


def soil_heat_flux(
    rn: ArrayLike,
    fipar_arr: ArrayLike,
    rns: ArrayLike | None = None,
    water_mask: ArrayLike | None = None,
) -> NDArray:
    """
    Compute soil heat flux.

    Parameters
    ----------
    rn : array_like
        Net radiation (W m⁻²)
    fipar_arr : array_like
        Fraction of intercepted PAR (0 to 1)
    rns : array_like, optional
        Net radiation to soil (W m⁻²). Used to constrain G.
    water_mask : array_like, optional
        Boolean mask where True indicates water pixels.
        Water pixels use a different G formulation.

    Returns
    -------
    ndarray
        Soil heat flux (W m⁻²)

    Notes
    -----
    Formula: G = Rn × (0.05 + (1 - fIPAR) × 0.265)

    G is constrained to not exceed 35% of Rns (G_MAX_PROPORTION).
    Over water, G is computed using the AquaSEBS method (simplified here).
    """
    rn = np.asarray(rn)
    fipar_arr = np.asarray(fipar_arr)

    # Basic G formulation
    g = rn * (0.05 + (1.0 - fipar_arr) * 0.265)

    # Constrain G to maximum proportion of Rns
    if rns is not None:
        rns = np.asarray(rns)
        g_max = rns * G_MAX_PROPORTION
        g = np.minimum(g, g_max)

    # Over water, G is typically a fixed fraction of Rn
    if water_mask is not None:
        water_mask = np.asarray(water_mask)
        g_water = rn * 0.5  # Water heat flux approximation
        g = np.where(water_mask, g_water, g)

    return g


# =============================================================================
# Vapor Pressure and Humidity Functions
# =============================================================================


def saturation_vapor_pressure(ta_c: ArrayLike) -> NDArray:
    """
    Compute saturation vapor pressure using Tetens formula.

    Parameters
    ----------
    ta_c : array_like
        Air temperature (Celsius)

    Returns
    -------
    ndarray
        Saturation vapor pressure (kPa)

    Notes
    -----
    Formula: SVP = 0.611 × exp(17.27 × Ta / (Ta + 237.7))

    Uses coefficients matching OpenET PT-JPL implementation.
    SVP is floored at 1 kPa to avoid numerical issues at low temperatures.
    """
    ta_c = np.asarray(ta_c)
    svp = 0.611 * np.exp(17.27 * ta_c / (ta_c + 237.7))
    # Floor at 1 kPa (matches OpenET)
    return np.maximum(svp, 1.0)


def vapor_pressure_deficit(ea_kpa: ArrayLike, svp_kpa: ArrayLike) -> NDArray:
    """
    Compute vapor pressure deficit.

    Parameters
    ----------
    ea_kpa : array_like
        Actual vapor pressure (kPa)
    svp_kpa : array_like
        Saturation vapor pressure (kPa)

    Returns
    -------
    ndarray
        Vapor pressure deficit (kPa), floored at 0

    Notes
    -----
    Formula: VPD = SVP - Ea
    """
    ea_kpa = np.asarray(ea_kpa)
    svp_kpa = np.asarray(svp_kpa)
    return np.maximum(svp_kpa - ea_kpa, 0.0)


def relative_humidity(ea_kpa: ArrayLike, svp_kpa: ArrayLike) -> NDArray:
    """
    Compute relative humidity.

    Parameters
    ----------
    ea_kpa : array_like
        Actual vapor pressure (kPa)
    svp_kpa : array_like
        Saturation vapor pressure (kPa)

    Returns
    -------
    ndarray
        Relative humidity (0 to 1)

    Notes
    -----
    Formula: RH = Ea / SVP, capped at 1.0
    """
    ea_kpa = np.asarray(ea_kpa)
    svp_kpa = np.asarray(svp_kpa)
    return np.clip(ea_kpa / svp_kpa, 0.0, 1.0)


def dew_point_temperature(ta_c: ArrayLike, rh: ArrayLike) -> NDArray:
    """
    Compute dew point temperature.

    Parameters
    ----------
    ta_c : array_like
        Air temperature (Celsius)
    rh : array_like
        Relative humidity (0 to 1)

    Returns
    -------
    ndarray
        Dew point temperature (Celsius)

    Notes
    -----
    Formula: Td = Ta - (100 - RH × 100) / 5.0
    This is an approximation valid for RH > 50%.
    """
    ta_c = np.asarray(ta_c)
    rh = np.asarray(rh)
    return ta_c - (100.0 - rh * 100.0) / 5.0


def delta_svp(ta_c: ArrayLike) -> NDArray:
    """
    Compute slope of saturation vapor pressure curve.

    Parameters
    ----------
    ta_c : array_like
        Air temperature (Celsius)

    Returns
    -------
    ndarray
        Slope of SVP curve (kPa K⁻¹)

    Notes
    -----
    Formula: Δ = 4098 × 0.6108 × exp(17.27 × Ta / (237.7 + Ta)) / (Ta + 237.3)²

    Uses coefficients matching OpenET PT-JPL implementation.
    Note: OpenET uses 237.7 in the exp() and 237.3 in the denominator.
    """
    ta_c = np.asarray(ta_c)
    # Match OpenET: 237.7 in SVP part, 237.3 in denominator
    numerator = 4098.0 * 0.6108 * np.exp(17.27 * ta_c / (237.7 + ta_c))
    denominator = np.power(ta_c + 237.3, 2)
    return numerator / denominator


# =============================================================================
# Constraint Functions (Ecophysiological Scalars)
# =============================================================================


def constraint_wetness(rh: ArrayLike) -> NDArray:
    """
    Compute relative surface wetness constraint (fwet).

    Parameters
    ----------
    rh : array_like
        Relative humidity (0 to 1)

    Returns
    -------
    ndarray
        Surface wetness constraint (0 to 1)

    Notes
    -----
    Formula: fwet = RH⁴
    This represents the likelihood of surface wetness from dew/rain.
    """
    rh = np.asarray(rh)
    return np.power(rh, 4)


def constraint_green_canopy(fapar_arr: ArrayLike, fipar_arr: ArrayLike) -> NDArray:
    """
    Compute green canopy fraction constraint (fg).

    Parameters
    ----------
    fapar_arr : array_like
        Fraction of absorbed PAR (0 to 1)
    fipar_arr : array_like
        Fraction of intercepted PAR (0 to 1)

    Returns
    -------
    ndarray
        Green canopy fraction (0 to 1)

    Notes
    -----
    Formula: fg = fAPAR / fIPAR
    This represents the fraction of canopy that is photosynthetically active.
    """
    fapar_arr = np.asarray(fapar_arr)
    fipar_arr = np.asarray(fipar_arr)

    # Avoid division by zero
    fipar_safe = np.maximum(fipar_arr, 0.001)
    fg = fapar_arr / fipar_safe

    return np.clip(fg, 0.0, 1.0)


def constraint_plant_moisture(
    fapar_arr: ArrayLike,
    fapar_max: ArrayLike,
) -> NDArray:
    """
    Compute plant moisture constraint (fM).

    Parameters
    ----------
    fapar_arr : array_like
        Current fAPAR (0 to 1)
    fapar_max : array_like
        Maximum fAPAR for the location/vegetation type (0 to 1)

    Returns
    -------
    ndarray
        Plant moisture constraint (0 to 1)

    Notes
    -----
    Formula: fM = fAPAR / fAPARmax
    This represents relative plant water status.
    """
    fapar_arr = np.asarray(fapar_arr)
    fapar_max = np.asarray(fapar_max)

    # Avoid division by zero
    fapar_max_safe = np.maximum(fapar_max, 0.001)
    fm = fapar_arr / fapar_max_safe

    return np.clip(fm, 0.0, 1.0)


def constraint_soil_moisture(rh: ArrayLike, vpd_kpa: ArrayLike) -> NDArray:
    """
    Compute soil moisture constraint (fSM).

    Parameters
    ----------
    rh : array_like
        Relative humidity (0 to 1)
    vpd_kpa : array_like
        Vapor pressure deficit (kPa)

    Returns
    -------
    ndarray
        Soil moisture constraint (0 to 1)

    Notes
    -----
    Formula: fSM = RH^(VPD/β)
    Where β = 1.0 kPa is a scaling parameter.
    This represents atmospheric demand effects on soil evaporation.
    """
    rh = np.asarray(rh)
    vpd_kpa = np.asarray(vpd_kpa)

    # RH must be positive for exponentiation
    rh_safe = np.maximum(rh, 0.001)

    return np.power(rh_safe, vpd_kpa / BETA)


def constraint_temperature(ta_c: ArrayLike, topt_c: ArrayLike) -> NDArray:
    """
    Compute plant temperature constraint (fT).

    Parameters
    ----------
    ta_c : array_like
        Air temperature (Celsius)
    topt_c : array_like
        Optimal temperature for photosynthesis (Celsius)

    Returns
    -------
    ndarray
        Temperature constraint (0 to 1)

    Notes
    -----
    Formula: fT = exp(-(((Ta - Topt) / Topt)²))
    This is a Gaussian function centered on Topt.
    """
    ta_c = np.asarray(ta_c)
    topt_c = np.asarray(topt_c)

    # Avoid division by zero
    topt_safe = np.maximum(topt_c, 1.0)

    deviation = (ta_c - topt_c) / topt_safe
    return np.exp(-np.power(deviation, 2))


def epsilon(delta: ArrayLike) -> NDArray:
    """
    Compute the Priestley-Taylor epsilon parameter.

    Parameters
    ----------
    delta : array_like
        Slope of saturation vapor pressure curve (kPa K⁻¹)

    Returns
    -------
    ndarray
        Epsilon parameter (dimensionless, 0 to 1)

    Notes
    -----
    Formula: ε = Δ / (Δ + γ)
    Where γ = 0.0662 kPa K⁻¹ is the psychrometric constant.
    This represents the energetic term in the Priestley-Taylor equation.
    """
    delta = np.asarray(delta)
    return delta / (delta + PSYCHROMETRIC_GAMMA)


# =============================================================================
# Latent Heat Flux Functions
# =============================================================================


def canopy_transpiration(
    fwet: ArrayLike,
    fg: ArrayLike,
    ft: ArrayLike,
    fm: ArrayLike,
    eps: ArrayLike,
    rnc: ArrayLike,
) -> NDArray:
    """
    Compute canopy transpiration latent heat flux (LEc).

    Parameters
    ----------
    fwet : array_like
        Surface wetness constraint (0 to 1)
    fg : array_like
        Green canopy fraction constraint (0 to 1)
    ft : array_like
        Temperature constraint (0 to 1)
    fm : array_like
        Plant moisture constraint (0 to 1)
    eps : array_like
        Epsilon parameter (0 to 1)
    rnc : array_like
        Net radiation to canopy (W m⁻²)

    Returns
    -------
    ndarray
        Canopy transpiration latent heat flux (W m⁻²)

    Notes
    -----
    Formula: LEc = PT_ALPHA × (1 - fwet) × fg × fT × fM × ε × Rnc
    """
    fwet = np.asarray(fwet)
    fg = np.asarray(fg)
    ft = np.asarray(ft)
    fm = np.asarray(fm)
    eps = np.asarray(eps)
    rnc = np.asarray(rnc)

    return PT_ALPHA * (1.0 - fwet) * fg * ft * fm * eps * rnc


def soil_evaporation(
    fwet: ArrayLike,
    fsm: ArrayLike,
    eps: ArrayLike,
    rns: ArrayLike,
    g: ArrayLike,
) -> NDArray:
    """
    Compute soil evaporation latent heat flux (LEs).

    Parameters
    ----------
    fwet : array_like
        Surface wetness constraint (0 to 1)
    fsm : array_like
        Soil moisture constraint (0 to 1)
    eps : array_like
        Epsilon parameter (0 to 1)
    rns : array_like
        Net radiation to soil (W m⁻²)
    g : array_like
        Soil heat flux (W m⁻²)

    Returns
    -------
    ndarray
        Soil evaporation latent heat flux (W m⁻²)

    Notes
    -----
    Formula: LEs = (fwet + fSM × (1 - fwet)) × PT_ALPHA × ε × (Rns - G)
    """
    fwet = np.asarray(fwet)
    fsm = np.asarray(fsm)
    eps = np.asarray(eps)
    rns = np.asarray(rns)
    g = np.asarray(g)

    moisture_factor = fwet + fsm * (1.0 - fwet)
    available_energy = rns - g

    return moisture_factor * PT_ALPHA * eps * available_energy


def interception_evaporation(
    fwet: ArrayLike,
    eps: ArrayLike,
    rnc: ArrayLike,
) -> NDArray:
    """
    Compute interception evaporation latent heat flux (LEi).

    Parameters
    ----------
    fwet : array_like
        Surface wetness constraint (0 to 1)
    eps : array_like
        Epsilon parameter (0 to 1)
    rnc : array_like
        Net radiation to canopy (W m⁻²)

    Returns
    -------
    ndarray
        Interception evaporation latent heat flux (W m⁻²)

    Notes
    -----
    Formula: LEi = fwet × PT_ALPHA × ε × Rnc
    """
    fwet = np.asarray(fwet)
    eps = np.asarray(eps)
    rnc = np.asarray(rnc)

    return fwet * PT_ALPHA * eps * rnc


def latent_heat_flux(
    lec: ArrayLike,
    les: ArrayLike,
    lei: ArrayLike,
    pet: ArrayLike | None = None,
    water_mask: ArrayLike | None = None,
) -> NDArray:
    """
    Compute total latent heat flux (LE).

    Parameters
    ----------
    lec : array_like
        Canopy transpiration (W m⁻²)
    les : array_like
        Soil evaporation (W m⁻²)
    lei : array_like
        Interception evaporation (W m⁻²)
    pet : array_like, optional
        Potential ET (W m⁻²). Used for water pixels.
    water_mask : array_like, optional
        Boolean mask where True indicates water pixels.

    Returns
    -------
    ndarray
        Total latent heat flux (W m⁻²)

    Notes
    -----
    Formula: LE = LEc + LEs + LEi
    Over water, LE = PET.
    """
    lec = np.asarray(lec)
    les = np.asarray(les)
    lei = np.asarray(lei)

    le = lec + les + lei

    if water_mask is not None and pet is not None:
        water_mask = np.asarray(water_mask)
        pet = np.asarray(pet)
        le = np.where(water_mask, pet, le)

    return le


def potential_et(eps: ArrayLike, rn: ArrayLike, g: ArrayLike) -> NDArray:
    """
    Compute potential evapotranspiration (PET) using Priestley-Taylor.

    Parameters
    ----------
    eps : array_like
        Epsilon parameter (0 to 1)
    rn : array_like
        Net radiation (W m⁻²)
    g : array_like
        Soil heat flux (W m⁻²)

    Returns
    -------
    ndarray
        Potential ET as latent heat flux (W m⁻²)

    Notes
    -----
    Formula: PET = PT_ALPHA × ε × (Rn - G)
    """
    eps = np.asarray(eps)
    rn = np.asarray(rn)
    g = np.asarray(g)

    return PT_ALPHA * eps * (rn - g)


# =============================================================================
# ET Fraction and Daily Integration
# =============================================================================


def evaporative_fraction(le: ArrayLike, rn: ArrayLike, g: ArrayLike) -> NDArray:
    """
    Compute evaporative fraction (EF).

    Parameters
    ----------
    le : array_like
        Latent heat flux (W m⁻²)
    rn : array_like
        Net radiation (W m⁻²)
    g : array_like
        Soil heat flux (W m⁻²)

    Returns
    -------
    ndarray
        Evaporative fraction (dimensionless, typically 0 to 1.2)

    Notes
    -----
    Formula: EF = LE / (Rn - G)
    EF represents the fraction of available energy used for ET.
    Values > 1 indicate advection (energy from surroundings).
    """
    le = np.asarray(le)
    rn = np.asarray(rn)
    g = np.asarray(g)

    available_energy = rn - g

    # Avoid division by zero
    ae_safe = np.where(np.abs(available_energy) < 1.0, 1.0, available_energy)
    ef = le / ae_safe

    # Set EF to 0 where available energy is near zero
    ef = np.where(np.abs(available_energy) < 1.0, 0.0, ef)

    return ef


def daily_latent_heat(ef: ArrayLike, rnd: ArrayLike) -> NDArray:
    """
    Compute daily latent heat flux from evaporative fraction.

    Parameters
    ----------
    ef : array_like
        Evaporative fraction (dimensionless)
    rnd : array_like
        Daily average net radiation (W m⁻²)

    Returns
    -------
    ndarray
        Daily latent heat flux (W m⁻²)

    Notes
    -----
    Assumes EF is constant throughout the day (self-preservation hypothesis).
    Formula: LEd = EF × Rnd
    """
    ef = np.asarray(ef)
    rnd = np.asarray(rnd)
    return ef * rnd


def daily_et(led: ArrayLike, daylight_hours: ArrayLike) -> NDArray:
    """
    Convert daily latent heat flux to evapotranspiration depth.

    Parameters
    ----------
    led : array_like
        Daily latent heat flux (W m⁻²)
    daylight_hours : array_like
        Length of daylight period (hours)

    Returns
    -------
    ndarray
        Daily evapotranspiration (mm day⁻¹)

    Notes
    -----
    Formula: ET = (LEd × daylight_hours × 3600) / λv
    Where λv = 2.45 × 10⁶ J kg⁻¹ is the latent heat of vaporization.

    Since water density ≈ 1000 kg m⁻³, 1 kg m⁻² = 1 mm depth.
    """
    led = np.asarray(led)
    daylight_hours = np.asarray(daylight_hours)

    daylight_seconds = daylight_hours * 3600.0
    et_mm = (led * daylight_seconds) / LATENT_HEAT_VAPORIZATION

    return np.maximum(et_mm, 0.0)


def et_fraction(et: ArrayLike, et_reference: ArrayLike) -> NDArray:
    """
    Compute ET fraction (crop coefficient equivalent).

    Parameters
    ----------
    et : array_like
        Actual evapotranspiration (any units)
    et_reference : array_like
        Reference evapotranspiration (same units as et)

    Returns
    -------
    ndarray
        ET fraction (dimensionless)

    Notes
    -----
    Formula: ETf = ET / ETr
    This is equivalent to the crop coefficient (Kc).
    """
    et = np.asarray(et)
    et_reference = np.asarray(et_reference)

    # Avoid division by zero
    etr_safe = np.where(et_reference < 0.01, 0.01, et_reference)
    etf = et / etr_safe

    # Set ETf to 0 where reference is near zero
    etf = np.where(et_reference < 0.01, 0.0, etf)

    return etf


def et_supply_index(le: ArrayLike, pet: ArrayLike) -> NDArray:
    """
    Compute ET Supply Index (ESI).

    Parameters
    ----------
    le : array_like
        Actual latent heat flux (W m⁻²)
    pet : array_like
        Potential ET (W m⁻²)

    Returns
    -------
    ndarray
        ESI (dimensionless, 0 to 1+)

    Notes
    -----
    Formula: ESI = LE / PET
    ESI is an indicator of relative water stress.
    """
    le = np.asarray(le)
    pet = np.asarray(pet)

    # Avoid division by zero
    pet_safe = np.where(pet < 1.0, 1.0, pet)
    esi = le / pet_safe

    # Set ESI to 0 where PET is near zero
    esi = np.where(pet < 1.0, 0.0, esi)

    return esi


# =============================================================================
# Solar Angle Functions (for daily integration)
# =============================================================================


def day_angle(doy: ArrayLike) -> NDArray:
    """
    Compute day angle from day of year.

    Parameters
    ----------
    doy : array_like
        Day of year (1-366)

    Returns
    -------
    ndarray
        Day angle (radians)

    Notes
    -----
    Formula: γ = 2π(doy - 1) / 365
    """
    doy = np.asarray(doy)
    return 2.0 * np.pi * (doy - 1) / 365.0


def solar_declination(doy: ArrayLike) -> NDArray:
    """
    Compute solar declination from day of year.

    Parameters
    ----------
    doy : array_like
        Day of year (1-366)

    Returns
    -------
    ndarray
        Solar declination (degrees)

    Notes
    -----
    Uses Fourier series approximation.
    """
    gamma = day_angle(doy)

    # Fourier coefficients for solar declination
    decl_rad = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.00148 * np.sin(3 * gamma)
    )

    return np.degrees(decl_rad)


def sunrise_hour_angle(doy: ArrayLike, latitude: ArrayLike) -> NDArray:
    """
    Compute sunrise hour angle.

    Parameters
    ----------
    doy : array_like
        Day of year (1-366)
    latitude : array_like
        Latitude (degrees, positive north)

    Returns
    -------
    ndarray
        Sunrise hour angle (degrees)

    Notes
    -----
    Formula: SHA = arccos(-tan(lat) × tan(decl))
    Returns 0 for polar night, 180 for polar day.
    """
    decl = solar_declination(doy)

    lat_rad = np.radians(np.asarray(latitude))
    decl_rad = np.radians(decl)

    # cos(SHA) = -tan(lat) * tan(decl)
    cos_sha = -np.tan(lat_rad) * np.tan(decl_rad)

    # Handle polar day/night
    cos_sha = np.clip(cos_sha, -1.0, 1.0)

    sha_rad = np.arccos(cos_sha)
    return np.degrees(sha_rad)


def sunrise_hour(doy: ArrayLike, latitude: ArrayLike) -> NDArray:
    """
    Compute local sunrise hour.

    Parameters
    ----------
    doy : array_like
        Day of year (1-366)
    latitude : array_like
        Latitude (degrees, positive north)

    Returns
    -------
    ndarray
        Local sunrise hour (0-24)

    Notes
    -----
    Formula: sunrise = 12 - SHA / 15
    """
    sha = sunrise_hour_angle(doy, latitude)
    return 12.0 - sha / 15.0


def daylight_hours(doy: ArrayLike, latitude: ArrayLike) -> NDArray:
    """
    Compute daylight hours.

    Parameters
    ----------
    doy : array_like
        Day of year (1-366)
    latitude : array_like
        Latitude (degrees, positive north)

    Returns
    -------
    ndarray
        Daylight hours (0-24)

    Notes
    -----
    Formula: daylight = 2 × SHA / 15
    """
    sha = sunrise_hour_angle(doy, latitude)
    return 2.0 * sha / 15.0

"""Tools for simulation of transients."""

import copy
from collections import OrderedDict

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table
from numpy import random
from scipy.interpolate import InterpolatedUnivariateSpline as Spline1d
from astropy.coordinates import SkyCoord, SkyOffsetFrame
from astropy import units as u

from .utils import alias_map

__all__ = ['zdist', 'realize_lcs']

WHOLESKY_SQDEG = 4. * np.pi * (180. / np.pi) ** 2


def zdist(zmin, zmax, time=365.25, area=1.,
          ratefunc=lambda z: 1.e-4,
          cosmo=FlatLambdaCDM(H0=70.0, Om0=0.3)):
    """Generate a distribution of redshifts.

    Generates the correct redshift distribution and number of SNe, given
    the input volumetric SN rate, the cosmology, and the observed area and
    time.

    Parameters
    ----------
    zmin, zmax : float
        Minimum and maximum redshift.
    time : float, optional
        Time in days (default is 1 year).
    area : float, optional
        Area in square degrees (default is 1 square degree). ``time`` and
        ``area`` are only used to determine the total number of SNe to
        generate.
    ratefunc : callable
        A callable that accepts a single float (redshift) and returns the
        comoving volumetric rate at each redshift in units of yr^-1 Mpc^-3.
        The default is a function that returns ``1.e-4``.
    cosmo : `~astropy.cosmology.Cosmology`, optional
        Cosmology used to determine volume. The default is a FlatLambdaCDM
        cosmology with ``Om0=0.3``, ``H0=70.0``.

    Examples
    --------

    Loop over the generator:

    >>> for z in zdist(0.0, 0.25):
    ...     print(z)
    ...
    0.151285827576
    0.204078030595
    0.201009196731
    0.181635472172
    0.17896188781
    0.226561237264
    0.192747368762

    This tells us that in one observer-frame year, over 1 square
    degree, 7 SNe occured at redshifts below 0.35 (given the default
    volumetric SN rate of 10^-4 SNe yr^-1 Mpc^-3). The exact number is
    drawn from a Poisson distribution.

    Generate the full list of redshifts immediately:

    >>> zlist = list(zdist(0., 0.25))

    Define a custom volumetric rate:

    >>> def snrate(z):
    ...     return 0.5e-4 * (1. + z)
    ...
    >>> zlist = list(zdist(0., 0.25, ratefunc=snrate))

    """

    # Get comoving volume in each redshift shell.
    z_bins = 100  # Good enough for now.
    z_binedges = np.linspace(zmin, zmax, z_bins + 1)
    z_binctrs = 0.5 * (z_binedges[1:] + z_binedges[:-1])
    sphere_vols = cosmo.comoving_volume(z_binedges).value
    shell_vols = sphere_vols[1:] - sphere_vols[:-1]

    # SN / (observer year) in shell
    shell_snrate = np.array([shell_vols[i] *
                             ratefunc(z_binctrs[i]) / (1.+z_binctrs[i])
                             for i in range(z_bins)])

    # SN / (observer year) within z_binedges
    vol_snrate = np.zeros_like(z_binedges)
    vol_snrate[1:] = np.add.accumulate(shell_snrate)

    # Create a ppf (inverse cdf). We'll use this later to get
    # a random SN redshift from the distribution.
    snrate_cdf = vol_snrate / vol_snrate[-1]
    snrate_ppf = Spline1d(snrate_cdf, z_binedges, k=1)

    # Total numbe of SNe to simulate.
    nsim = vol_snrate[-1] * (time/365.25) * (area/WHOLESKY_SQDEG)

    for i in range(random.poisson(nsim)):
        yield float(snrate_ppf(random.random()))


OBSERVATIONS_ALIASES = OrderedDict([
    ('time', set(['time', 'date', 'jd', 'mjd', 'mjdobs', 'mjd_obs'])),
    ('band', set(['band', 'bandpass', 'filter', 'flt'])),
    ('zp', set(['zp', 'zpt', 'zeropoint', 'zero_point'])),
    ('zpsys', set(['zpsys', 'zpmagsys', 'magsys'])),
    ('gain', set(['gain'])),
    ('skynoise', set(['skynoise'])),
    #('RA_list', set(['ra_list', 'Ra_list', 'RA', 'ra'])),
    #('DEC_list', set(['dec_list', 'Dec_list', 'DEC', 'dec'])),
])

OBSERVATIONS_REQUIRED_ALIASES = ('time', 'band', 'zp', 'zpsys', 'gain',
                                 'skynoise')

def is_in_footprint(
        self,
        obs_loc:SkyCoord,
        obj_loc:SkyCoord,
    ):
    """
    Returns a boolean value:
    - if the location of the object, obj_loc,
        is in the observation footprint, obj_loc, return True
    - else, return False
    """
###################################################################
    # This will be something astropy can do, surely!

    # For now, assume that the observation is made if the
    # object is within a 1.51 deg x 1.51 deg square around the observation
    # NOTE: The idea is correct *BUT* this doesn't work in these coordinates as you'd intend
    # (e.g., at the pole...).
    # You need an astropy transformation
    offset_frame = SkyOffsetFrame(origin=obs_loc)
    
    #print(obj_loc.ra.deg, obj_loc.dec.deg)
    obj_loc_offset = obj_loc.transform_to(offset_frame)
    #print(obj_loc_offset)
    # Check if the object is within the 1.51 deg x 1.51 deg square

    return (abs(obj_loc_offset.lon.deg) < self.fov_deg) and (abs(obj_loc_offset.lat.deg) < self.fov_deg)
#

def is_in_footprint2(
        obs_loc:SkyCoord,
        obj_loc:SkyCoord,
        fov_deg = 1.51,# In degrees
):
    """
    Determines if the observed object is within the footprint of the observation.
    For now, the footprint is assumed circular (which sort of mimicks LSST),
    with a default value of 1.51 deg.
    
    """
    fov_rad = fov_deg * np.pi / 180.
    obs_ra = obs_loc.ra.rad[:, np.newaxis]  # Shape: (n_obs, 1)
    obs_dec = obs_loc.dec.rad[:, np.newaxis]  # Shape: (n_obs, 1)
    
    obs_x = np.cos(obs_dec) * np.cos(obs_ra)
    obs_y = np.cos(obs_dec) * np.sin(obs_ra)
    obs_z = np.sin(obs_dec)
    
    # Convert targets to 3D unit vectors
    # Handle both single coordinate and array of coordinates
    if obj_loc.isscalar:
        target_ra = np.array([[obj_loc.ra.rad]])  # Shape: (1, 1)
        target_dec = np.array([[obj_loc.dec.rad]])  # Shape: (1, 1)
    else:
        target_ra = obj_loc.ra.rad[np.newaxis, :]  # Shape: (1, n_targets)
        target_dec = obj_loc.dec.rad[np.newaxis, :]  # Shape: (1, n_targets)
    
    target_x = np.cos(target_dec) * np.cos(target_ra)
    target_y = np.cos(target_dec) * np.sin(target_ra)
    target_z = np.sin(target_dec)
    
    # Calculate dot products (cosine of separation angle)
    dot_product = obs_x * target_x + obs_y * target_y + obs_z * target_z
    
    # Clamp to avoid numerical issues with arccos
    dot_product = np.clip(dot_product, -1.0, 1.0)
    
    # Total angular separation
    total_separation_rad = np.arccos(dot_product)
    in_footprint = np.abs(total_separation_rad) < fov_rad
    
    # If we have a single target, return a 1D array for easier indexing
    if obj_loc.isscalar:
        return in_footprint.flatten()
    else:
        return in_footprint
#Is_in_footprint2 = np.vectorize(is_in_footprint2)

def realize_lcs(observations, model, params, thresh=None,
                trim_observations=False, scatter=True,# RA_list=None, Dec_list=None
                pointings_provided=False,
                ):
    """Realize data for a set of SNe given a set of observations.

    Parameters
    ----------
    observations : `~astropy.table.Table` or `~numpy.ndarray`
        Table of observations. Must contain the following column names:
        ``band``, ``time``, ``zp``, ``zpsys``, ``gain``, ``skynoise``.
    model : `sncosmo.Model`
        The model to use in the simulation.
    params : list (or generator) of dict
        List of parameters to feed to the model for realizing each light curve.
    thresh : float, optional
        If given, light curves are skipped (not returned) if none of the data
        points have signal-to-noise greater than ``thresh``.
    trim_observations : bool, optional
        If True, only observations with times between
        ``model.mintime()`` and ``model.maxtime()`` are included in
        result table for each SN. Default is False.
    scatter : bool, optional
        If True, the ``flux`` value of the realized data is calculated by
        adding  a random number drawn from a Normal Distribution with a
        standard deviation equal to the ``fluxerror`` of the observation to
        the bandflux value of the observation calculated from model. Default
        is True.
    pointing_provided : bool, optional
        If True, the ``ra_list`` and ``dec_list`` in the observational file are read.
        Only observations which are within the footprint of the observatory
        are kept. 
    Returns
    -------
    sne : list of `~astropy.table.Table`
        Table of realized data for each item in ``params``.

    Notes
    -----
    ``skynoise`` is the image background contribution to the flux measurement
    error (in units corresponding to the specified zeropoint and zeropoint
    system). To get the error on a given measurement, ``skynoise`` is added
    in quadrature to the photon noise from the source.

    It is left up to the user to calculate ``skynoise`` as they see fit as the
    details depend on how photometry is done and possibly how the PSF is
    is modeled. As a simple example, assuming a Gaussian PSF, and perfect
    PSF photometry, ``skynoise`` would be ``4 * pi * sigma_PSF * sigma_pixel``
    where ``sigma_PSF`` is the standard deviation of the PSF in pixels and
    ``sigma_pixel`` is the background noise in a single pixel in counts.

    """

    RESULT_COLNAMES = ('time', 'band', 'flux', 'fluxerr', 'zp', 'zpsys')
    lcs = []

    # Copy model so we don't mess up the user's model.
    model = copy.copy(model)

    # get observations as a Table
    if not isinstance(observations, Table):
        if isinstance(observations, np.ndarray):
            observations = Table(observations)
        else:
            raise ValueError("observations not understood")

    # map column name aliases
    colname = alias_map(observations.colnames, OBSERVATIONS_ALIASES,
                        required=OBSERVATIONS_REQUIRED_ALIASES)

    # result dtype used when there are no observations
    band_dtype = observations[colname['band']].dtype
    zpsys_dtype = observations[colname['zpsys']].dtype
    result_dtype = ('f8', band_dtype, 'f8', 'f8', 'f8', zpsys_dtype)

    for p in params:
        model.set(**p)

        # Select times for output that fall within tmin and tmax of the model
        if trim_observations:
            mask = ((observations[colname['time']] > model.mintime()) &
                    (observations[colname['time']] < model.maxtime()))
            snobs_time_filtered = observations[mask]
        else:
            snobs_time_filtered = observations
        
        # Apply pointing-based filtering if requested
        if pointings_provided:
            ra = model.get('ra')
            dec = model.get('dec')
            obj_sky_coord = SkyCoord(ra=ra, dec=dec, unit='deg')
            obs_sky_coord = SkyCoord(ra=snobs_time_filtered['fieldRA'], 
                                   dec=snobs_time_filtered['fieldDec'], unit='deg')
            #print(obs_sky_coord)
            mask_footprint = is_in_footprint2(obs_sky_coord, obj_sky_coord)
            snobs = snobs_time_filtered[mask_footprint]
        else:
            snobs = snobs_time_filtered

        # explicitly detect no observations and add an empty table
        if len(snobs) == 0:
            if thresh is None:
                lcs.append(Table(names=RESULT_COLNAMES,
                                 dtype=result_dtype, meta=p))
            continue

        flux = model.bandflux(snobs[colname['band']],
                              snobs[colname['time']],
                              zp=snobs[colname['zp']],
                              zpsys=snobs[colname['zpsys']])

        fluxerr = np.sqrt(snobs[colname['skynoise']]**2 +
                          np.abs(flux) / snobs[colname['gain']])

        # Scatter fluxes by the fluxerr
        # np.atleast_1d is necessary here because of an apparent bug in
        # np.random.normal: when the inputs are both length 1 arrays,
        # the output is a Python float!
        if scatter:
            flux = np.atleast_1d(np.random.normal(flux, fluxerr))

        # Check if any of the fluxes are significant
        if thresh is not None and not np.any(flux/fluxerr > thresh):
            continue

        data = [snobs[colname['time']], snobs[colname['band']], flux, fluxerr,
                snobs[colname['zp']], snobs[colname['zpsys']]]

        lcs.append(Table(data, names=RESULT_COLNAMES, meta=p))

    return lcs

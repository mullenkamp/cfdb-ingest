"""
Pressure and geopotential height on ECMWF model levels (hybrid sigma-pressure), for the WPS export.

The arithmetic is ECMWF's ``compute_geopotential_on_ml.py`` (the alpha term included; constants as in that script),
the same as the prototype converter that drove the paid-feed WRF test (``wrf-forecasts``
``planning/prototype/paid_feed_wrf_test/feedlib.py``). WPS's own ``calc_ecmwf_p`` cannot be used: it fails when the
upper levels (1-43) are absent.

Half level ``k`` (0 = model top .. 137 = surface for L137) has pressure ``a[k] + b[k] * ps``; full level ``k`` lies
between half levels ``k - 1`` and ``k``. Heights are integrated upward from the surface geopotential, level by
level, over whole arrays: the inputs may carry any leading shape (a lead axis), and every operation is elementwise.
"""

from typing import Callable, Iterator, Sequence, Tuple

import numpy as np

RD = 287.06  # J kg-1 K-1, as ECMWF's script
G = 9.80665  # m s-2
EPS_V = 0.609133  # Rv / Rd - 1


def half_level_pressure(a: np.ndarray, b: np.ndarray, ps: np.ndarray, k: int) -> np.ndarray:
    """Pressure (Pa) of half level ``k``."""
    return a[k] + b[k] * ps


def _refuse_nan(name: str, arr: np.ndarray) -> None:
    if np.isnan(arr).any():
        raise ValueError(f'{name} holds missing values; refusing to integrate heights through them')


def check_levels(levels: Sequence[int], n_half: int) -> None:
    """``levels`` must be contiguous, ascending, end at the surface (``n_half - 1``) and start at 2 or below it: the
    top full level needs ECMWF's special case (its upper half level has zero pressure), which this does not implement."""
    levels = [int(k) for k in levels]
    if not levels:
        raise ValueError('no model levels')
    if levels[0] < 2:
        raise ValueError(f'model level {levels[0]} is not supported (level 1 needs the model-top special case)')
    if levels != list(range(levels[0], n_half)):
        raise ValueError(f'model levels must be contiguous and end at {n_half - 1}; got {levels[0]}..{levels[-1]} ({len(levels)})')


def full_level_fields(
    t_of: Callable[[int], np.ndarray],
    q_of: Callable[[int], np.ndarray],
    ps: np.ndarray,
    zs: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    levels: Sequence[int],
) -> Iterator[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Yield ``(k, t, q, p_full, ght)`` for each full level, from the surface upward.

    ``t_of(k)`` / ``q_of(k)`` return level ``k``'s temperature (K) and specific humidity (kg/kg, already >= 0); they
    are called once per level, so a caller can read one level row at a time. ``ps`` is surface pressure (Pa, from
    ``exp(lnsp)``, never ``sp``) and ``zs`` the surface geopotential (m2 s-2), both shaped like one level. ``ght`` is
    geopotential height (m) and ``p_full`` the full-level pressure (Pa), the mean of the two half levels.
    """
    a = np.asarray(a, dtype='float64')
    b = np.asarray(b, dtype='float64')
    check_levels(levels, len(a))
    ps = np.asarray(ps, dtype='float64')
    _refuse_nan('surface pressure', ps)
    z_half = np.array(zs, dtype='float64', copy=True)
    _refuse_nan('surface geopotential', z_half)
    for k in reversed([int(k) for k in levels]):
        t = np.asarray(t_of(k), dtype='float64')
        q = np.asarray(q_of(k), dtype='float64')
        _refuse_nan(f'temperature on level {k}', t)
        _refuse_nan(f'specific humidity on level {k}', q)
        ph_lo = half_level_pressure(a, b, ps, k)  # the lower (surface-side) half level
        ph_up = half_level_pressure(a, b, ps, k - 1)
        tv = t * (1.0 + EPS_V * q)
        dlnp = np.log(ph_lo / ph_up)
        alpha = 1.0 - ph_up / (ph_lo - ph_up) * dlnp
        ght = (z_half + alpha * RD * tv) / G
        z_half = z_half + RD * tv * dlnp
        yield k, t, q, 0.5 * (ph_up + ph_lo), ght

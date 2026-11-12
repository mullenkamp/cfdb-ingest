"""Model-level pressure and height (``cfdb_ingest.hybrid``): real columns against the prototype, and the closed form."""

import json
import pathlib

import numpy as np
import pytest

from cfdb_ingest import hybrid, thermo

REF = json.loads((pathlib.Path(__file__).parent / 'data' / 'hybrid_reference.json').read_text())


def _column(col):
    """(levels, a, b, t(k), q(k), ps, zs) for one reference column, as cfdb_to_int feeds hybrid (q clipped at 0)."""
    levels = REF['levels']
    pv = np.asarray(REF['pv'])
    a, b = pv[: len(pv) // 2], pv[len(pv) // 2 :]
    t = dict(zip(levels, col['t']))
    q = dict(zip(levels, col['q']))
    return levels, a, b, (lambda k: np.array([t[k]])), (lambda k: np.clip(np.array([q[k]]), 0.0, None)), np.exp(np.array([col['lnsp']])), np.array([col['z']])


def _within_one_ulp(ours, proto):
    """The prototype computed in float64 and wrote float32: ours, rounded the same way, must land within one float32 ulp."""
    ours32 = np.float32(ours)
    return abs(float(ours32) - float(proto)) <= float(np.spacing(np.float32(proto)))


@pytest.mark.parametrize('c', range(len(REF['columns'])))
def test_real_column_matches_the_prototype(c):
    """
    PRESSURE, HGT and RH on every level equal what the prototype wrote for the run that drove the 144 h WRF test.
    The full-level heights have no closed form, so this is the test a missing alpha term, a wrong half-level pairing
    or a wrong constant fails: those move HGT by 0.8 m (RD 287.05) to 260 m (no alpha), against a float32 ulp here.
    """
    col = REF['columns'][c]
    levels, a, b, t_of, q_of, ps, zs = _column(col)
    proto = col['prototype']
    seen = []
    for k, t, q, p_full, ght in hybrid.full_level_fields(t_of, q_of, ps, zs, a, b, levels):
        i = levels.index(k)
        assert _within_one_ulp(p_full[0], proto['PRESSURE'][i]), (k, p_full[0], proto['PRESSURE'][i])
        assert _within_one_ulp(ght[0], proto['HGT'][i]), (k, ght[0], proto['HGT'][i])
        rh = thermo.rh_from_q_t_p(q, t, p_full)[0] * 100.0
        assert _within_one_ulp(rh, proto['RH'][i]), (k, rh, proto['RH'][i])
        seen.append(k)
    assert seen == levels[::-1]  # surface first, every level once


def test_isothermal_dry_full_levels_lie_strictly_between_the_closed_form_half_levels():
    """
    In an isothermal dry column the half-level heights have a closed form, zs/g + R T / g ln(ps / p_half), that does
    not depend on the implementation. Each full level must lie strictly between its two half levels: without the
    alpha term it would sit exactly on the lower one, so this also fails a dropped alpha.
    """
    pv = np.asarray(REF['pv'])
    a, b = pv[:138], pv[138:]
    levels = list(range(44, 138))
    ps, zs, T = np.array([95000.0]), np.array([500.0 * hybrid.G]), 250.0

    def closed(k):
        return zs[0] / hybrid.G + hybrid.RD * T / hybrid.G * np.log(ps[0] / (a[k] + b[k] * ps[0]))

    n = 0
    for k, t, q, p_full, ght in hybrid.full_level_fields(lambda k: np.array([T]), lambda k: np.array([0.0]), ps, zs, a, b, levels):
        lo, up = closed(k), closed(k - 1)
        assert lo + 1e-6 < ght[0] < up - 1e-6, (k, lo, ght[0], up)
        n += 1
    assert n == len(levels)


def test_full_levels_lie_between_their_half_levels_on_a_real_column():
    col = REF['columns'][2]
    levels, a, b, t_of, q_of, ps, zs = _column(col)
    for k, t, q, p_full, ght in hybrid.full_level_fields(t_of, q_of, ps, zs, a, b, levels):
        assert a[k - 1] + b[k - 1] * ps[0] < p_full[0] < a[k] + b[k] * ps[0]


def test_leading_axes_broadcast_elementwise():
    """A lead axis in front gives each column's own answer (cfdb_to_int integrates whole lead rows at once)."""
    cols = REF['columns']
    levels = REF['levels']
    pv = np.asarray(REF['pv'])
    a, b = pv[:138], pv[138:]
    t = {k: np.array([[c['t'][i] for c in cols]]) for i, k in enumerate(levels)}
    q = {k: np.array([[max(c['q'][i], 0.0) for c in cols]]) for i, k in enumerate(levels)}
    ps = np.exp(np.array([[c['lnsp'] for c in cols]]))
    zs = np.array([[c['z'] for c in cols]])
    stacked = {k: g for k, _, _, _, g in hybrid.full_level_fields(t.__getitem__, q.__getitem__, ps, zs, a, b, levels)}
    for j, col in enumerate(cols):
        l1, a1, b1, t_of, q_of, ps1, zs1 = _column(col)
        single = {k: g for k, _, _, _, g in hybrid.full_level_fields(t_of, q_of, ps1, zs1, a1, b1, l1)}
        assert all(stacked[k][0, j] == single[k][0] for k in levels)


@pytest.mark.parametrize(
    'levels, match',
    [([1, 2, 3], 'level 1'), (list(range(44, 100)) + list(range(101, 138)), 'contiguous'), (list(range(44, 137)), 'contiguous'), ([], 'no model levels')],
)
def test_level_sets_are_refused(levels, match):
    with pytest.raises(ValueError, match=match):
        hybrid.check_levels(levels, 138)


@pytest.mark.parametrize('which', ['t', 'q', 'ps', 'zs'])
def test_missing_values_are_refused(which):
    col = REF['columns'][0]
    levels, a, b, t_of, q_of, ps, zs = _column(col)
    nan = np.array([np.nan])
    t_bad = (lambda k: nan) if which == 't' else t_of
    q_bad = (lambda k: nan) if which == 'q' else q_of
    with pytest.raises(ValueError, match='missing values'):
        list(hybrid.full_level_fields(t_bad, q_bad, nan if which == 'ps' else ps, nan if which == 'zs' else zs, a, b, levels))

"""
Synthetic ECMWF dissemination-feed cycle (test fixture generator), built the way ECMWF builds the real files.

The quirks reproduced (each measured on ECMWF's 2026-11-04 test delivery):

- two GRIB editions in one file: GRIB1 ``grid_simple`` for surface and soil, GRIB2 ``grid_ccsds`` for model levels
  and ``mucape``; ECMWF's local section (class od, stream oper, expver 0001, process 161) on both;
- two areas: west from 157 E, east across 180 (GRIB1 origin -180, GRIB2 origin 180); the 180 column is in both and
  each copy is packed on its own, so the copies differ within one packing step and scale factors differ per area;
- messages interleaved in the file (fixed seed);
- ``t``/``q``/``u``/``v`` on hybrid levels (contiguous, ending at 137) and ``lnsp``/``z`` on hybrid level 1, every
  one carrying the real L137 ``pv`` (float32 values); ``z`` at every step;
- soil ``stl1-4`` / ``swvl1-4`` on ``depthBelowLandLayer`` at the layer tops (0, 7, 28, 100 cm), ``swvl1`` with a
  -2.27e-13 cell (GRIB rounding);
- ``ci`` constant zero (``bitsPerValue = 0``), ``sst`` with values over land and no bitmap, accumulations zero at
  step 0, ``lsm`` only in a separate ``an`` file, optional ``sithick`` with a bitmap;
- ``sp`` deliberately 500 Pa off ``exp(lnsp)`` (the real gap reaches 1,200 Pa), so a test can tell them apart;
- ``q`` slightly negative in one top-level cell, so the export's clip at 0 is exercised.

Fields are closed forms of (lat, lon, step, level) so tests can check values. Grid spacing ``dlon`` (default 1 deg:
24 + 5 columns, 25 rows) keeps fixtures sub-second.

``faults`` plants one defect for refusal tests: ``('drop', short, step, area)`` (area 'W', 'E' or None for both),
``('seam', kelvin)`` (shift the east copy of the 180 column of ``t`` at the last step by that much), ``('pv', step)`` (perturb
one message's coefficients), ``('stl_level', 2, 28)`` (file stl2 at 28 cm), ``('an', '2t')`` (deliver 2t as an
analysis), ``('expver', step)`` (another run's expver on one message), ``('window', step, hours[, short])``
(``mx2t``/``mn2t``, or only ``short``, at that step over another window), ``('accum_range', short, step[, start])`` (an explicit accumulation from ``start``; default
the last hour, not step 0), ``('an_extra', short)`` (a second, unmapped field in the ``an`` file).

The full order's other surface fields (``cp``, ``sf``, ``e``, ``pev``, ``ssr``, ``str``, ``tcc``, and ``mx2t``/``mn2t``
with the order's windows and step-0 placeholder) are in every step, and model levels only in the 3-hourly steps to
144 h, as on the real files.
"""

import pathlib
import random
import sys

import numpy as np

from cfdb_ingest.hybrid import G

LA1, LA2 = -29.0, -53.0
W_LO1, W_LO2 = 157.0, 180.0
E_LO2 = 184.0
STEPS = (0, 3, 6)
LEVELS = (135, 136, 137)
SOIL_TOPS = (0, 7, 28, 100)
SOIL_BOTTOMS = (7, 28, 100, 289)
SP_OFFSET_PA = 500.0
SWVL_NEGATIVE = -2.2737367544323206e-13
Q_NEGATIVE = -1e-9

# ECMWF L137 half-level coefficients as the feed carries them (276 pv values; a then b). Public table.
L137_PV = None  # set at the end of the module


def _axes(dlon):
    lats = LA1 - np.arange(int(round((LA1 - LA2) / dlon)) + 1) * dlon  # north -> south, as on file
    w = W_LO1 + np.arange(int(round((W_LO2 - W_LO1) / dlon)) + 1) * dlon
    e = W_LO2 + np.arange(int(round((E_LO2 - W_LO2) / dlon)) + 1) * dlon
    return lats, w, e


def terrain(lat, lon):
    """Orography (m): one island ridge near 172 E, 42 S; sea elsewhere."""
    h = 2200.0 * np.exp(-(((lat + 42.0) / 3.0) ** 2 + ((lon - 172.0) / 1.8) ** 2)) - 150.0
    return np.maximum(h, 0.0)


def land_fraction(lat, lon):
    return np.clip(terrain(lat, lon) / 60.0, 0.0, 1.0)


def surface_pressure(lat, lon, step):
    return 101300.0 * np.exp(-terrain(lat, lon) / 8000.0) + 150.0 * np.sin(np.radians(lon * 3.0) + step / 10.0)


def model_t(lat, lon, step, level, ps):
    a, b = L137_PV[:138], L137_PV[138:]
    p = 0.5 * (a[level - 1] + b[level - 1] * ps + a[level] + b[level] * ps)
    return np.maximum(216.65, 288.15 * (p / 101325.0) ** 0.1903) + 0.5 * np.cos(np.radians(lat * 4.0)) + 0.01 * step


def model_q(lat, lon, step, level, ps):
    a, b = L137_PV[:138], L137_PV[138:]
    p = 0.5 * (a[level - 1] + b[level - 1] * ps + a[level] + b[level] * ps)
    return 0.012 * (p / 101325.0) ** 3 + 2e-6 + 1e-4 * np.sin(np.radians(lon)) ** 2


SFC = {
    '2t': lambda la, lo, s: 285.0 + 0.3 * (la + 41.0) - 0.0065 * terrain(la, lo) + 0.05 * s,
    '2d': lambda la, lo, s: 280.0 + 0.2 * (la + 41.0) - 0.0065 * terrain(la, lo),
    '10u': lambda la, lo, s: 5.0 + 3.0 * np.sin(np.radians(lo * 5.0)),
    '10v': lambda la, lo, s: -2.0 + 2.0 * np.cos(np.radians(la * 5.0)),
    '100u': lambda la, lo, s: 7.0 + 3.0 * np.sin(np.radians(lo * 5.0)),
    '100v': lambda la, lo, s: -3.0 + 2.0 * np.cos(np.radians(la * 5.0)),
    'msl': lambda la, lo, s: 101500.0 + 300.0 * np.sin(np.radians(la * 6.0)),
    'skt': lambda la, lo, s: 286.0 + 0.3 * (la + 41.0),
    'sst': lambda la, lo, s: 287.0 + 0.25 * (la + 41.0) + 0.002 * s,  # values over land too, no bitmap
    'sd': lambda la, lo, s: np.where(terrain(la, lo) > 1500.0, 0.05, 0.0),
    'rsn': lambda la, lo, s: 250.0 + 0.5 * (la + 41.0) + 0.2 * (lo - 170.0),
    'tp': lambda la, lo, s: 0.0004 * s * (1.0 + np.cos(np.radians(lo * 7.0)) ** 2),
    'ssrd': lambda la, lo, s: 2.0e6 * s * (1.0 + 0.1 * np.cos(np.radians(la * 3.0))),
    'strd': lambda la, lo, s: 1.1e6 * s * (1.0 + 0.01 * (la + 41.0)),
    'tcwv': lambda la, lo, s: 20.0 + 5.0 * np.sin(np.radians(la * 4.0)),
    'ci': lambda la, lo, s: 0.0 * la,
    'tcc': lambda la, lo, s: 0.5 + 0.01 * (la + 41.0) + 0.005 * (lo - 170.0),  # not in the WRF mapping: the WRF reader must ignore it
    # the rest of the order (the raw datasets; the WRF reader ignores them too)
    'cp': lambda la, lo, s: 0.0001 * s * (1.0 + np.sin(np.radians(la * 7.0)) ** 2),
    'sf': lambda la, lo, s: 0.00002 * s * (1.0 + np.cos(np.radians(lo * 11.0)) ** 2) * (la < -38.0),
    'e': lambda la, lo, s: -0.00005 * s * (1.0 + 0.1 * np.cos(np.radians(lo * 3.0))),  # negative by convention
    'pev': lambda la, lo, s: -0.0001 * s * (1.0 + 0.02 * (la + 41.0)),
    'ssr': lambda la, lo, s: 1.6e6 * s * (1.0 + 0.1 * np.cos(np.radians(la * 3.0))),
    'str': lambda la, lo, s: -2.5e5 * s * (1.0 + 0.01 * (lo - 170.0)),  # negative by convention
}
ACCUMULATED = ('tp', 'ssrd', 'strd', 'cp', 'sf', 'e', 'pev', 'ssr', 'str')
# mx2t / mn2t: "since previous post-processing", so the window follows the order's step list (1 h to 90 h, 3 h to
# 144 h, 6 h after), and step 0 is ECMWF's placeholder 0 K with stepRange '0' (as on the real files)
WINDOWED = {
    'mx2t': lambda la, lo, s: 287.0 + 0.3 * (la + 41.0) - 0.0065 * terrain(la, lo) + 0.05 * s,
    'mn2t': lambda la, lo, s: 283.0 + 0.3 * (la + 41.0) - 0.0065 * terrain(la, lo) + 0.05 * s,
}


def window_hours(step: int) -> int:
    """The order's window for ``mx2t``/``mn2t`` at ``step``: 1 h to 90 h, 3 h to 144 h, then 6 h."""
    return 1 if step <= 90 else 3 if step <= 144 else 6


def _extras(extra):
    """``extra`` as (shortName, typeOfLevel, level) tuples: None, a shortName (on the surface), or a list of either."""
    if extra is None:
        return []
    items = [extra] if isinstance(extra, (str, tuple)) else list(extra)
    return [(x, 'surface', 0) if isinstance(x, str) else tuple(x) for x in items]


def has_model_levels(step: int) -> bool:
    """The order's model levels are 3-hourly to 144 h."""
    return step % 3 == 0 and step <= 144
SOIL_T = lambda la, lo, s, n: 284.0 - 0.5 * n + 0.2 * (la + 41.0)  # noqa: E731
SOIL_M = lambda la, lo, s, n: 0.25 + 0.02 * n + 0.05 * np.cos(np.radians(lo * 9.0))  # noqa: E731


def _require_eccodes():
    try:
        import eccodes
    except ImportError as e:
        raise ImportError("the feed fixture needs the 'ifs' extra: pip install 'cfdb-ingest[ifs]'") from e
    return eccodes


def _new(ec, edition, area, dlon, date, time, step, data_type='fc'):
    sample = 'regular_ll_sfc_grib1' if edition == 1 else 'regular_ll_sfc_grib2'
    h = ec.codes_grib_new_from_samples(sample)
    if edition == 2:
        ec.codes_set(h, 'setLocalDefinition', 1)
        ec.codes_set(h, 'localDefinitionNumber', 1)
    lats, w, e = _axes(dlon)
    lons = w if area == 'W' else e
    lo1, lo2 = float(lons[0]), float(lons[-1])
    if edition == 1 and area == 'E':
        lo1, lo2 = lo1 - 360.0, lo2 - 360.0  # GRIB1 spells the east origin -180
    for k, v in (
        ('Ni', len(lons)), ('Nj', len(lats)),
        ('latitudeOfFirstGridPointInDegrees', LA1), ('latitudeOfLastGridPointInDegrees', LA2),
        ('longitudeOfFirstGridPointInDegrees', lo1), ('longitudeOfLastGridPointInDegrees', lo2),
        ('iDirectionIncrementInDegrees', dlon), ('jDirectionIncrementInDegrees', dlon),
    ):
        ec.codes_set(h, k, v)
    for k, v in (('class', 'od'), ('stream', 'oper'), ('type', data_type), ('expver', '0001'), ('generatingProcessIdentifier', 161)):
        ec.codes_set(h, k, v)
    ec.codes_set(h, 'dataDate', date)
    ec.codes_set(h, 'dataTime', time)
    ec.codes_set(h, 'stepRange', str(step))
    return h, lats, lons


def _pack(ec, h, values, bits, edition):
    if edition == 2:
        ec.codes_set(h, 'packingType', 'grid_ccsds')
    ec.codes_set(h, 'bitsPerValue', bits)
    ec.codes_set_values(h, np.asarray(values, dtype='float64').ravel())
    return ec.codes_get_message(h)


def write_cycle(out_dir, init='2026-11-04T00', steps=STEPS, levels=LEVELS, dlon=1.0, feed='a1', sithick=False, faults=(),
                extra=None):
    """Write one cycle (``an`` file + one ``fc`` file per step) into ``out_dir``. Returns the paths. ``extra`` adds fields
    to every step, as ECMWF might: a GRIB1 shortName on the surface (e.g. ``'lcc'``), or ``(shortName, typeOfLevel,
    level)`` tuples (e.g. ``('t', 'isobaricInhPa', 850)``), or a list of either."""
    ec = _require_eccodes()
    faults = list(faults)
    init64 = np.datetime64(init, 'm')
    date = int(np.datetime_as_string(init64, unit='D').replace('-', ''))
    hour = int(str(init64)[11:13])
    base = f'{date}T{hour:02d}0000Z'
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pv = np.asarray(L137_PV, dtype='float64')
    an_short = next((f[1] for f in faults if f[0] == 'an'), None)

    def dropped(short, step, area):
        return any(f[0] == 'drop' and f[1] == short and f[2] == step and f[3] in (None, area) for f in faults)

    def grid(area, fn):
        lats, w, e = _axes(dlon)
        lon2, lat2 = np.meshgrid(w if area == 'W' else e, lats)
        return fn(lat2, lon2)

    def seam_shift(area, values, short, step):
        for f in faults:
            if f[0] == 'seam' and area == 'E' and short == 't' and step == steps[-1]:
                values = values.copy()
                values[:, 0] += f[1]
        return values

    def coords(area):
        lats, w, e = _axes(dlon)
        lon2, lat2 = np.meshgrid(w if area == 'W' else e, lats)
        return lat2, lon2

    paths = []
    # the analysis file: lsm only (and a planted analysis field)
    an_msgs = []
    for area in ('W', 'E'):
        h, _, _ = _new(ec, 1, area, dlon, date, hour * 100, 0, data_type='an')
        ec.codes_set(h, 'shortName', 'lsm')
        an_msgs.append(_pack(ec, h, grid(area, land_fraction), 8, 1))
        ec.codes_release(h)
        for x_short in (f[1] for f in faults if f[0] == 'an_extra'):  # a second field in the an file, unmapped
            h, _, _ = _new(ec, 1, area, dlon, date, hour * 100, 0, data_type='an')
            ec.codes_set(h, 'shortName', x_short)
            an_msgs.append(_pack(ec, h, grid(area, lambda la, lo: 1.0 + 0.01 * (la + 41.0)), 8, 1))
            ec.codes_release(h)
        if an_short is not None:
            h, _, _ = _new(ec, 1, area, dlon, date, hour * 100, 0, data_type='an')
            ec.codes_set(h, 'shortName', an_short)
            an_msgs.append(_pack(ec, h, grid(area, lambda la, lo: SFC[an_short](la, lo, 0)), 12, 1))
            ec.codes_release(h)
    p = out_dir / f'hwh_{feed}_ifs-da_od_oper_an_{base}_{base}_0h'
    p.write_bytes(b''.join(an_msgs))
    paths.append(p)

    rng = random.Random(1104)
    for step in steps:
        valid = (init64 + np.timedelta64(int(step), 'h')).astype('datetime64[s]').item()
        vtag = valid.strftime('%Y%m%dT%H%M%SZ')  # ECMWF's spelling, e.g. 20261104T030000Z
        msgs = []
        for area in ('W', 'E'):
            # --- GRIB1 surface fields
            for short, fn in SFC.items():
                if dropped(short, step, area) or short == an_short:
                    continue
                h, _, _ = _new(ec, 1, area, dlon, date, hour * 100, step)
                ec.codes_set(h, 'shortName', short)
                vals = grid(area, lambda la, lo: fn(la, lo, step))
                if short in ACCUMULATED and step == 0:
                    vals = np.zeros_like(vals)  # step-0 fill
                for f in faults:
                    if f[0] == 'accum_range' and f[1] == short and f[2] == step:
                        start = f[3] if len(f) > 3 else step - 1  # default: over the last hour, not from step 0
                        ec.codes_set(h, 'stepType', 'accum')
                        ec.codes_set(h, 'stepRange', f'{start}-{step}')
                msgs.append(_pack(ec, h, vals, 16 if short in ACCUMULATED else 12, 1))
                ec.codes_release(h)
            for short, fn in WINDOWED.items():
                if dropped(short, step, area):
                    continue
                h, _, _ = _new(ec, 1, area, dlon, date, hour * 100, step)
                ec.codes_set(h, 'shortName', short)
                if step == 0:
                    vals = np.zeros_like(grid(area, terrain))  # ECMWF's placeholder 0 K
                else:
                    w = next((f[2] for f in faults if f[0] == 'window' and f[1] == step and (len(f) < 4 or f[3] == short)),
                             window_hours(step))
                    # stepType first, or GRIB1 keeps an instant step (the real files: timeRangeIndicator 2, and
                    # ecCodes reports 'max' for mn2t too)
                    ec.codes_set(h, 'stepType', 'max')
                    ec.codes_set(h, 'stepRange', f'{step - w}-{step}')
                    vals = grid(area, lambda la, lo: fn(la, lo, step))
                msgs.append(_pack(ec, h, vals, 12, 1))
                ec.codes_release(h)
            for x_short, x_type, x_level in _extras(extra):
                h, _, _ = _new(ec, 1, area, dlon, date, hour * 100, step)
                ec.codes_set(h, 'shortName', x_short)
                if x_type != 'surface':
                    ec.codes_set(h, 'typeOfLevel', x_type)
                    ec.codes_set(h, 'level', x_level)
                msgs.append(_pack(ec, h, grid(area, lambda la, lo: 1.0 + 0.01 * (la + 41.0)), 12, 1))
                ec.codes_release(h)
            h, _, _ = _new(ec, 1, area, dlon, date, hour * 100, step)
            ec.codes_set(h, 'shortName', 'sp')
            msgs.append(_pack(ec, h, grid(area, lambda la, lo: surface_pressure(la, lo, step) + SP_OFFSET_PA), 12, 1))
            ec.codes_release(h)
            if sithick:
                h, _, _ = _new(ec, 1, area, dlon, date, hour * 100, step)
                ec.codes_set(h, 'shortName', 'sithick')
                ec.codes_set(h, 'bitmapPresent', 1)
                ec.codes_set(h, 'missingValue', 9999.0)
                msgs.append(_pack(ec, h, np.where(grid(area, land_fraction) > 0.5, 9999.0, 0.0), 12, 1))
                ec.codes_release(h)
            # --- GRIB1 soil
            for n, (top, bottom) in enumerate(zip(SOIL_TOPS, SOIL_BOTTOMS), start=1):
                for short, fn in ((f'stl{n}', SOIL_T), (f'swvl{n}', SOIL_M)):
                    if dropped(short, step, area):
                        continue
                    h, _, _ = _new(ec, 1, area, dlon, date, hour * 100, step)
                    ec.codes_set(h, 'shortName', short)
                    ec.codes_set(h, 'typeOfLevel', 'depthBelowLandLayer')
                    level = top
                    for f in faults:
                        if f[0] == 'stl_level' and short == f'stl{f[1]}':
                            level = f[2]
                    ec.codes_set(h, 'topLevel', level)
                    if bottom <= 255:  # one octet in GRIB1: layer 4 (to 289 cm) has no bottom level, as on the real files
                        ec.codes_set(h, 'bottomLevel', bottom)
                    vals = grid(area, lambda la, lo: fn(la, lo, step, n))
                    if short == 'swvl1' and area == 'W':
                        vals = vals.copy()
                        vals[-1, 0] = SWVL_NEGATIVE
                    msgs.append(_pack(ec, h, vals, 12, 1))
                    ec.codes_release(h)
            # --- GRIB2 mucape
            h, _, _ = _new(ec, 2, area, dlon, date, hour * 100, step)
            ec.codes_set(h, 'shortName', 'mucape')
            ec.codes_set(h, 'typeOfLevel', 'mostUnstableParcel')
            msgs.append(_pack(ec, h, grid(area, lambda la, lo: 500.0 + 10.0 * (la + 41.0) + 5.0 * (lo - 170.0)), 16, 2))
            ec.codes_release(h)
            # --- GRIB2 model levels, every message carrying pv (the order's 3-hourly steps to 144 h only)
            if not has_model_levels(step):
                continue
            ps = grid(area, lambda la, lo: surface_pressure(la, lo, step))

            def ml(short, level, vals, bits=12):
                if dropped(short, step, area):
                    return
                h, _, _ = _new(ec, 2, area, dlon, date, hour * 100, step)
                ec.codes_set(h, 'shortName', short)
                ec.codes_set(h, 'typeOfLevel', 'hybrid')
                ec.codes_set(h, 'level', level)
                ec.codes_set(h, 'PVPresent', 1)
                mpv = pv.copy()
                if any(f[0] == 'pv' and f[1] == step for f in faults) and short == 'u' and level == levels[-1] and area == 'W':
                    mpv[100] += 1.0
                ec.codes_set_array(h, 'pv', mpv)
                if any(f[0] == 'expver' and f[1] == step for f in faults) and short == 'v' and area == 'E':
                    ec.codes_set(h, 'expver', '0002')
                msgs.append(_pack(ec, h, vals, bits, 2))
                ec.codes_release(h)

            ml('lnsp', 1, np.log(ps))
            ml('z', 1, grid(area, terrain) * G)
            for level in levels:
                lat2, lon2 = coords(area)
                t = seam_shift(area, model_t(lat2, lon2, step, level, ps), 't', step)
                ml('t', level, t)
                q = model_q(lat2, lon2, step, level, ps)
                if level == levels[0] and area == 'W':
                    q = q.copy()
                    q[0, 0] = Q_NEGATIVE
                ml('q', level, q, bits=16)
                ml('u', level, 10.0 + 0.1 * level + 2.0 * np.sin(np.radians(lon2 * 4.0)))
                ml('v', level, -5.0 + 0.05 * level + 2.0 * np.cos(np.radians(lat2 * 4.0)))
        rng.shuffle(msgs)  # interleaved, as on the real files
        p = out_dir / f'hwh_{feed}_ifs-ens-cf_od_oper_fc_{base}_{vtag}_{step}h'
        p.write_bytes(b''.join(msgs))
        paths.append(p)
    return paths


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print('usage: python -m cfdb_ingest.ifs_feed_synthetic <out_dir>', file=sys.stderr)
        return 2
    paths = write_cycle(argv[0])
    print(f'wrote {len(paths)} files, {sum(p.stat().st_size for p in paths) / 1024:.0f} KiB, to {argv[0]}')


L137_PV = np.array([
    0.0, 2.0003650188446045, 3.102241039276123, 4.666083812713623, 6.827977180480957, 9.746966361999512,
    13.605423927307129, 18.608930587768555, 24.9857177734375, 32.98571014404297, 42.879241943359375, 54.95546340942383,
    69.52057647705078, 86.89588165283203, 107.41574096679688, 131.42550659179688, 159.27940368652344, 191.33856201171875,
    227.9689483642578, 269.5395812988281, 316.4207458496094, 368.98236083984375, 427.5924987792969, 492.61602783203125,
    564.4134521484375, 643.3399047851562, 729.744140625, 823.9678344726562, 926.3449096679688, 1037.201171875,
    1156.8536376953125, 1285.6103515625, 1423.7701416015625, 1571.6229248046875, 1729.448974609375, 1897.519287109375,
    2076.095947265625, 2265.431640625, 2465.7705078125, 2677.34814453125, 2900.391357421875, 3135.119384765625,
    3381.74365234375, 3640.46826171875, 3911.490478515625, 4194.9306640625, 4490.8173828125, 4799.1494140625,
    5119.89501953125, 5452.99072265625, 5798.3447265625, 6156.07421875, 6526.94677734375, 6911.87060546875,
    7311.869140625, 7727.412109375, 8159.35400390625, 8608.525390625, 9076.400390625, 9562.6826171875,
    10065.978515625, 10584.6318359375, 11116.662109375, 11660.0673828125, 12211.5478515625, 12766.873046875,
    13324.6689453125, 13881.3310546875, 14432.1396484375, 14975.615234375, 15508.2568359375, 16026.115234375,
    16527.322265625, 17008.7890625, 17467.61328125, 17901.62109375, 18308.43359375, 18685.71875,
    19031.2890625, 19343.51171875, 19620.04296875, 19859.390625, 20059.931640625, 20219.6640625,
    20337.86328125, 20412.30859375, 20442.078125, 20425.71875, 20361.81640625, 20249.51171875,
    20087.0859375, 19874.025390625, 19608.572265625, 19290.2265625, 18917.4609375, 18489.70703125,
    18006.92578125, 17471.83984375, 16888.6875, 16262.046875, 15596.6953125, 14898.453125,
    14173.32421875, 13427.76953125, 12668.2578125, 11901.33984375, 11133.3046875, 10370.17578125,
    9617.515625, 8880.453125, 8163.375, 7470.34375, 6804.421875, 6168.53125,
    5564.3828125, 4993.796875, 4457.375, 3955.9609375, 3489.234375, 3057.265625,
    2659.140625, 2294.2421875, 1961.5, 1659.4765625, 1387.546875, 1143.25,
    926.5078125, 734.9921875, 568.0625, 424.4140625, 302.4765625, 202.484375,
    122.1015625, 62.78125, 22.8359375, 3.757812976837158, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    3.8199999607968493e-08, 6.760700216545956e-06, 2.4348000806639902e-05, 5.892199988011271e-05, 0.00011191429803147912, 0.0001985773997148499,
    0.0003403796872589737, 0.0005615553236566484, 0.0008896979270502925, 0.001352805527858436, 0.0019918379839509726, 0.002857124200090766,
    0.00397095363587141, 0.005377814639359713, 0.007133376784622669, 0.009261460043489933, 0.011806022375822067, 0.01481562852859497,
    0.018318451941013336, 0.022354844957590103, 0.026963520795106888, 0.032176095992326736, 0.03802639991044998, 0.04454796016216278,
    0.05177301540970802, 0.059728413820266724, 0.0684482529759407, 0.07795830816030502, 0.08828573673963547, 0.09946166723966599,
    0.11150465160608292, 0.12444812804460526, 0.13831289112567902, 0.15312503278255463, 0.168910413980484, 0.18568944931030273,
    0.2034912109375, 0.22233286499977112, 0.24224400520324707, 0.26324188709259033, 0.28535401821136475, 0.30859845876693726,
    0.332939088344574, 0.35825419425964355, 0.3843633234500885, 0.4111247658729553, 0.43839120864868164, 0.46600329875946045,
    0.4938003122806549, 0.5216192007064819, 0.5493011474609375, 0.5766921639442444, 0.6036480665206909, 0.6300358176231384,
    0.655735969543457, 0.6806430220603943, 0.7046689987182617, 0.7277387380599976, 0.7497965693473816, 0.7707975506782532,
    0.7907167673110962, 0.8095360398292542, 0.8272560834884644, 0.8438811302185059, 0.859431803226471, 0.8739292621612549,
    0.8874075412750244, 0.899900496006012, 0.9114481806755066, 0.9220956563949585, 0.9318807721138, 0.9408595561981201,
    0.9490644335746765, 0.9565495252609253, 0.9633517265319824, 0.9695134162902832, 0.9750784039497375, 0.9800716042518616,
    0.9845418930053711, 0.9884995222091675, 0.9919840097427368, 0.9950025081634521, 0.9976301193237305, 1.0,
])


if __name__ == '__main__':
    sys.exit(main())

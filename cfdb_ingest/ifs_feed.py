"""
ECMWF IFS dissemination feed (the files ECMWF pushes per step, ``hwh_<feed>_…``) -> cfdb ``grid_forecast``.

One ``IfsFeedIngest`` handles ONE cycle's files for ONE regular lead axis (for the WRF forcing dataset: the ``an``
file plus the ``fc`` steps 0-144 by 3). It is ``IfsIngest`` with the feed's own index; the archive layout, writer,
transforms and packed-range guard are the open-data reader's.

Encoding facts it relies on (measured on ECMWF's test delivery, 2026-11-04 cycles; ``planning/ecmwf-paid-feed.md``
"Stage 1 result" and the Stage 2 plan in the ``wrf-forecasts`` hub):

- **Two GRIB editions in one file.** Surface and soil fields are GRIB1 ``grid_simple``; ``mucape`` and every
  model-level field are GRIB2 ``grid_ccsds``. Nothing here keys on ``stepType`` (GRIB1 accumulations say ``instant``).
- **Two areas split at 180 deg**, west 157..180 and east 180..184 (GRIB1 spells the east origin -180). The 180 deg column
  is in both; the copies are quantised separately and agree within ONE packing step (measured maximum ratio 1.000
  over 47,484 pairs), so the east copy is dropped after a seam check with ``SEAM_SLACK``.
- **Model levels** ``t``/``q``/``u``/``v`` on ``hybrid`` levels (44..137 ordered), with ``lnsp`` and ``z`` on hybrid
  level 1; every model-level message carries the same 276 ``pv`` values (the L137 half-level a/b coefficients).
- **Soil** is ``stl1-4`` / ``swvl1-4`` on ``depthBelowLandLayer``, ``level`` = the layer top in cm (0, 7, 28, 100).
- **``lsm`` is only in the ``an`` file** (``dataType = an``, step 0) and is broadcast to every lead (per source,
  ``invariant_sources``); every other source must be present at every lead (``_check_ready``).
- Step 0 of accumulations is zero-filled; the stack transforms store lead 0 as NaN, so it never reaches the archive.
- ``exp(lnsp)`` is not ``sp``; the WPS export takes ``PSFC`` from ``lnsp`` (``cfdb_to_int``, model-level mode).

Requires the ``ifs`` extra: ``pip install 'cfdb-ingest[ifs]'``.
"""

import datetime
import re
from typing import List, Optional

import numpy as np

from cfdb_ingest.ifs import (
    _STACK_TRANSFORMS,
    _SURFACE_LEVEL_TYPES,
    _TRANSFORMS,
    IFS_SOURCE_UNITS,
    IFS_VARIABLE_MAPPING,
    SST_MAX_LAND_FRACTION,
    IfsIngest,
    _require_eccodes,
)

MODEL_LEVEL_COORD = 'model_level'
MODEL_LEVEL_SOURCES = ('t', 'q', 'u', 'v')
LEVEL1_SOURCES = ('lnsp', 'z')  # 2-D fields ECMWF files under hybrid level 1
SOIL_LAYER_TOPS_CM = {1: 0, 2: 7, 3: 28, 4: 100}
_SOIL_NAME = re.compile(r'(stl|swvl)([1-4])')
PV_LENGTH = 276  # L137: 138 a + 138 b half-level coefficients
# The two copies of the 180 deg column are quantised separately, so they may differ by up to the larger packing step
# (measured: exactly up to it). 5 % slack keeps float noise from refusing a cycle; a one-column shift still fails.
SEAM_SLACK = 1.05
FINGERPRINT_KEYS = ('centre', 'class', 'stream', 'expver', 'generatingProcessIdentifier')

FEED_SOURCE_UNITS = {
    **{k: IFS_SOURCE_UNITS[k] for k in ('t', 'u', 'v', 'q', '2t', '2d', '10u', '10v', '100u', '100v', 'msl', 'sp', 'skt',
                                         'lsm', 'sd', 'rsn', 'tp', 'ssrd', 'strd', 'tcwv', 'mucape', 'z')},
    'lnsp': 'Numeric',
    'sst': 'K',
    'ci': '(0 - 1)',
    'stl': 'K',
    'swvl': 'm**3 m**-3',
}


def _t_sst_over_water(src, level_pa):
    # The feed's sst has values over land and no bitmap: keep it only over (nearly) pure water, the open data's rule
    return np.where(src['lsm'] < SST_MAX_LAND_FRACTION, src['sst'], np.nan).astype('float32')


def _t_clip_unit(src, level_pa):
    return np.clip(next(iter(src.values())), 0.0, 1.0).astype('float32')


FEED_TRANSFORMS = {**_TRANSFORMS, 'sst_over_water': _t_sst_over_water, 'clip_unit': _t_clip_unit}

_SHARED_ROWS = ('T2', 'TD2', 'RH2', 'U10', 'V10', 'U100', 'V100', 'MSL', 'SP', 'SKT', 'SD', 'SNOWH', 'RSN', 'TP', 'SSRD',
                'STRD', 'TCWV', 'CAPE')

# The 3-hourly WRF-forcing dataset. float32 where the cfdb-vars template is coarser than the feed in a way that
# matters (plan ifs-feed-plan-1, Decision 3): q (1e-6 template against ~3e-6 aloft; RH up to 1.3 % off), t, and
# terrain height (0.1 m would floor every model-level height). Winds too (2026-11-11, after the plan): the 0.01 m/s
# template turns every |u| < 0.005 into an exact 0.0, and metgrid's 16-point interpolation (interp_module.F `oned`,
# which tests products of neighbours against 0 as missing-data markers) then jumps by up to 0.64 m/s around pairs of
# such cells -- measured on the real test cycle, reproduced by zeroing only those cells in the prototype's own input.
IFS_FEED_VARIABLE_MAPPING = {
    'T': {'cfdb_name': 'air_temp', 'source_vars': ['t'], 'transform': None, 'height': 'levels', 'dtype': 'float32'},
    'U': {'cfdb_name': 'u_wind', 'source_vars': ['u'], 'transform': None, 'height': 'levels', 'dtype': 'float32'},
    'V': {'cfdb_name': 'v_wind', 'source_vars': ['v'], 'transform': None, 'height': 'levels', 'dtype': 'float32'},
    'Q': {'cfdb_name': 'specific_humidity', 'source_vars': ['q'], 'transform': None, 'height': 'levels', 'dtype': 'float32'},
    'LNSP': {
        'cfdb_name': 'log_surface_pressure',
        'source_vars': ['lnsp'],
        'transform': None,
        'height': 0.0,
        'dtype': 'float32',
        'attrs': {
            'long_name': 'natural logarithm of surface pressure',
            'units': '1',
            'comment': 'ln(surface pressure / Pa); ECMWF lnsp (paramId 152). Model-level pressure is '
            'a + b * exp(log_surface_pressure) with the model_level coordinate coefficients.',
        },
    },
    **{k: dict(IFS_VARIABLE_MAPPING[k]) for k in _SHARED_ROWS},
    'SST': {'cfdb_name': 'sea_surface_temp', 'source_vars': ['sst', 'lsm'], 'transform': 'sst_over_water', 'height': 0.0},
    'LSM': {'cfdb_name': 'land_sea_mask', 'source_vars': ['lsm'], 'transform': None, 'height': 0.0, 'dtype': 'float32'},
    'SEAICE': {'cfdb_name': 'sea_ice', 'source_vars': ['ci'], 'transform': 'clip_unit', 'height': 0.0},
    'Z_SFC': {
        'cfdb_name': 'terrain_height',
        'source_vars': ['z'],
        'transform': 'geopotential_to_height',
        'height': 0.0,
        'dtype': 'float32',
    },
    'STL': {'cfdb_name': 'soil_layer_temp', 'source_vars': ['stl'], 'transform': None, 'height': 'soil'},
    'SWVL': {'cfdb_name': 'soil_moisture', 'source_vars': ['swvl'], 'transform': 'clip_nonneg', 'height': 'soil'},
}
for _k in ('U10', 'V10', 'U100', 'V100'):  # the surface winds feed metgrid too (see above)
    IFS_FEED_VARIABLE_MAPPING[_k]['dtype'] = 'float32'
IFS_FEED_WPS_KEYS = list(IFS_FEED_VARIABLE_MAPPING)


def quantisation_step(binary_scale: int, decimal_scale: int, bits_per_value: int) -> float:
    """One packing step of a ``grid_simple`` / ``grid_ccsds`` message, ``2**E * 10**-D``; 0 for a constant message
    (``bitsPerValue = 0`` reports ``E = D = 0``, a meaningless step of 1, and stores every value exactly)."""
    if bits_per_value == 0:
        return 0.0
    return float(2.0**binary_scale * 10.0**-decimal_scale)


def seam_tolerance(west_step: float, east_step: float) -> float:
    """How far the two copies of the 180 deg column may differ: ``SEAM_SLACK`` times the LARGER packing step (each copy
    is rounded on its own lattice, so their difference is bounded by the coarser step); 0 when both are constant."""
    return SEAM_SLACK * max(west_step, east_step)


class IfsFeedIngest(IfsIngest):
    """
    Ingest one cycle of ECMWF's dissemination feed into a cfdb ``grid_forecast`` dataset.

    Parameters
    ----------
    input_paths : str, Path, or list
        The cycle's files (or a directory of ``hwh_*`` files): for the WRF dataset, the ``an`` file and the
        3-hourly ``fc`` steps. All messages must share one init and one run fingerprint.
    """

    file_glob_pattern = 'hwh_*'
    variable_mapping = IFS_FEED_VARIABLE_MAPPING
    source_units = FEED_SOURCE_UNITS
    transforms = FEED_TRANSFORMS
    stack_transforms = _STACK_TRANSFORMS
    level_category = 'ml'
    level_coord_name = MODEL_LEVEL_COORD
    invariant_sources = frozenset({'lsm'})

    # ------------------------------------------------------------------ pass 1: headers

    def _index_messages(self):
        ec = _require_eccodes()
        catalog = {}  # {(name, cat): {level: {step: {area: (path, offset, qstep)}}}}
        inits, grids = set(), {}
        fingerprint = pv = None
        file_kinds = {}  # file name -> {(dataType, step)}: what each file holds, for a caller to check against its name
        for path in self.input_paths:
            with open(path, 'rb') as f:
                while True:
                    h = ec.codes_grib_new_from_file(f, headers_only=True)
                    if h is None:
                        break
                    try:
                        rec = self._header(ec, h, path)
                    finally:
                        ec.codes_release(h)
                    if rec is None:  # unmapped: not checked, not catalogued, not counted in file_kinds
                        continue
                    inits.add((rec['date'], rec['time']))
                    if len(inits) != 1:
                        raise ValueError(f'input files mix forecast inits: {sorted(inits)}')
                    if fingerprint is None:
                        fingerprint = rec['fingerprint']
                    elif rec['fingerprint'] != fingerprint:
                        raise ValueError(
                            f'{path.name}: run fingerprint {rec["fingerprint"]} differs from {fingerprint} '
                            f'(two model runs or versions in one cycle)'
                        )
                    area = rec['area']
                    if area not in grids:
                        grids[area] = rec['grid']
                    elif rec['grid'] != grids[area]:
                        raise ValueError(f'{path.name}: {rec["short"]} grid {rec["grid"]} differs from area {area}\'s {grids[area]}')
                    if rec['pv'] is not None:
                        if len(rec['pv']) != PV_LENGTH:
                            raise ValueError(f'{path.name}: {rec["short"]} carries {len(rec["pv"])} pv values, expected {PV_LENGTH}')
                        if pv is None:
                            pv = rec['pv']
                        elif not np.array_equal(rec['pv'], pv):
                            raise ValueError(f'{path.name}: {rec["short"]} level {rec["level"]:g} has different hybrid coefficients')
                    file_kinds.setdefault(path.name, set()).add((rec['kind'], rec['step']))
                    by_area = catalog.setdefault((rec['name'], rec['cat']), {}).setdefault(rec['level'], {}).setdefault(rec['step'], {})
                    if area in by_area:
                        prev = by_area[area]
                        raise ValueError(
                            f'{rec["name"]} ({rec["cat"]}, level {rec["level"]:g}, step {rec["step"]}, area {area:g}) appears twice: '
                            f'{prev[0].name}@{prev[1]} and {path.name}@{rec["offset"]}; one encoding per field, please'
                        )
                    by_area[area] = (path, rec['offset'], rec['qstep'])
        if not inits:
            raise ValueError('no GRIB messages found')
        self._areas = self._check_areas(grids)
        for (name, cat), levels in catalog.items():
            for level, by_step in levels.items():
                for step, by_area in by_step.items():
                    if set(by_area) != set(self._areas):
                        raise ValueError(
                            f'{name} ({cat}, level {level:g}, step {step}) is present in area(s) {sorted(by_area)} only; '
                            f'the cycle needs both {list(self._areas)}'
                        )
        ((date, time),) = inits
        self.init = np.datetime64(
            f'{date // 10000:04d}-{(date // 100) % 100:02d}-{date % 100:02d}T{time // 100:02d}:{time % 100:02d}', 'm'
        )
        self.fingerprint = dict(zip(FINGERPRINT_KEYS, fingerprint))
        self.file_kinds = file_kinds
        self.pv = None if pv is None else np.asarray(pv, dtype='float64')
        self._catalog = catalog

        w, e = (grids[a] for a in self._areas)
        ni = w['Ni'] + e['Ni'] - 1  # the shared 180 deg column kept once
        self._grid = {
            'Ni': ni,
            'Nj': w['Nj'],
            'latitudeOfFirstGridPointInDegrees': w['la1'],
            'longitudeOfFirstGridPointInDegrees': w['lo1'],
            'iDirectionIncrementInDegrees': w['di'],
            'jDirectionIncrementInDegrees': w['dj'],
            'jScansPositively': 0,
        }
        lons_raw = (w['lo1'] + np.arange(ni) * w['di']) % 360.0
        self._roll = int(np.argmin(lons_raw))
        self._lon_axis = np.roll(lons_raw, -self._roll)
        self._lat_axis = w['la1'] - np.arange(w['Nj']) * w['dj']

        steps = set()
        for levels in catalog.values():
            for by_step in levels.values():
                steps.update(by_step)
        self.leads = np.array(sorted(steps), dtype='int64')
        self.model_levels = np.array(sorted(int(k) for k in catalog.get(('t', 'ml'), {})), dtype='int64')
        self.pressure_levels = np.array([], dtype='float64')

        self.variables = {}
        for key, info in self.variable_mapping.items():
            cat = self._row_category(info)
            if all((sv, cat) in catalog for sv in info['source_vars']):
                self.variables[key] = info

    def _header(self, ec, h, path) -> dict | None:
        """
        Everything the index needs from one message, read headers-only; refuses what the feed must not contain.
        None for an UNMAPPED message (tcc, sithick, a field ECMWF adds, another stream or grid): it is never read,
        so it is skipped before any check -- one extra field must not refuse every cycle (review ifs-feed-code-1).
        """
        g = lambda k: ec.codes_get(h, k)  # noqa: E731
        short, level_type, level = g('shortName'), g('typeOfLevel'), int(g('level'))
        name, cat, lev = self._place(short, level_type, level, path)
        if name is None or name not in self.source_units:
            return None
        data_type = g('dataType')
        if data_type == 'an':
            if short != 'lsm':
                raise ValueError(f'{path.name}: {short} arrives as an analysis (dataType an); only lsm is expected there')
        elif data_type != 'fc':
            raise ValueError(f'{path.name}: {short} has dataType {data_type!r}; the feed delivers fc (and an for lsm)')
        units = g('units')
        if units != self.source_units[name]:
            raise ValueError(
                f'{path.name}: {short} is in {units!r}, the mapping expects {self.source_units[name]!r} '
                f'(paramId {g("paramId")}); refusing rather than mis-scaling'
            )
        scan = (g('iScansNegatively'), g('jScansPositively'), g('jPointsAreConsecutive'))
        if scan != (0, 0, 0):
            raise ValueError(f'{path.name}: {short} scans {scan}; the feed is west->east, north->south, rows consecutive')
        pv = None
        if level_type == 'hybrid':
            if not g('PVPresent'):
                raise ValueError(f'{path.name}: {short} on a hybrid level carries no hybrid coefficients')
            pv = tuple(ec.codes_get_array(h, 'pv').tolist())
        return {
            'short': short,
            'kind': data_type,
            'name': name,
            'cat': cat,
            'level': lev,
            'step': int(g('endStep')),
            'offset': int(g('offset')),
            'date': int(g('dataDate')),
            'time': int(g('dataTime')),
            'fingerprint': tuple(str(g(k)) for k in FINGERPRINT_KEYS),
            'area': round(float(g('longitudeOfFirstGridPointInDegrees')) % 360.0, 6),
            'grid': {
                'Ni': int(g('Ni')),
                'Nj': int(g('Nj')),
                'la1': float(g('latitudeOfFirstGridPointInDegrees')),
                'lo1': round(float(g('longitudeOfFirstGridPointInDegrees')) % 360.0, 6),
                'di': float(g('iDirectionIncrementInDegrees')),
                'dj': float(g('jDirectionIncrementInDegrees')),
            },
            'pv': pv,
            'qstep': quantisation_step(int(g('binaryScaleFactor')), int(g('decimalScaleFactor')), int(g('bitsPerValue'))),
        }

    def _place(self, short: str, level_type: str, level: int, path):
        """``(catalogue name, category, level key)``, or ``(None, None, None)`` for a field the feed reader does not map."""
        if level_type == 'hybrid':
            if short in MODEL_LEVEL_SOURCES:
                return short, 'ml', float(level)
            if short in LEVEL1_SOURCES:
                if level != 1:
                    raise ValueError(f'{path.name}: {short} on hybrid level {level}; ECMWF files it under level 1')
                return short, 'sfc', 0.0
        elif level_type == 'depthBelowLandLayer':
            m = _SOIL_NAME.fullmatch(short)
            if m:
                layer = int(m.group(2))
                if level != SOIL_LAYER_TOPS_CM[layer]:
                    raise ValueError(
                        f'{path.name}: {short} is at depth {level} cm; layer {layer} starts at {SOIL_LAYER_TOPS_CM[layer]} cm'
                    )
                return m.group(1), 'soil', float(layer)
        elif level_type in _SURFACE_LEVEL_TYPES:
            return short, 'sfc', 0.0
        if short in self.source_units or _SOIL_NAME.fullmatch(short):
            raise ValueError(
                f'{path.name}: {short} is on level type {level_type!r}, which IfsFeedIngest does not know how to place; '
                f'refusing rather than guessing'
            )
        return None, None, None

    @staticmethod
    def _check_areas(grids: dict) -> tuple:
        """The two areas' keys, west first; refuses any other layout than two areas sharing the 180 deg column."""
        if len(grids) != 2:
            raise ValueError(f'expected two areas (west of and across 180 deg), found {sorted(grids)}')
        west, east = sorted(grids)
        w, e = grids[west], grids[east]
        for k in ('Nj', 'la1', 'di', 'dj'):
            if w[k] != e[k]:
                raise ValueError(f'the two areas disagree on {k}: {w[k]} vs {e[k]}')
        west_last = round((w['lo1'] + (w['Ni'] - 1) * w['di']) % 360.0, 6)
        if abs(west_last - e['lo1']) > 1e-6:
            raise ValueError(f'the east area starts at {e["lo1"]}, not on the west area\'s last column {west_last}')
        return (west, east)

    # ------------------------------------------------------------------ reading

    def _decode(self, path, offset) -> np.ndarray:
        ec = _require_eccodes()
        with open(path, 'rb') as f:
            f.seek(offset)
            h = ec.codes_grib_new_from_file(f)
            try:
                ec.codes_set(h, 'missingValue', np.nan)
                values = ec.codes_get_values(h)
                nj, ni = int(ec.codes_get(h, 'Nj')), int(ec.codes_get(h, 'Ni'))
            finally:
                ec.codes_release(h)
        return values.reshape(nj, ni)

    def _read_field(self, short: str, cat: str, level: float, step: int) -> np.ndarray:
        """Both areas decoded, the seam checked, stitched west + east[:, 1:] in the file's layout (north -> south)."""
        by_area = self._catalog[(short, cat)][level][step]
        west, east = self._areas
        wp, wo, wq = by_area[west]
        ep, eo, eq = by_area[east]
        w, e = self._decode(wp, wo), self._decode(ep, eo)
        a, b = w[:, -1], e[:, 0]
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            raise ValueError(f'{short} ({cat}, level {level:g}, step {step}): the two copies of the 180 deg column differ in missing cells')
        ok = ~np.isnan(a)
        diff = float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else 0.0
        tol = seam_tolerance(wq, eq)
        if diff > tol:
            raise ValueError(
                f'{short} ({cat}, level {level:g}, step {step}): the two copies of the 180 deg column differ by {diff:.6g}, '
                f'more than {tol:.6g} ({SEAM_SLACK} packing steps); refusing to stitch the areas'
            )
        return np.concatenate([w, e[:, 1:]], axis=1)

    # ------------------------------------------------------------------ vertical coordinate and completeness

    def _check_ready(self, var_keys: List[str], leads: np.ndarray) -> None:
        """Every selected row's sources at every lead (invariant sources: at some step), and one model-level set."""
        ml_sets = {}
        for key in var_keys:
            info = self.variables[key]
            cat = self._row_category(info)
            for sv in info['source_vars']:
                levels = self._catalog[(sv, cat)]
                if cat == 'ml':
                    ml_sets[sv] = tuple(sorted(levels))
                if cat == 'soil' and sorted(levels) != [1.0, 2.0, 3.0, 4.0]:
                    raise ValueError(f'{sv}: soil layers {sorted(levels)}, expected 1-4')
                if sv in self.invariant_sources:
                    continue
                for level, by_step in levels.items():
                    missing = [int(s) for s in leads if int(s) not in by_step]
                    if missing:
                        raise ValueError(f'{sv} ({cat}, level {level:g}) has no message at lead(s) {missing}; the cycle is incomplete')
        if len(set(ml_sets.values())) > 1:
            raise ValueError(f'the model-level fields are on different level sets: { {k: (v[0], v[-1], len(v)) for k, v in ml_sets.items()} }')
        if ml_sets:
            if self.pv is None:
                raise ValueError('model-level fields without hybrid coefficients')
            levels = next(iter(ml_sets.values()))
            top = len(self.pv) // 2 - 1
            if list(levels) != [float(k) for k in range(int(levels[0]), top + 1)]:
                raise ValueError(f'model levels must be contiguous and end at {top}; got {levels[0]:g}..{levels[-1]:g} ({len(levels)})')

    def _select_levels(self, target_levels: Optional[List[float]]) -> np.ndarray:
        if target_levels is not None:
            raise ValueError('target_levels is not supported for the feed: the WPS route needs every level down to the surface')
        return self.model_levels.astype('int16')

    def _level_keys(self, levels: np.ndarray) -> np.ndarray:
        return levels.astype('float64')

    def _hybrid_attrs(self) -> dict:
        n = len(self.pv) // 2
        return {
            'standard_name': 'atmosphere_hybrid_sigma_pressure_coordinate',
            'long_name': 'IFS model level number (full level)',
            'positive': 'down',
            'formula_terms': 'ap: hybrid_a_half b: hybrid_b_half ps: exp(log_surface_pressure)',
            'comment': 'Full level k lies between half levels k-1 and k: p_half = hybrid_a_half + hybrid_b_half * ps, '
            'indexed 0 (model top) .. 137 (surface). From the GRIB pv array of every model-level message.',
            'hybrid_a_half': [float(x) for x in self.pv[:n]],
            'hybrid_b_half': [float(x) for x in self.pv[n:]],
        }

    def _create_level_coord(self, ds, levels: np.ndarray) -> None:
        coord = ds.create.coord.generic(MODEL_LEVEL_COORD, data=levels, axis='z')
        coord.attrs.update(self._hybrid_attrs())

    def _validate_level_coord(self, ds) -> None:
        stored = dict(ds[MODEL_LEVEL_COORD].attrs.data)
        mine = self._hybrid_attrs()
        for k in ('hybrid_a_half', 'hybrid_b_half'):
            if list(stored.get(k) or []) != mine[k]:
                raise ValueError(f'target {MODEL_LEVEL_COORD} coordinate has different {k} from the incoming cycle')

    def _dataset_attrs(self) -> dict:
        levels = f', model levels {int(self.model_levels[0])}-{int(self.model_levels[-1])}' if len(self.model_levels) else ''
        return {
            'Conventions': 'CF-1.11',
            'source': (
                f'ECMWF IFS (oper, {float(self._grid["iDirectionIncrementInDegrees"]):g} deg{levels}), ECMWF dissemination, '
                'CC-BY-4.0 -- https://www.ecmwf.int/en/forecasts/accessing-forecasts'
            ),
            'history': f'{datetime.datetime.now(datetime.timezone.utc).isoformat()} created by cfdb-ingest IfsFeedIngest',
            'source_files': [p.name for p in self.input_paths],
        }

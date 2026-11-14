"""The raw single-level reader (``IfsFeedRawIngest``) on generated full-order cycles (``ifs_feed_synthetic``).

The raw datasets are the lossless home of every single-level message (plan ifs-feed-raw-plan-1), so the central
test decodes every message itself, places it by its own grid headers, and requires the stored float32 bit pattern.
"""

import numpy as np
import pytest

eccodes = pytest.importorskip('eccodes')

import cfdb  # noqa: E402

from cfdb_ingest import ifs_feed_synthetic as syn  # noqa: E402
from cfdb_ingest.ifs_feed import (  # noqa: E402
    FEED_SOURCE_UNITS,
    IFS_FEED_RAW_KEYS,
    IFS_FEED_RAW_MAPPING,
    IfsFeedIngest,
    IfsFeedRawIngest,
)

# The (name, category) pairs the WRF reader catalogues on a full-order cycle today. Adding a name here changes what
# the live WRF reader checks (review ifs-feed-raw-plan-1, finding 9): a raw field must never appear.
WRF_CATALOGUE = {
    ('t', 'ml'), ('q', 'ml'), ('u', 'ml'), ('v', 'ml'), ('lnsp', 'sfc'), ('z', 'sfc'), ('lsm', 'sfc'),
    ('2t', 'sfc'), ('2d', 'sfc'), ('10u', 'sfc'), ('10v', 'sfc'), ('100u', 'sfc'), ('100v', 'sfc'), ('msl', 'sfc'),
    ('sp', 'sfc'), ('skt', 'sfc'), ('sd', 'sfc'), ('rsn', 'sfc'), ('tp', 'sfc'), ('ssrd', 'sfc'), ('strd', 'sfc'),
    ('tcwv', 'sfc'), ('mucape', 'sfc'), ('sst', 'sfc'), ('ci', 'sfc'), ('stl', 'soil'), ('swvl', 'soil'),
}
CADENCES = {'1h': ((0, 1, 2), 1), '3h': ((93, 96), 3), '6h': ((150, 156), 6)}


@pytest.fixture(scope='session')
def cycles(tmp_path_factory):
    """One generated cycle per cadence (the fc files only) and the WRF set (an + steps 0, 3)."""
    root = tmp_path_factory.mktemp('raw')
    out = {name: syn.write_cycle(root / name, steps=steps)[1:] for name, (steps, _) in CADENCES.items()}
    out['wrf'] = syn.write_cycle(root / 'wrf', steps=(0, 3))
    return out


@pytest.fixture(scope='session')
def converted(tmp_path_factory, cycles):
    root = tmp_path_factory.mktemp('rawout')
    out = {}
    for name, (_, w) in CADENCES.items():
        ing = IfsFeedRawIngest(cycles[name], window_hours=w)
        path = root / f'{name}.cfdb'
        out[name] = (path, ing.convert(path, variables=IFS_FEED_RAW_KEYS), ing)
    return out


def _messages(paths):
    """Every non-model-level message: (shortName, paramId, units, step, stepRange, lo1, la1, di, dj, values)."""
    for p in paths:
        with open(p, 'rb') as f:
            while True:
                h = eccodes.codes_grib_new_from_file(f)
                if h is None:
                    break
                g = lambda k: eccodes.codes_get(h, k)  # noqa: E731
                try:
                    if g('typeOfLevel') == 'hybrid':
                        continue
                    eccodes.codes_set(h, 'missingValue', np.nan)
                    v = eccodes.codes_get_values(h).reshape(g('Nj'), g('Ni'))
                    yield (g('shortName'), g('paramId'), g('units'), g('endStep'), g('stepRange'),
                           g('longitudeOfFirstGridPointInDegrees') % 360.0, g('latitudeOfFirstGridPointInDegrees'),
                           g('iDirectionIncrementInDegrees'), g('jDirectionIncrementInDegrees'), v)
                finally:
                    eccodes.codes_release(h)


def _var_level(short):
    if short[:-1] in ('stl', 'swvl'):
        return f'ifs_{short[:-1]}', int(short[-1]) - 1
    return f'ifs_{short}', 0


# ---------------------------------------------------------------- lossless


def _compare(path, files, row=0) -> int:
    """Every non-model-level message of ``files`` against init row ``row`` of ``path``, bit for bit, each placed by its
    own headers (not the reader's stitching); the east copy of 180 deg is the dropped one. Returns the count."""
    n = 0
    with cfdb.open_dataset(path) as ds:
        lat, lon = np.asarray(ds['latitude'].data), np.asarray(ds['longitude'].data)
        leads = [int(x) for x in np.asarray(ds['forecast_period'].data).astype('timedelta64[h]').astype('int64')]
        rows = {}
        for short, _, _, step, _, lo1, la1, di, dj, v in _messages(files):
            name, lev = _var_level(short)
            if (name, lev) not in rows:
                a = np.asarray(ds[name][row, :, lev, :, :].data)
                rows[(name, lev)] = a.reshape(a.shape[1], len(lat), len(lon))
            lons = (lo1 + np.arange(v.shape[1]) * di) % 360.0
            lats = la1 - np.arange(v.shape[0]) * dj
            ci = [int(np.argmin(np.abs(lon - x))) for x in lons]
            ri = [int(np.argmin(np.abs(lat - y))) for y in lats]
            assert np.allclose(lon[ci], lons) and np.allclose(lat[ri], lats)
            got = rows[(name, lev)][leads.index(step)][np.ix_(ri, ci)]
            cols = slice(1, None) if lo1 == 180.0 else slice(None)
            want = v.astype('float32')
            assert np.array_equal(got[:, cols].view('uint32'), want[:, cols].view('uint32')), (short, step, lo1, row)
            n += 1
    return n


@pytest.mark.parametrize('cadence', list(CADENCES))
def test_every_single_level_message_is_stored_bit_for_bit(cycles, converted, cadence):
    path, result, _ = converted[cadence]
    steps = CADENCES[cadence][0]
    assert result['n_leads'] == len(steps) and len(result['variables']) == 29
    with cfdb.open_dataset(path) as ds:
        leads = [int(x) for x in np.asarray(ds['forecast_period'].data).astype('timedelta64[h]').astype('int64')]
        assert leads == list(steps)
        assert ds.attrs['window_hours'] == CADENCES[cadence][1]
    assert _compare(path, cycles[cadence]) == 70 * len(steps)


def test_lead_0_keeps_the_placeholder_0_K_and_accumulations_their_zero(converted):
    path, _, _ = converted['1h']
    with cfdb.open_dataset(path) as ds:
        for name in ('ifs_mx2t', 'ifs_mn2t', 'ifs_tp', 'ifs_ssrd'):
            a = np.asarray(ds[name][0, 0, 0, :, :].data)
            assert np.all(a == 0.0), name
        assert np.all(np.asarray(ds['ifs_mx2t'][0, 1, 0, :, :].data) > 250.0)


def test_attrs_name_the_ecmwf_parameter_and_carry_no_template(cycles, converted):
    path, _, ing = converted['1h']
    seen = {}
    for short, param_id, units, *_ in _messages(cycles['1h']):
        seen.setdefault(short, (param_id, units))
    with cfdb.open_dataset(path) as ds:
        assert ds.attrs['window_hours'] == 1
        assert 'single-level fields as delivered' in ds.attrs['source'] and 'CC-BY-4.0' in ds.attrs['source']
        for short, (param_id, units) in seen.items():
            name, lev = _var_level(short)
            attrs = dict(ds[name].attrs.data)
            ids = attrs['ecmwf_param_id']
            assert (ids[lev] if isinstance(ids, list) else ids) == param_id, short
            assert attrs['units'] == units, short
            assert 'standard_name' not in attrs, short  # no cfdb-vars template leaked in


def test_the_raw_reader_never_reads_model_levels(converted):
    path, _, ing = converted['3h']
    assert not any(cat == 'ml' for _, cat in ing._catalog)
    assert ing.unmapped == {}
    with cfdb.open_dataset(path) as ds:
        assert 'model_level' not in ds.coord_names
        assert set(ds.data_var_names) == {r['cfdb_name'] for r in IFS_FEED_RAW_MAPPING.values()}


def test_a_lead_axis_starting_at_93_appends_a_second_init(tmp_path):
    path, files, rows = tmp_path / 'r.cfdb', {}, {}
    for init in ('2026-11-04T00', '2026-11-04T12'):
        files[init] = syn.write_cycle(tmp_path / init, init=init, steps=(93, 96))[1:]
        rows[init] = IfsFeedRawIngest(files[init], window_hours=3).convert(path, variables=IFS_FEED_RAW_KEYS)['init_index']
    with cfdb.open_dataset(path) as ds:
        assert list(ds.attrs['complete_inits']) == ['2026-11-04T00:00', '2026-11-04T12:00']
    assert rows == {'2026-11-04T00': 0, '2026-11-04T12': 2}  # a 6-hourly init axis: 06z is the placeholder between
    for init, row in rows.items():
        assert _compare(path, files[init], row=row) == 140


# ---------------------------------------------------------------- the window check


def test_a_window_other_than_the_spacing_is_refused(tmp_path):
    files = syn.write_cycle(tmp_path / 'w', steps=(0, 1, 2), faults=[('window', 2, 2)])[1:]
    with pytest.raises(ValueError, match=r"m[xn]2t at step 2 covers stepRange '0-2', this dataset expects '1-2'"):
        IfsFeedRawIngest(files, window_hours=1)


def test_the_wrong_window_length_for_the_cadence_is_refused(cycles):
    with pytest.raises(ValueError, match=r"expects '92-93'"):
        IfsFeedRawIngest(cycles['3h'], window_hours=1)


def test_step_0_reads_0_and_the_spacing_is_inferred(cycles):
    ing = IfsFeedRawIngest(cycles['1h'])
    assert ing.window_hours == 1


def test_windows_past_255_h_are_read_from_steprange_not_p1_p2(tmp_path):
    """Past 255 h GRIB1 counts P1/P2 in 3-hour units (step 360: 118/120, as on the real files); stepRange stays hours."""
    files = syn.write_cycle(tmp_path / 'late', steps=(354, 360))[1:]
    with open(files[-1], 'rb') as f:
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if eccodes.codes_get(h, 'shortName') == 'mx2t':
                break
            eccodes.codes_release(h)
    assert (eccodes.codes_get(h, 'P1'), eccodes.codes_get(h, 'P2'), eccodes.codes_get(h, 'stepRange')) == (118, 120, '354-360')
    eccodes.codes_release(h)
    assert IfsFeedRawIngest(files, window_hours=6).window_hours == 6


def test_one_lead_needs_the_window_given(tmp_path):
    files = syn.write_cycle(tmp_path / 'one', steps=(150,))[1:]
    with pytest.raises(ValueError, match='pass window_hours'):
        IfsFeedRawIngest(files)
    assert IfsFeedRawIngest(files, window_hours=6).window_hours == 6


# ---------------------------------------------------------------- what is not mapped


def test_an_added_field_is_counted_by_both_readers_and_model_levels_are_not(tmp_path):
    files = syn.write_cycle(tmp_path / 'x', steps=(0, 1), extra='lcc')
    raw = IfsFeedRawIngest(files[1:], window_hours=1)
    assert raw.unmapped == {('lcc', 'surface'): 4}  # 2 steps x 2 areas; step 0's 756 model-level messages not counted
    wrf = IfsFeedIngest(files)
    assert wrf.unmapped == {('lcc', 'surface'): 4}  # cp, tcc, mx2t, ... are the raw reader's, so not counted


def test_a_field_ecmwf_stops_sending_is_refused_when_the_key_list_names_it(tmp_path):
    files = syn.write_cycle(tmp_path / 'd', steps=(0, 1), faults=[('drop', 'tcc', s, None) for s in (0, 1)])[1:]
    with pytest.raises(ValueError, match='IFS_TCC'):
        IfsFeedRawIngest(files, window_hours=1).convert(tmp_path / 'd.cfdb', variables=IFS_FEED_RAW_KEYS)


# ---------------------------------------------------------------- the WRF reader is unchanged


def test_the_wrf_reader_catalogues_what_it_did_on_a_full_order_cycle(cycles):
    ing = IfsFeedIngest(cycles['wrf'])
    assert set(ing._catalog) == WRF_CATALOGUE
    assert ing.unmapped == {}
    assert set(FEED_SOURCE_UNITS) == {n for n, _ in WRF_CATALOGUE}


def test_directory_input_finds_both_name_templates_and_nothing_else(tmp_path, cycles):
    d = tmp_path / 'mixed'
    d.mkdir()
    an, s0, s3 = cycles['wrf']
    (d / an.name).write_bytes(an.read_bytes())  # ECMWF template
    (d / 'A1D11040000110400011').write_bytes(s0.read_bytes())  # LEGACY: step 0
    (d / 'A1D11040000110403001').write_bytes(s3.read_bytes())  # LEGACY: step 3
    (d / 'A1D11040000110403001.meta.json').write_text('{}')  # a download-cache record, not GRIB
    (d / 'notes.txt').write_text('x')
    ing = IfsFeedIngest(d)
    assert sorted(p.name for p in ing.input_paths) == sorted([an.name, 'A1D11040000110400011', 'A1D11040000110403001'])


# ---------------------------------------------------------------- review ifs-feed-raw-code-1: what the checks and attrs pin


@pytest.mark.parametrize('short', ['mx2t', 'mn2t'])
def test_each_window_field_is_checked_on_its_own(tmp_path, short):
    files = syn.write_cycle(tmp_path / short, steps=(0, 1, 2), faults=[('window', 2, 2, short)])[1:]
    with pytest.raises(ValueError, match=rf"{short} at step 2 covers stepRange '0-2', this dataset expects '1-2'"):
        IfsFeedRawIngest(files, window_hours=1)


def test_a_step_shorter_than_the_window_is_refused_plainly(cycles):
    with pytest.raises(ValueError, match=r'm[xn]2t at step 1 cannot hold a 3 h window ending there'):
        IfsFeedRawIngest(cycles['1h'], window_hours=3)


def test_an_accumulation_over_an_interval_is_refused(tmp_path):
    files = syn.write_cycle(tmp_path / 'acc', steps=(0, 1, 2), faults=[('accum_range', 'tp', 2)])[1:]
    with pytest.raises(ValueError, match=r"tp at step 2 is stepType 'accum', stepRange '1-2'"):
        IfsFeedRawIngest(files, window_hours=1)


def test_an_explicit_accumulation_from_step_0_is_accepted_and_stored(tmp_path):
    files = syn.write_cycle(tmp_path / 'acc0', steps=(0, 1, 2), faults=[('accum_range', 'ssr', 2, 0)])[1:]
    path = tmp_path / 'acc0.cfdb'
    IfsFeedRawIngest(files, window_hours=1).convert(path, variables=IFS_FEED_RAW_KEYS)
    assert _compare(path, files) == 210


def test_a_new_field_in_other_units_is_refused(cycles, monkeypatch):
    monkeypatch.setitem(IfsFeedRawIngest.source_units, 'tcc', '%')
    with pytest.raises(ValueError, match=r"tcc is in '\(0 - 1\)', the mapping expects '%'"):
        IfsFeedRawIngest(cycles['1h'], window_hours=1)


def test_each_variable_sits_on_its_height_and_names_its_kind(converted, cycles):
    path, _, _ = converted['6h']
    with cfdb.open_dataset(path) as ds:
        for key, row in IFS_FEED_RAW_MAPPING.items():
            coords = ds[row['cfdb_name']].coord_names
            want = 'depth' if row['height'] == 'soil' else f'height_{int(row["height"])}m'
            assert want in coords, (key, coords)
            attrs = dict(ds[row['cfdb_name']].attrs.data)
            assert attrs == {k: v for k, v in row['attrs'].items()}, key
        assert 'height_2m' in ds['ifs_2t'].coord_names and 'height_10m' in ds['ifs_10u'].coord_names
        assert 'height_100m' in ds['ifs_100u'].coord_names and 'height_0m' in ds['ifs_tp'].coord_names
        assert 'from the start of the forecast (step 0)' in ds['ifs_tp'].attrs['comment']
        assert ds['ifs_mx2t'].attrs['comment'].startswith('The maximum over the window')
        assert ds['ifs_mn2t'].attrs['comment'].startswith('The minimum over the window')
        assert 'Values over land are kept' in ds['ifs_sst'].attrs['comment']
        assert ds['ifs_stl'].attrs['ecmwf_short_name'] == 'stl1-4'
        long_names = {r['cfdb_name']: dict(ds[r['cfdb_name']].attrs.data)['long_name'] for r in IFS_FEED_RAW_MAPPING.values()}
    # long names against the messages' own GRIB names, not against the mapping they were written from
    for p in cycles['6h'][:1]:
        with open(p, 'rb') as f:
            while (h := eccodes.codes_grib_new_from_file(f)) is not None:
                short, grib_name = eccodes.codes_get(h, 'shortName'), eccodes.codes_get(h, 'name')
                if eccodes.codes_get(h, 'typeOfLevel') != 'hybrid':
                    name, _ = _var_level(short)
                    stored = long_names[name]
                    assert stored == grib_name or (stored.split(' level')[0] in grib_name and short[:-1] in ('stl', 'swvl')) \
                        or (short.startswith('swvl') and grib_name.startswith('Volumetric soil water')), (short, stored, grib_name)
                eccodes.codes_release(h)
        for a in ('source', 'comment', 'history'):
            assert ds.attrs[a]
        assert 'IfsFeedRawIngest' in ds.attrs['history']
    names = {short: (pid, units) for short, pid, units, *_ in _messages(cycles['6h'])}
    for short, (pid, units) in names.items():
        name, lev = _var_level(short)
        row = next(r for r in IFS_FEED_RAW_MAPPING.values() if r['cfdb_name'] == name)
        assert row['attrs']['ecmwf_short_name'] in (short, f'{short[:-1]}1-4') and row['attrs']['units'] == units, short


def test_unmapped_counts_by_placement(tmp_path):
    """A known name on another level type, a WRF name at a step the WRF dataset does not read, and a second field in
    the an file are stored nowhere: each is counted (review ifs-feed-raw-code-1, finding 3)."""
    extra = [('t', 'isobaricInhPa', 850), ('lsm', 'surface', 0), ('z', 'surface', 0), 'lcc']
    files = syn.write_cycle(tmp_path / 'p', steps=(1, 2), extra=extra, faults=[('an_extra', 'slt')])
    raw = IfsFeedRawIngest(files[1:], window_hours=1)
    assert raw.unmapped == {('t', 'isobaricInhPa'): 4, ('lsm', 'surface'): 4, ('z', 'surface'): 4, ('lcc', 'surface'): 4}
    wrf_an = syn.write_cycle(tmp_path / 'q', steps=(0,), faults=[('an_extra', 'slt')])
    assert IfsFeedIngest(wrf_an).unmapped == {('slt', 'surface'): 2}


def test_a_directory_input_skips_cache_siblings_of_ecmwf_names(tmp_path, cycles):
    d = tmp_path / 'cache'
    d.mkdir()
    an, s0, _ = cycles['wrf']
    for p in (an, s0):
        (d / p.name).write_bytes(p.read_bytes())
        (d / f'{p.name}.meta.json').write_text('{}')
        (d / f'{p.name}.part').write_bytes(b'')
    (d / 'A1D1104000011040001').write_bytes(s0.read_bytes())  # 19 characters: not a LEGACY name (a truncated copy)
    (d / 'hwh_subdir').mkdir()  # a directory matching the pattern is not a file
    (d / 'A1D11040000110400099').mkdir()
    assert sorted(p.name for p in IfsFeedIngest(d).input_paths) == sorted([an.name, s0.name])

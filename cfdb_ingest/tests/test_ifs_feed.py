"""The dissemination-feed reader (``IfsFeedIngest``) on generated ECMWF-shaped cycles (``ifs_feed_synthetic``)."""

import json

import numpy as np
import pytest

pytest.importorskip('eccodes')

import cfdb  # noqa: E402

from cfdb_ingest import forecast as fc  # noqa: E402
from cfdb_ingest import ifs_feed_synthetic as syn  # noqa: E402
from cfdb_ingest.ifs_feed import FEED_SOURCE_UNITS, IFS_FEED_WPS_KEYS, IfsFeedIngest  # noqa: E402


@pytest.fixture(scope='session')
def feed_cycle(tmp_path_factory):
    return syn.write_cycle(tmp_path_factory.mktemp('feed') / 'c00', init='2026-11-04T00')


@pytest.fixture(scope='session')
def feed_cycle_12(tmp_path_factory):
    return syn.write_cycle(tmp_path_factory.mktemp('feed') / 'c12', init='2026-11-04T12')


@pytest.fixture(scope='session')
def converted(tmp_path_factory, feed_cycle):
    path = tmp_path_factory.mktemp('feedout') / 'feed.cfdb'
    result = IfsFeedIngest(feed_cycle).convert(path, variables=IFS_FEED_WPS_KEYS)
    return path, result


def _faulty(tmp_path, *faults, **kw):
    return syn.write_cycle(tmp_path / 'bad', faults=faults, **kw)


def _arr(ds, name, level_idx=0):
    """(n_lead, ny, nx) of one level of a variable (cfdb keeps every dimension on integer indexing)."""
    dv = ds[name]
    a = np.asarray(dv[0, :, level_idx, :, :].data)
    return a.reshape(a.shape[1], a.shape[-2], a.shape[-1])


def _value(ds, name, lead_idx, lat, lon, level_idx=0):
    lats, lons = np.asarray(ds['latitude'].data), np.asarray(ds['longitude'].data)
    j, i = int(np.argmin(np.abs(lats - lat))), int(np.argmin(np.abs(lons - lon)))
    return float(_arr(ds, name, level_idx)[lead_idx, j, i])


# ---------------------------------------------------------------- the index


def test_index_metadata(feed_cycle):
    ing = IfsFeedIngest(feed_cycle)
    assert str(ing.init) == '2026-11-04T00:00'
    assert ing.leads.tolist() == [0, 3, 6]
    assert ing.model_levels.tolist() == list(syn.LEVELS)
    assert ing.fingerprint == {'centre': 'ecmf', 'class': 'od', 'stream': 'oper', 'expver': '0001', 'generatingProcessIdentifier': '161'}
    assert len(ing.pv) == 276
    lon = ing._lon_axis
    assert lon[0] == 157.0 and lon[-1] == 184.0 and len(lon) == 24 + 5 - 1  # the shared 180 column kept once
    assert np.allclose(np.diff(lon), 1.0)
    assert set(IFS_FEED_WPS_KEYS) <= set(ing.variables)


def test_each_file_records_what_it_holds(feed_cycle):
    """(dataType, step) per file, so a caller can check every file's headers against its name."""
    ing = IfsFeedIngest(feed_cycle)
    assert ing.file_kinds[feed_cycle[0].name] == {('an', 0)}
    for p, step in zip(feed_cycle[1:], syn.STEPS):
        assert ing.file_kinds[p.name] == {('fc', step)}


def test_file_names_are_spelled_as_ecmwf_spells_them(feed_cycle):
    """hwh_<token>_<product>_od_oper_<an|fc>_<base>_<valid>_<step>h, both times as YYYYMMDDTHHMMSSZ."""
    import re

    pat = re.compile(r'hwh_a1_ifs-(da|ens-cf)_od_oper_(an|fc)_\d{8}T\d{6}Z_\d{8}T\d{6}Z_\d+h')
    assert all(pat.fullmatch(p.name) for p in feed_cycle), [p.name for p in feed_cycle]
    assert feed_cycle[2].name.endswith('_20261104T000000Z_20261104T030000Z_3h')


def test_directory_input_finds_the_extensionless_files(feed_cycle):
    assert len(IfsFeedIngest(feed_cycle[0].parent).input_paths) == len(feed_cycle)


# ---------------------------------------------------------------- the archive


def test_convert_layout(converted):
    path, result = converted
    assert result['status'] == 'new' and result['n_leads'] == 3
    with cfdb.open_dataset(path) as ds:
        assert fc.is_init_complete(ds, np.datetime64('2026-11-04T00:00', 'm'))
        assert fc.missing_chunks(ds, np.datetime64('2026-11-04T00:00', 'm')) == []
        ml = ds['model_level']
        assert np.asarray(ml.data).tolist() == list(syn.LEVELS)
        attrs = ml.attrs.data
        assert attrs['standard_name'] == 'atmosphere_hybrid_sigma_pressure_coordinate'
        assert attrs['hybrid_a_half'] == [float(x) for x in syn.L137_PV[:138]]
        assert attrs['hybrid_b_half'] == [float(x) for x in syn.L137_PV[138:]]
        for name in ('air_temperature', 'u_wind', 'v_wind', 'specific_humidity'):
            assert ds[name].coord_names[2] == 'model_level'
        for name in ('air_temperature', 'specific_humidity', 'terrain_height', 'log_surface_pressure', 'land_sea_mask',
                     'u_wind', 'v_wind', 'u_wind_10m', 'v_wind_10m', 'u_wind_100m', 'v_wind_100m'):
            assert ds[name].dtype.to_dict() == {'name': 'float32'}, name  # stored exactly (Decision 3; winds: metgrid's zero tests)
        assert ds['log_surface_pressure'].attrs.data['units'] == '1'
        assert 'ECMWF IFS (oper, 1 deg, model levels 135-137), ECMWF dissemination, CC-BY-4.0' in ds.attrs.data['source']
        names = ds.attrs.data['source_files']
        assert len(names) == 4 and sum('_an_' in n for n in names) == 1


def test_values_match_closed_forms_on_both_areas(converted):
    """A cell west of 180 and one east of it: a swapped area order or a one-column shift lands on the wrong value."""
    path, _ = converted
    with cfdb.open_dataset(path) as ds:
        for lat, lon in ((-42.0, 172.0), (-35.0, 182.0), (-50.0, 184.0), (-40.0, 180.0)):
            ps = syn.surface_pressure(np.array(lat), np.array(lon), 3)
            assert abs(_value(ds, 'air_temperature', 1, lat, lon, 2) - syn.model_t(np.array(lat), np.array(lon), 3, 137, ps)) < 0.03
            assert abs(_value(ds, 'u_wind', 1, lat, lon, 0) - (10.0 + 0.1 * 135 + 2.0 * np.sin(np.radians(lon * 4.0)))) < 0.01
            assert abs(_value(ds, 'air_temperature_2m', 1, lat, lon) - syn.SFC['2t'](lat, lon, 3)) < 0.02
            assert abs(np.exp(_value(ds, 'log_surface_pressure', 1, lat, lon)) - ps) < 10.0
            assert abs(_value(ds, 'surface_pressure', 1, lat, lon) - (ps + syn.SP_OFFSET_PA)) < 10.0
            assert abs(_value(ds, 'terrain_height', 2, lat, lon) - syn.terrain(lat, lon)) < 0.5  # 12-bit z, see below


def test_lsm_from_the_analysis_file_reaches_every_lead(converted):
    path, _ = converted
    with cfdb.open_dataset(path) as ds:
        lsm = _arr(ds, 'land_sea_mask')
    assert np.isfinite(lsm).all() and (lsm[0] == lsm[1]).all() and (lsm[0] == lsm[2]).all()
    assert lsm.max() == 1.0 and lsm.min() == 0.0


def test_sst_only_over_nearly_pure_water_and_ice_is_a_fraction(converted):
    path, _ = converted
    with cfdb.open_dataset(path) as ds:
        sst = _arr(ds, 'sea_surface_temp')[1]
        lsm = _arr(ds, 'land_sea_mask')[1]
        ice = _arr(ds, 'sea_ice')[1]
    assert np.isnan(sst[lsm >= 0.1]).all() and np.isfinite(sst[lsm < 0.1]).all()
    assert (ice == 0.0).all()


def test_negative_soil_moisture_is_clipped_and_step0_accumulations_are_missing(converted):
    path, _ = converted
    with cfdb.open_dataset(path) as ds:
        sm = _arr(ds, 'soil_moisture')
        tp = _arr(ds, 'precipitation')
    assert np.nanmin(sm) >= 0.0  # the fixture has -2.27e-13 in swvl1
    assert np.isnan(tp[0]).all() and np.isfinite(tp[1:]).all()


def test_append_checks_the_hybrid_coefficients(tmp_path, feed_cycle, feed_cycle_12):
    p = tmp_path / 'a.cfdb'
    IfsFeedIngest(feed_cycle).convert(p, variables=['T', 'LNSP'])
    assert IfsFeedIngest(feed_cycle_12).convert(p, variables=['T', 'LNSP'])['status'] == 'new'
    with cfdb.open_dataset(p, flag='w') as ds:
        a = list(ds['model_level'].attrs.data['hybrid_a_half'])
        a[100] += 1.0
        ds['model_level'].attrs['hybrid_a_half'] = a
    with pytest.raises(ValueError, match='hybrid_a_half'):
        IfsFeedIngest(feed_cycle).convert(p, variables=['T', 'LNSP'], overwrite=True)


def test_target_levels_are_refused(tmp_path, feed_cycle):
    with pytest.raises(ValueError, match='target_levels'):
        IfsFeedIngest(feed_cycle).convert(tmp_path / 'x.cfdb', variables=['T'], target_levels=[137])


# ---------------------------------------------------------------- refusals (each a planted defect in the files)


def test_a_source_missing_at_one_lead_is_refused_not_filled_from_step_0(tmp_path):
    """sst missing at step 3 in both areas: the SST row also reads the invariant lsm, but sst itself must not be
    broadcast from step 0 (review ifs-feed-plan-1, finding 2)."""
    paths = _faulty(tmp_path, ('drop', 'sst', 3, None))
    with pytest.raises(ValueError, match=r'sst \(sfc, level 0\) has no message at lead\(s\) \[3\]'):
        IfsFeedIngest(paths).convert(tmp_path / 'x.cfdb', variables=['SST'])


def test_a_model_level_field_missing_at_one_lead_is_refused(tmp_path):
    paths = _faulty(tmp_path, ('drop', 'q', 6, None))
    with pytest.raises(ValueError, match='has no message at lead'):
        IfsFeedIngest(paths).convert(tmp_path / 'x.cfdb', variables=IFS_FEED_WPS_KEYS)


def test_a_field_in_one_area_only_is_refused(tmp_path):
    with pytest.raises(ValueError, match='present in area'):
        IfsFeedIngest(_faulty(tmp_path, ('drop', '2t', 3, 'E')))


def _seam_t_step(paths, step):
    """The seam tolerance's unit for t at level 137: the LARGER of the two areas' packing steps."""
    import eccodes as ec

    found = {}
    for p in paths:
        with open(p, 'rb') as f:
            while (h := ec.codes_grib_new_from_file(f, headers_only=True)) is not None:
                try:
                    if (ec.codes_get(h, 'shortName'), ec.codes_get(h, 'endStep'), ec.codes_get(h, 'level')) == ('t', step, 137):
                        area = ec.codes_get(h, 'longitudeOfFirstGridPointInDegrees') % 360
                        found[area] = 2.0 ** ec.codes_get(h, 'binaryScaleFactor') * 10.0 ** -ec.codes_get(h, 'decimalScaleFactor')
                finally:
                    ec.codes_release(h)
    assert set(found) == {157.0, 180.0}, found
    return max(found.values())


def test_a_seam_disagreement_of_a_few_packing_steps_is_refused(tmp_path, feed_cycle):
    """Four packing steps on the east copy of the 180 column of t: past the 1.05-step tolerance, inside ten, so a
    tolerance loosened tenfold would pass it. The step is the larger of the two areas' (the tolerance's unit; the
    east area is all ocean, so its own step is about 30 times finer), taken from the clean cycle; the premise (2 to
    8 steps in the faulty file) is asserted."""
    shift = 4.0 * _seam_t_step(feed_cycle, syn.STEPS[-1])
    paths = _faulty(tmp_path, ('seam', shift))
    steps_off = shift / _seam_t_step(paths, syn.STEPS[-1])
    assert 2.0 < steps_off < 8.0, steps_off
    with pytest.raises(ValueError, match='180 deg column differ'):
        IfsFeedIngest(paths).convert(tmp_path / 'x.cfdb', variables=['T'])


def test_the_stitch_keeps_the_west_copy_of_the_180_column(feed_cycle):
    """The two copies differ within packing; the archive takes the west one, bit for bit (one rule, reproducible)."""
    ing = IfsFeedIngest(feed_cycle)
    west, east = ing._areas
    for short, cat, level in (('t', 'ml', 137.0), ('2t', 'sfc', 0.0), ('swvl', 'soil', 1.0)):
        by_area = ing._catalog[(short, cat)][level][3]
        w = ing._decode(*by_area[west][:2])
        e = ing._decode(*by_area[east][:2])
        stitched = ing._read_field(short, cat, level, 3)
        assert np.array_equal(stitched[:, w.shape[1] - 1], w[:, -1])
        assert np.array_equal(stitched[:, w.shape[1]:], e[:, 1:])


def test_the_natural_seam_disagreement_is_accepted(feed_cycle):
    """The two copies are packed separately (as ECMWF's are): reading every model-level field does not refuse."""
    ing = IfsFeedIngest(feed_cycle)
    for short in ('t', 'q', 'u', 'v'):
        for level in syn.LEVELS:
            for step in syn.STEPS:
                ing._read_field(short, 'ml', float(level), step)


def test_different_hybrid_coefficients_in_one_cycle_are_refused(tmp_path):
    with pytest.raises(ValueError, match='different hybrid coefficients'):
        IfsFeedIngest(_faulty(tmp_path, ('pv', 3)))


def test_another_run_fingerprint_in_one_cycle_is_refused(tmp_path):
    with pytest.raises(ValueError, match='run fingerprint'):
        IfsFeedIngest(_faulty(tmp_path, ('expver', 3)))


def test_an_analysis_other_than_lsm_is_refused(tmp_path):
    with pytest.raises(ValueError, match='only lsm is expected'):
        IfsFeedIngest(_faulty(tmp_path, ('an', '2t')))


def test_a_soil_layer_at_the_wrong_depth_is_refused(tmp_path):
    """stl2 filed at 28 cm (layer 3's top): mapping by name and checking the level refuses it; mapping by level would
    silently file it as layer 3."""
    with pytest.raises(ValueError, match='stl2 is at depth 28 cm'):
        IfsFeedIngest(_faulty(tmp_path, ('stl_level', 2, 28)))


def test_mixed_inits_are_refused(feed_cycle, feed_cycle_12):
    with pytest.raises(ValueError, match='mix forecast inits'):
        IfsFeedIngest(list(feed_cycle) + list(feed_cycle_12[1:2]))


def test_a_source_in_other_units_is_refused(feed_cycle, monkeypatch):
    monkeypatch.setitem(FEED_SOURCE_UNITS, 'lnsp', 'Pa')
    with pytest.raises(ValueError, match='lnsp is in'):
        IfsFeedIngest(feed_cycle)


def test_the_west_area_alone_is_refused(feed_cycle, tmp_path):
    import eccodes as ec

    out = tmp_path / 'west_only'
    out.mkdir()
    for p in feed_cycle:
        msgs = []
        with open(p, 'rb') as f:
            while (h := ec.codes_grib_new_from_file(f)) is not None:
                if ec.codes_get(h, 'longitudeOfFirstGridPointInDegrees') % 360.0 == 157.0:
                    msgs.append(ec.codes_get_message(h))
                ec.codes_release(h)
        (out / p.name).write_bytes(b''.join(msgs))
    with pytest.raises(ValueError, match='expected two areas'):
        IfsFeedIngest(out)


def test_a_message_scanning_another_way_is_refused(feed_cycle, tmp_path):
    import eccodes as ec

    out = tmp_path / 'scan'
    out.mkdir()
    for p in feed_cycle:
        msgs = []
        with open(p, 'rb') as f:
            while (h := ec.codes_grib_new_from_file(f)) is not None:
                if ec.codes_get(h, 'shortName') == 'msl' and ec.codes_get(h, 'endStep') == 3:  # both areas: the scan check, not the grid check, must refuse
                    ec.codes_set(h, 'jScansPositively', 1)
                msgs.append(ec.codes_get_message(h))
                ec.codes_release(h)
        (out / p.name).write_bytes(b''.join(msgs))
    with pytest.raises(ValueError, match='scans'):
        IfsFeedIngest(out)


def test_unmapped_fields_and_a_bitmapped_sithick_are_ignored(tmp_path):
    ing = IfsFeedIngest(syn.write_cycle(tmp_path / 's', sithick=True))
    assert ('sithick', 'sfc') not in ing._catalog and ('tcc', 'sfc') not in ing._catalog


def test_the_reference_l137_coefficients_are_the_generators(tmp_path):
    """One source of truth for the fixture's pv: the committed real-column reference holds ECMWF's own."""
    import pathlib

    ref = json.loads((pathlib.Path(__file__).parent / 'data' / 'hybrid_reference.json').read_text())
    assert [float(x) for x in syn.L137_PV] == ref['pv']


def test_terrain_height_comes_from_z_on_hybrid_level_1(converted):
    path, _ = converted
    with cfdb.open_dataset(path) as ds:
        h = _arr(ds, 'terrain_height')[0]
    # z is 12-bit packed over 0..2050 m * g: one step is 4.9 m2 s-2, half a step 0.25 m of height
    assert h.max() > 1000.0 and abs(h.max() - float(syn.terrain(np.array(-42.0), np.array(172.0)))) < 0.5


# ---------------------------------------------------------------- guards pinned by planted faults (review ifs-feed-code-1)


def _rewrite(paths, out_dir, edit, extra=None):
    """Copy a cycle rewriting messages: ``edit(ec, h, path_name)`` returns False to drop the message (else it may modify
    it); ``extra(ec, h, path_name)`` may return extra message bytes to append after it."""
    import eccodes as ec

    out_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for p in paths:
        msgs = []
        with open(p, 'rb') as f:
            while (h := ec.codes_grib_new_from_file(f)) is not None:
                keep = edit(ec, h, p.name)
                if keep is not False:
                    msgs.append(ec.codes_get_message(h))
                if extra is not None:
                    more = extra(ec, h, p.name)
                    if more:
                        msgs.append(more)
                ec.codes_release(h)
        q = out_dir / p.name
        q.write_bytes(b''.join(msgs))
        out.append(q)
    return out


def _is(ec, h, short, *, area=None, level=None, step=None):
    if ec.codes_get(h, 'shortName') != short:
        return False
    if area is not None and (ec.codes_get(h, 'longitudeOfFirstGridPointInDegrees') % 360.0 == 157.0) != (area == 'W'):
        return False
    if level is not None and ec.codes_get(h, 'level') != level:
        return False
    return step is None or ec.codes_get(h, 'endStep') == step


def test_constant_copies_of_the_seam_must_agree_exactly(tmp_path, feed_cycle):
    """ci is constant (bitsPerValue 0) in both areas; an east copy constant at 0.001 differs from the west's 0 by less
    than the meaningless 'step' of 1 such a message reports -- only the exact-agreement rule refuses it."""
    def edit(ec, h, name):
        if _is(ec, h, 'ci', area='E', step=3):
            ec.codes_set_values(h, np.full(ec.codes_get(h, 'numberOfValues'), 0.001))
    paths = _rewrite(feed_cycle, tmp_path / 'c', edit)
    with pytest.raises(ValueError, match='180 deg column differ'):
        IfsFeedIngest(paths).convert(tmp_path / 'x.cfdb', variables=['SEAICE'])


def test_missing_cells_in_one_copy_of_the_seam_only_are_refused(tmp_path, feed_cycle):
    def edit(ec, h, name):
        if _is(ec, h, '2t', area='W', step=3):
            v = ec.codes_get_values(h).reshape(ec.codes_get(h, 'Nj'), ec.codes_get(h, 'Ni'))
            v[5, -1] = 9999.0
            ec.codes_set(h, 'bitmapPresent', 1)
            ec.codes_set(h, 'missingValue', 9999.0)
            ec.codes_set_values(h, v.ravel())
    paths = _rewrite(feed_cycle, tmp_path / 'c', edit)
    with pytest.raises(ValueError, match='differ in missing cells'):
        IfsFeedIngest(paths).convert(tmp_path / 'x.cfdb', variables=['T2'])


@pytest.mark.parametrize('key, value, match', [
    ('latitudeOfFirstGridPointInDegrees', -28.0, 'disagree on la1'),
    ('longitudeOfFirstGridPointInDegrees', 181.0, 'east area starts at'),
])
def test_the_two_areas_must_share_their_geometry(tmp_path, feed_cycle, key, value, match):
    def edit(ec, h, name):
        if ec.codes_get(h, 'longitudeOfFirstGridPointInDegrees') % 360.0 != 157.0:
            v = value
            if key.startswith('longitude') and ec.codes_get(h, 'edition') == 1:
                v -= 360.0
            if key.startswith('latitude'):
                ec.codes_set(h, 'latitudeOfLastGridPointInDegrees', -52.0)
            else:
                ec.codes_set(h, 'longitudeOfLastGridPointInDegrees', (185.0 - 360.0) if ec.codes_get(h, 'edition') == 1 else 185.0)
            ec.codes_set(h, key, v)
    with pytest.raises(ValueError, match=match):
        IfsFeedIngest(_rewrite(feed_cycle, tmp_path / 'c', edit))


def test_a_missing_soil_layer_is_refused(tmp_path, feed_cycle):
    paths = _rewrite(feed_cycle, tmp_path / 'c', lambda ec, h, n: not ec.codes_get(h, 'shortName') == 'stl4')
    with pytest.raises(ValueError, match='soil layers'):
        IfsFeedIngest(paths).convert(tmp_path / 'x.cfdb', variables=['STL'])


def test_model_level_fields_on_different_level_sets_are_refused(tmp_path, feed_cycle):
    paths = _rewrite(feed_cycle, tmp_path / 'c', lambda ec, h, n: not _is(ec, h, 'u', level=136))
    with pytest.raises(ValueError, match='different level sets'):
        IfsFeedIngest(paths).convert(tmp_path / 'x.cfdb', variables=IFS_FEED_WPS_KEYS)


def test_a_gap_in_the_model_levels_is_refused(tmp_path, feed_cycle):
    def edit(ec, h, n):
        return not (ec.codes_get(h, 'typeOfLevel') == 'hybrid' and ec.codes_get(h, 'level') == 136)
    with pytest.raises(ValueError, match='contiguous'):
        IfsFeedIngest(_rewrite(feed_cycle, tmp_path / 'c', edit)).convert(tmp_path / 'x.cfdb', variables=IFS_FEED_WPS_KEYS)


def test_lnsp_off_level_1_is_refused(tmp_path, feed_cycle):
    def edit(ec, h, n):
        if _is(ec, h, 'lnsp', step=3):
            ec.codes_set(h, 'level', 2)
    with pytest.raises(ValueError, match='ECMWF files it under level 1'):
        IfsFeedIngest(_rewrite(feed_cycle, tmp_path / 'c', edit))


def test_another_data_type_is_refused(tmp_path, feed_cycle):
    def edit(ec, h, n):
        if _is(ec, h, 'msl', area='W', step=3):
            ec.codes_set(h, 'type', 'pf')
    with pytest.raises(ValueError, match="dataType 'pf'"):
        IfsFeedIngest(_rewrite(feed_cycle, tmp_path / 'c', edit))


def test_a_short_pv_array_is_refused(tmp_path, feed_cycle):
    def edit(ec, h, n):
        if _is(ec, h, 't', area='W', level=137, step=3):
            ec.codes_set_array(h, 'pv', np.arange(100, dtype=float))
    with pytest.raises(ValueError, match='expected 276'):
        IfsFeedIngest(_rewrite(feed_cycle, tmp_path / 'c', edit))


def test_append_also_checks_the_b_coefficients(tmp_path, feed_cycle, feed_cycle_12):
    p = tmp_path / 'a.cfdb'
    IfsFeedIngest(feed_cycle).convert(p, variables=['T', 'LNSP'])
    with cfdb.open_dataset(p, flag='w') as ds:
        b = list(ds['model_level'].attrs.data['hybrid_b_half'])
        b[130] += 0.001
        ds['model_level'].attrs['hybrid_b_half'] = b
    with pytest.raises(ValueError, match='hybrid_b_half'):
        IfsFeedIngest(feed_cycle_12).convert(p, variables=['T', 'LNSP'])


def test_sst_is_kept_strictly_below_the_land_fraction_cut():
    from cfdb_ingest.ifs import SST_MAX_LAND_FRACTION
    from cfdb_ingest.ifs_feed import FEED_TRANSFORMS

    lsm = np.array([0.0, SST_MAX_LAND_FRACTION - 1e-6, SST_MAX_LAND_FRACTION, 1.0])
    out = FEED_TRANSFORMS['sst_over_water']({'sst': np.full(4, 290.0), 'lsm': lsm}, None)
    assert np.isfinite(out[:2]).all() and np.isnan(out[2:]).all()


def test_unmapped_extras_never_refuse_a_cycle(tmp_path, feed_cycle):
    """A field ECMWF adds -- on a third area, from another stream, as an extra analysis, at another step -- is never
    read, so it must not refuse the cycle (review ifs-feed-code-1, finding 4)."""
    def extra(ec, h, name):
        if not _is(ec, h, 'tcc', area='W'):
            return None
        out = []
        for setter in (
            lambda c: (ec.codes_set(c, 'longitudeOfFirstGridPointInDegrees', 150.0 - 360.0 if ec.codes_get(c, 'edition') == 1 else 150.0)),
            lambda c: ec.codes_set(c, 'stream', 'wave'),
            lambda c: ec.codes_set(c, 'stepRange', str(ec.codes_get(c, 'endStep') + 1)),
        ):
            c = ec.codes_clone(h)
            setter(c)
            out.append(ec.codes_get_message(c))
            ec.codes_release(c)
        return b''.join(out)

    def edit(ec, h, name):
        return True
    paths = _rewrite(feed_cycle, tmp_path / 'c', edit, extra)
    ing = IfsFeedIngest(paths)
    for p, step in zip(paths[1:], syn.STEPS):
        assert ing.file_kinds[p.name] == {('fc', step)}
    ing.convert(tmp_path / 'x.cfdb', variables=IFS_FEED_WPS_KEYS)


def test_the_seam_tolerance_is_the_slack_times_the_coarser_step():
    from cfdb_ingest.ifs_feed import SEAM_SLACK, seam_tolerance

    assert SEAM_SLACK == 1.05
    assert seam_tolerance(0.01, 0.002) == pytest.approx(1.05 * 0.01)
    assert seam_tolerance(0.002, 0.01) == pytest.approx(1.05 * 0.01)
    assert seam_tolerance(0.0, 0.0) == 0.0


def test_a_field_twice_in_one_area_is_refused(tmp_path, feed_cycle):
    def extra(ec, h, name):
        return ec.codes_get_message(h) if _is(ec, h, 'msl', area='E', step=3) else None
    with pytest.raises(ValueError, match='appears twice'):
        IfsFeedIngest(_rewrite(feed_cycle, tmp_path / 'c', lambda ec, h, n: True, extra))


def test_a_message_on_another_grid_within_an_area_is_refused(tmp_path, feed_cycle):
    """One west message cropped by a row: the area's grid must be the same in every message."""
    def edit(ec, h, name):
        if _is(ec, h, 'msl', area='W', step=3):
            nj, ni = ec.codes_get(h, 'Nj'), ec.codes_get(h, 'Ni')
            v = ec.codes_get_values(h).reshape(nj, ni)[:-1]
            ec.codes_set(h, 'Nj', nj - 1)
            ec.codes_set(h, 'latitudeOfLastGridPointInDegrees', ec.codes_get(h, 'latitudeOfLastGridPointInDegrees') + 1.0)
            ec.codes_set_values(h, v.ravel())
    with pytest.raises(ValueError, match="grid .* differs from area"):
        IfsFeedIngest(_rewrite(feed_cycle, tmp_path / 'c', edit))


def test_sea_ice_is_clipped_to_a_fraction(tmp_path, feed_cycle):
    """GRIB rounding can carry a fraction past 1 (tcc reaches 1.0019 in the real files); the archive stores <= 1."""
    def edit(ec, h, name):
        if _is(ec, h, 'ci', area='W', step=3):
            v = np.zeros(ec.codes_get(h, 'numberOfValues'))
            v[100], v[101] = 1.0019, 0.5
            ec.codes_set(h, 'bitsPerValue', 12)
            ec.codes_set_values(h, v)
    paths = _rewrite(feed_cycle, tmp_path / 'c', edit)
    p = tmp_path / 'x.cfdb'
    IfsFeedIngest(paths).convert(p, variables=['SEAICE'])
    with cfdb.open_dataset(p) as ds:
        ice = _arr(ds, 'sea_ice')
    assert np.nanmax(ice) <= 1.0 and np.nanmax(ice) > 0.99


def test_a_mapped_field_on_an_unknown_level_type_is_refused(tmp_path, feed_cycle):
    def edit(ec, h, name):
        if _is(ec, h, 'msl', area='W', step=3):
            ec.codes_set(h, 'typeOfLevel', 'isobaricInhPa')
            ec.codes_set(h, 'level', 500)
    with pytest.raises(ValueError, match='does not know how to place'):
        IfsFeedIngest(_rewrite(feed_cycle, tmp_path / 'c', edit))

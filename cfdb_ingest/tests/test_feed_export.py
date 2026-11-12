"""The model-level WPS export (``cfdb_to_int``, model-level mode) on an archive built from a generated feed cycle."""

import shutil

import numpy as np
import pytest

pytest.importorskip('eccodes')

import cfdb  # noqa: E402

from cfdb_ingest import ifs_feed_synthetic as syn  # noqa: E402
from cfdb_ingest.cfdb_to_int import convert_cfdb_to_int  # noqa: E402
from cfdb_ingest.ifs_feed import IFS_FEED_WPS_KEYS, IfsFeedIngest  # noqa: E402
from cfdb_ingest.tests.wps_int_reader import read_int_file  # noqa: E402

INIT = '2026-11-04T00'


@pytest.fixture(scope='session')
def feed_archive(tmp_path_factory):
    d = tmp_path_factory.mktemp('feedexp')
    path = d / 'feed.cfdb'
    IfsFeedIngest(syn.write_cycle(d / 'cycle', init=INIT)).convert(path, variables=IFS_FEED_WPS_KEYS)
    return path


@pytest.fixture(scope='session')
def exported_raw(tmp_path_factory, feed_archive):
    """Each file's records as written, in order (a dict keyed by field and level would hide a duplicate)."""
    out = tmp_path_factory.mktemp('feedint')
    files = convert_cfdb_to_int(feed_archive, output_prefix=str(out / 'IFS'), init=INIT, hour_interval=3)
    return [read_int_file(f) for f in files]


@pytest.fixture(scope='session')
def exported(exported_raw):
    return [{(r['field'], float(r['xlvl'])): r for r in recs} for recs in exported_raw]


def _stored(path, name, level_idx=0):
    with cfdb.open_dataset(path) as ds:
        a = np.asarray(ds[name][0, :, level_idx, :, :].data, dtype='float64')
    return a.reshape(a.shape[1], a.shape[-2], a.shape[-1])


def test_every_model_level_carries_the_full_set(exported):
    assert len(exported) == len(syn.STEPS)
    for recs in exported:
        for k in syn.LEVELS:
            for field in ('TT', 'UU', 'VV', 'SPECHUMD', 'PRESSURE', 'HGT', 'RH'):
                assert (field, float(k)) in recs, (field, k)
        assert ('PSFC', 200100.0) in recs and ('SOILHGT', 200100.0) in recs
        model_level_records = [key for key in recs if key[1] < 1000.0]
        assert len(model_level_records) == 7 * len(syn.LEVELS)


def test_psfc_is_exp_lnsp_not_sp(feed_archive, exported):
    """The fixture's sp sits 500 Pa off exp(lnsp) (the real gap reaches 1,200 Pa): PSFC must be exp(lnsp)."""
    lnsp = _stored(feed_archive, 'log_surface_pressure')
    sp = _stored(feed_archive, 'surface_pressure')
    for i, recs in enumerate(exported):
        psfc = recs[('PSFC', 200100.0)]['slab']
        assert np.allclose(psfc, np.exp(lnsp[i]), rtol=0, atol=0.05)
        assert np.abs(psfc - sp[i]).min() > 400.0


def test_pressure_is_the_mean_of_the_half_levels(feed_archive, exported):
    """Computed here from the archive's lnsp and the stored coefficients, independently of hybrid.py."""
    with cfdb.open_dataset(feed_archive) as ds:
        attrs = ds['model_level'].attrs.data
    a, b = np.asarray(attrs['hybrid_a_half']), np.asarray(attrs['hybrid_b_half'])
    ps = np.exp(_stored(feed_archive, 'log_surface_pressure'))
    for i, recs in enumerate(exported):
        for k in syn.LEVELS:
            want = 0.5 * (a[k - 1] + b[k - 1] * ps[i] + a[k] + b[k] * ps[i])
            assert np.allclose(recs[('PRESSURE', float(k))]['slab'], want, rtol=1e-6, atol=0)


def test_heights_rise_upward_from_the_terrain(feed_archive, exported):
    zs = _stored(feed_archive, 'terrain_height')
    for i, recs in enumerate(exported):
        h = [recs[('HGT', float(k))]['slab'] for k in syn.LEVELS]  # 135, 136, 137: upper first
        assert (h[0] > h[1]).all() and (h[1] > h[2]).all() and (h[2] > zs[i]).all()
        assert (h[2] - zs[i]).max() < 15.0  # the lowest IFS full level is about 10 m up


def test_specific_humidity_is_clipped_at_zero(feed_archive, exported):
    """The fixture has q = -1e-9 in one top-level cell: the archive keeps it (float32), the export clips it."""
    assert _stored(feed_archive, 'specific_humidity', 0).min() < 0.0
    for recs in exported:
        for k in syn.LEVELS:
            assert recs[('SPECHUMD', float(k))]['slab'].min() >= 0.0


def test_no_record_is_written_twice(exported_raw):
    """In particular PSFC: exp(lnsp) only, never the stored sp as a second PSFC record."""
    for recs in exported_raw:
        keys = [(r['field'], float(r['xlvl'])) for r in recs]
        assert len(keys) == len(set(keys))
        assert keys.count(('PSFC', 200100.0)) == 1


def _dataset_with(tmp_path, build):
    p = tmp_path / 'x.cfdb'
    with cfdb.open_dataset(p, flag='n', dataset_type='grid_forecast') as ds:
        build(ds)
    return p


def _base(ds, zname=None, zdata=None, init='2026-11-04T00:00'):
    from cfdb_ingest import forecast as fc

    fc.create_forecast_coords(ds, np.datetime64(init, 'm'), np.array([0, 3]), step_minutes=360)
    ds.create.coord.lat(data=np.array([-41.0, -40.0]), step=True)
    ds.create.coord.lon(data=np.array([172.0, 173.0]), step=True)
    ds.create.crs.from_user_input(4326, x_coord='longitude', y_coord='latitude')
    if zname:
        ds.create.coord.generic(zname, data=zdata, axis='z')
    fc.mark_init_complete(ds, np.datetime64(init, 'm'))


def test_a_variable_on_an_unknown_coordinate_is_refused(tmp_path):
    """Before 0.9.0 a model-level air_temperature on an unrecognised coordinate fell into the surface group and the
    files carried no upper air (review ifs-feed-plan-1, finding 1)."""

    def build(ds):
        _base(ds, 'foo_level', np.array([1, 2], dtype='int16'))
        v = ds.create.data_var.generic('air_temperature', ('forecast_reference_time', 'forecast_period', 'foo_level', 'latitude', 'longitude'), dtype='float32')
        v[:] = np.full(v.shape, 280.0, dtype='float32')

    with pytest.raises(ValueError, match="does not know how to export"):
        convert_cfdb_to_int(_dataset_with(tmp_path, build), output_prefix=str(tmp_path / 'IFS'), init=INIT, hour_interval=3)


def test_model_levels_without_lnsp_are_refused(tmp_path, feed_archive):
    p = tmp_path / 'nolnsp.cfdb'
    IfsFeedIngest(syn.write_cycle(tmp_path / 'c', init=INIT)).convert(p, variables=[k for k in IFS_FEED_WPS_KEYS if k != 'LNSP'])
    with pytest.raises(ValueError, match='log_surface_pressure'):
        convert_cfdb_to_int(p, output_prefix=str(tmp_path / 'IFS'), init=INIT, hour_interval=3)


def test_pressure_and_model_levels_together_are_refused(tmp_path):
    def build(ds):
        _base(ds, 'model_level', np.array([136, 137], dtype='int16'))
        ds.create.coord.pressure(data=np.array([85000.0]), axis=None)  # one z axis per dataset
        for name, z in (('air_temperature', 'model_level'), ('u_wind', 'pressure')):
            v = ds.create.data_var.generic(name, ('forecast_reference_time', 'forecast_period', z, 'latitude', 'longitude'), dtype='float32')
            v[:] = np.full(v.shape, 1.0, dtype='float32')

    with pytest.raises(ValueError, match='both pressure-level and model-level'):
        convert_cfdb_to_int(_dataset_with(tmp_path, build), output_prefix=str(tmp_path / 'IFS'), init=INIT, hour_interval=3)


# ---------------------------------------------------------------- values, not just presence (review ifs-feed-code-1)


def _ml(path, name, k_idx):
    return _stored(path, name, k_idx)


def test_model_level_values_are_the_archive_values(feed_archive, exported):
    """TT, UU, VV, SPECHUMD per level equal the stored fields (q clipped at 0); RH is a percentage of the archive's q,
    t and p; the surface term of HGT is the terrain height."""
    from cfdb_ingest import thermo

    with cfdb.open_dataset(feed_archive) as ds:
        attrs = ds['model_level'].attrs.data
    a, b = np.asarray(attrs['hybrid_a_half']), np.asarray(attrs['hybrid_b_half'])
    ps = np.exp(_stored(feed_archive, 'log_surface_pressure'))
    zs = _stored(feed_archive, 'terrain_height')
    for i, recs in enumerate(exported):
        for k_idx, k in enumerate(syn.LEVELS):
            t = _ml(feed_archive, 'air_temperature', k_idx)[i]
            q = np.clip(_ml(feed_archive, 'specific_humidity', k_idx)[i], 0.0, None)
            u = _ml(feed_archive, 'u_wind', k_idx)[i]
            v = _ml(feed_archive, 'v_wind', k_idx)[i]
            assert np.array_equal(recs[('TT', float(k))]['slab'], t.astype('float32'))
            assert np.array_equal(recs[('UU', float(k))]['slab'], np.where(u == 0, 1e-6, u).astype('float32'))
            assert np.array_equal(recs[('VV', float(k))]['slab'], np.where(v == 0, 1e-6, v).astype('float32'))
            assert np.array_equal(recs[('SPECHUMD', float(k))]['slab'], q.astype('float32'))
            p = 0.5 * (a[k - 1] + b[k - 1] * ps[i] + a[k] + b[k] * ps[i])
            assert np.allclose(recs[('RH', float(k))]['slab'], thermo.rh_from_q_t_p(q, t, p) * 100.0, rtol=1e-5, atol=1e-4)
        # the lowest full level sits a few metres above the terrain: dropping zs*g would put it near 0
        h137 = recs[('HGT', 137.0)]['slab']
        assert (h137 - zs[i] > 0).all() and (h137 - zs[i] < 15.0).all()


def test_a_six_hourly_export_takes_the_right_leads(tmp_path, feed_archive, exported):
    out = tmp_path / 'six'
    out.mkdir()
    files = convert_cfdb_to_int(feed_archive, output_prefix=str(out / 'IFS'), init=INIT, hour_interval=6)
    assert [f.name for f in files] == ['IFS:2026-11-04_00', 'IFS:2026-11-04_06']
    recs = {(r['field'], float(r['xlvl'])): r['slab'] for r in read_int_file(files[1])}
    for key in (('TT', 136.0), ('UU', 135.0), ('PSFC', 200100.0), ('HGT', 137.0), ('PRESSURE', 135.0)):
        assert np.array_equal(recs[key], exported[2][key]['slab']), key  # the 6 h record is lead index 2, not 1


def test_exact_zero_winds_are_nudged_for_metgrid_on_every_route(tmp_path, feed_archive, ifs_cycle_dir):
    """An exact 0.0 wind makes metgrid's 16-point oned() change method; the export writes WIND_ZERO_NUDGE instead.
    Feed (model levels) and open data (pressure levels and 10 m) alike."""
    from cfdb_ingest.cfdb_to_int import WIND_ZERO_NUDGE
    from cfdb_ingest.ifs import IfsIngest

    feed = tmp_path / 'feed.cfdb'
    shutil.copytree(feed_archive, feed) if feed_archive.is_dir() else shutil.copyfile(feed_archive, feed)
    with cfdb.open_dataset(feed, flag='w') as ds:
        u = ds['u_wind']
        row = np.asarray(u[0, :, 1, :, :].data)
        row[0, 0, 0, 3, 4] = 0.0  # (init, lead, level, y, x): cfdb keeps every dimension
        u[0, :, 1, :, :] = row
    files = convert_cfdb_to_int(feed, output_prefix=str(tmp_path / 'F'), init=INIT, hour_interval=3)
    recs = {(r['field'], float(r['xlvl'])): r['slab'] for r in read_int_file(files[0])}
    assert recs[('UU', float(syn.LEVELS[1]))][3, 4] == np.float32(WIND_ZERO_NUDGE)

    open_p = tmp_path / 'open.cfdb'
    IfsIngest(ifs_cycle_dir).convert(open_p, bbox=(160.0, -50.0, 190.0, -30.0), variables=['U', 'V', 'U10', 'V10', 'T', 'T2', 'SP', 'GH', 'RH', 'TD2'])
    with cfdb.open_dataset(open_p, flag='w') as ds:
        for name, level in (('u_wind', 1), ('u_wind_10m', 0)):
            row = np.asarray(ds[name][0, :, level, :, :].data)
            row[0, 0, 0, 2, 2] = 0.0
            ds[name][0, :, level, :, :] = row
    files = convert_cfdb_to_int(open_p, output_prefix=str(tmp_path / 'O'), init='2026-09-13T00', hour_interval=3)
    slabs = [(r['field'], r['xlvl'], r['slab']) for r in read_int_file(files[0]) if r['field'] in ('UU', 'VV')]
    assert all((s != 0.0).all() for _, _, s in slabs)
    assert sum(int((s == np.float32(WIND_ZERO_NUDGE)).sum()) for _, _, s in slabs) >= 2


def test_a_missing_wind_on_a_model_level_is_refused(tmp_path, feed_archive):
    p = tmp_path / 'nan.cfdb'
    shutil.copyfile(feed_archive, p)
    with cfdb.open_dataset(p, flag='w') as ds:
        row = np.asarray(ds['v_wind'][0, :, 0, :, :].data)
        row[0, 1, 0, 0, 0] = np.nan
        ds['v_wind'][0, :, 0, :, :] = row
    with pytest.raises(ValueError, match='wind on model level'):
        convert_cfdb_to_int(p, output_prefix=str(tmp_path / 'IFS'), init=INIT, hour_interval=3)


def test_model_levels_without_their_coefficients_are_refused(tmp_path, feed_archive):
    p = tmp_path / 'noab.cfdb'
    shutil.copyfile(feed_archive, p)
    with cfdb.open_dataset(p, flag='w') as ds:
        attrs = dict(ds['model_level'].attrs.data)
        for k in ('hybrid_a_half', 'hybrid_b_half'):
            attrs.pop(k)
        ds['model_level'].attrs.clear()
        ds['model_level'].attrs.update(attrs)
    with pytest.raises(ValueError, match='lacks its hybrid_a_half'):
        convert_cfdb_to_int(p, output_prefix=str(tmp_path / 'IFS'), init=INIT, hour_interval=3)

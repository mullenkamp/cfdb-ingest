# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

cfdb-ingest is a Python package for converting netCDF4/HDF5 files from various meteorological sources (WRF, ERA5) into the cfdb format, standardizing variable names and attributes/metadata to CF conventions.

Requires Python >= 3.10. Uses UV for environment management and Hatchling as the build backend.

## Development Commands

```bash
uv sync                                          # Setup environment
uv run pytest                                    # Run all tests
uv run pytest cfdb_ingest/tests/test_wrf.py      # Run WRF tests
uv run pytest cfdb_ingest/tests/test_era5.py     # Run ERA5 tests
uv run pytest cfdb_ingest/tests/test_era5.py::TestConvertSurface::test_2m_variable  # Single test
```

## Code Style

- **Line length**: 120
- **Formatter**: Black (skip string normalization)
- **Linter**: Ruff with extensive rule set (see `[tool.ruff]` in pyproject.toml)
- **Relative imports banned** -- use absolute imports only (`from cfdb_ingest.module import ...`)

## Architecture

- `cfdb_ingest/`
  - `base.py` -- `H5Ingest` abstract base class. Handles variable classification (surface/level/soil), named height coordinates, cfdb dataset creation, and three population strategies (rechunkit, per-timestep, batch). Subclass hooks: `file_glob_pattern`, `x_coord_name`/`y_coord_name`, `_init_source_metadata()`, `_create_spatial_coords()`.
  - `wrf.py` -- `WrfIngest(H5Ingest)` for WRF wrfout files. CRS parsing from MAP_PROJ, wind rotation via COSALPHA/SINALPHA, 3D eta-to-height/pressure interpolation, 55 variable mappings (0.10.1) with ~30 transforms.
  - `wrf.py` (0.7.0) -- `WrfPlevIngest(WrfIngest)` for WRF pressure-level diagnostics (`wrfplevels`, auxhist23): native `pressure` axis from `P_PL`, `p_lev_missing` -> NaN in `_post_block_transform`, U_PL/V_PL rotated with `grid_rotation` (analytic; `static_path` wrfout cross-check). Reference: `docs/reference/wrf-plevel-variables.md`.
  - `era5.py` -- `Era5Ingest(H5Ingest)` for NCAR ERA5 NetCDF files. One-variable-per-file handling with `_var_file_map`/`_var_time_map`. EPSG:4326 lat/lon grid. 94 variable mappings. Z disambiguation (pressure-level vs invariant). Split/combined output modes.
  - `ifs.py` -- `IfsIngest` for ECMWF IFS open-data forecast GRIB2 (one cycle per instance; standalone, no h5py machinery). Two-pass read (headers, then per (variable, level) decode/clip) into a `grid_forecast` dataset via `ForecastWriter`. 31 variable mappings; eccodes is the optional `ifs` extra (`eccodeslib` for CCSDS packing).
  - `ifs.py` (0.9.0) -- the open-data internals are class-level hooks (`variable_mapping`, `source_units`, `transforms`, `stack_transforms`, `level_category`, `level_coord_name`, `invariant_sources`, `_classify`, `_check_units`, `_check_ready`, `_select_levels`, `_level_keys`, `_create_level_coord`, `_validate_level_coord`); the module tables stay as the open-data values (ifs-download imports them). The open path is byte-identical to 0.8.1 (A/B over 8 scenarios incl. a cross-version append and the tiling branch, raw chunk bytes + order-sensitive sys meta + attrs; four silent plants each detected).
  - `ifs_feed.py` (0.9.0) -- `IfsFeedIngest(IfsIngest)` for ECMWF's dissemination feed (the paid `hwh_` files): GRIB1 + GRIB2 in one file, two areas joined at 180 (seam checked within `SEAM_SLACK` = 1.05 packing steps; the west copy kept), `t`/`q`/`u`/`v` on `hybrid` levels with the hybrid coefficients in the `model_level` coordinate's attrs, `lnsp`/`z` on hybrid level 1, `stl`/`swvl` on `depthBelowLandLayer`, `lsm` from the `an` file (`invariant_sources`), a run fingerprint, and `_check_ready` (every source at every lead, before any write). `IFS_FEED_VARIABLE_MAPPING` (29 rows, the WRF-forcing set; float32 for model-level `t`/`q`, every wind, terrain height, lnsp, lsm -- winds because the 0.01 m/s template makes exact zeros that metgrid's 16-point `oned` mishandles, up to 0.64 m/s in met_em).
  - `ifs_feed.py` (0.10.0) -- `IfsFeedRawIngest(IfsFeedIngest)`: every single-level field of a cycle's `fc` files AS DELIVERED (float32 of the decoded value, ECMWF units, accumulations from step 0, no transform, no mask, the `mx2t`/`mn2t` step-0 placeholder 0 K kept), one dataset per cadence; `IFS_FEED_RAW_MAPPING` (29 rows for 35 fields, names `ifs_<shortName>` outside cfdb-vars), its own `RAW_SOURCE_UNITS` (the WRF reader's `FEED_SOURCE_UNITS` is NOT extended), a window check on `stepRange` (= `window_hours`, step 0 `'0'`). Both readers count `unmapped` messages BY PLACEMENT (`_stored_elsewhere`: the WRF reader leaves single-level fields to the raw datasets, the raw reader leaves hybrid `t/q/u/v/lnsp/z` to the WRF dataset; everything else is counted), the raw reader refuses accumulations not encoded from step 0 (accepted: `instant` with `stepRange == step`, or `accum` with `0-<step>`), and both glob both ECMWF name templates (`hwh_*` and the 20-character LEGACY `A1D…`; names with a `.` skipped). Plan `ifs-feed-raw-plan-1` (wrf-forecasts hub).
  - `hybrid.py` (0.9.0) -- pressure and geopotential height on model levels (ECMWF `compute_geopotential_on_ml`, alpha term, RD 287.06), integrated upward over whole lead rows; refuses level 1, gaps, and NaN.
  - `ifs_feed_synthetic.py` (0.9.0, public) -- an ECMWF-shaped feed cycle (both editions, both areas, interleaved messages, real L137 `pv`, `bitsPerValue = 0` fields, negative `swvl`, `sp` 500 Pa off `exp(lnsp)`, a negative `q`) with `faults=` for refusal tests.
  - `forecast_archive.py` -- the S3 archive protocol (extra `archive`): open/refuse-create, retention, two-commit `push_and_mark`, sidecar, flock, SIGTERM, `break_locks`.
  - `wrf_synthetic.py` -- deterministic synthetic wrfout generator for tests (public, like `ifs_synthetic`).
  - `grid.py` (0.6.0) -- the rules for growing one `grid` dataset over many `convert(..., extend=True)` calls: `validate_target`, `place_times` (append / prepend across placeholder gaps / overwrite; refuses non-consecutive, off-step, both-ends), `time_anchor`, `time_bands` (bands on the absolute chunk grid), `missing_chunks`. Time axis has an explicit numeric step; a gap is a placeholder (cfdb auto-fill); frames missing from a window are unwritten slots reported in `convert`'s result. No completeness tracking: re-runs are idempotent overwrites.
  - `checks.py` (0.6.0) -- `check_encodable`: refuses values a packed dtype cannot store (cfdb would store them as missing); called by every write path (base writers, `ForecastWriter.put`).
  - `forecast.py` -- the `grid_forecast` rules shared by every source: `(forecast_reference_time, forecast_period, level, y, x)` layout, explicit init step in minutes, lead `units`, `open_target` (path or open handle; remote-backed paths refused), `place_init` (new / backfill / overwrite), completion marker `attrs['complete_inits']`, `forecast_chunk_shape`, and `ForecastWriter` (one lead-span buffered per (variable, level), written once), `missing_chunks` / `init_index` (0.5.0).
  - `thermo.py` -- RH diagnostics (Thompson RSLF from q/t; Clausius-Clapeyron from T/Td). **Relative humidity is a 0-1 fraction everywhere in cfdb** (cfdb-vars >= 0.2.4: precision 0.001, units '1'); the WPS exporter multiplies by 100.
  - `cli.py` -- Typer CLI with `wrf` (incl. `--forecast`), `era5`, `ifs`, `ifs-feed` (0.9.0), and `cfdb-to-int` (incl. `--init`) commands.
  - `cfdb_to_int.py` -- cfdb to WPS intermediate file conversion, for `grid` and `grid_forecast` (one init) datasets. Matches variables by canonical stored name (height suffix stripped), handles 4-D surface variables, refuses two candidates for one WPS field, reads chunk-aligned. 0.9.0: a model-level mode (`model_level` coordinate: `PRESSURE`/`GHT`/`RH` computed per level by `hybrid.py`, `PSFC = exp(lnsp)`, `sp` never exported), and a variable some table exports that sits on any unrecognised coordinate is refused.
- `cfdb_ingest/tests/`
  - `test_wrf.py` -- 92 WRF conversion tests using subsetted real data in `tests/data/`
  - `test_era5.py` -- 43 ERA5 conversion tests using synthetic data in `tests/data/era5/`
  - `test_wrf_plevels.py` (0.7.0) -- pressure-level ingest and the WrfIngest rotation guard; every guard mutation-checked (23 author mutants + 16 from code review + 2 chunk-I/O mutants, all killed). Four tests run on REAL WRF output: `tests/data/wrf_plevels/` is a 50 x 50 Southern Alps crop of the Hetzner `plev_test_2023-02` run (mode 1, as the pipeline uploaded it) and its wrfout, made by `create_test_data.create_plevel_subset`; they fail on 8 re-applied defects. Mutation runners must set `PYTHONDONTWRITEBYTECODE=1` and purge `__pycache__` after each restore: a same-length, same-second restore leaves the mutant's `.pyc` looking current
  - `create_test_data.py` -- generates subsetted WRF test files from full wrfout via ncks
  - `create_era5_test_data.py` -- generates synthetic ERA5 test files via h5py
  - `cfdb_ingest/ifs_synthetic.py` (public module, not under tests/) -- generates a synthetic IFS cycle as real GRIB2 (eccodes) with every production quirk (dateline seam, CCSDS, `soilLayer` indices, `sithick` bitmap, 0 h-only orography, accumulated fields); closed-form values exported for assertions. Generated into a session temp dir by the `ifs_cycle_*` fixtures (deterministic, sub-second) -- nothing binary is committed. Public so `ifs-download` can build the same cycles in its tests.
  - `test_ifs.py`, `test_forecast.py`, `test_wrf_forecast.py`, `test_cfdb_to_int.py`, `test_base_helpers.py` -- forecast mode, the exporter (round-trips through `wps_int_reader.py`, a minimal WPS intermediate-format reader), and the shared helpers
  - `test_ifs_feed.py`, `test_feed_export.py`, `test_hybrid.py` (0.9.0) -- the feed reader (each refusal from a planted fault in the generated files), the model-level export, and the height arithmetic against `data/hybrid_reference.json`: three REAL columns from ECMWF's test delivery with the prototype converter's PRESSURE/HGT/RH (the run that drove the paid-feed WRF test), regenerated by `make_hybrid_reference.py`. The full-level heights have no closed form, so this is what fails a missing alpha or a wrong constant. 28 author mutants of the reader (16), the exporter (4), the seam rule (1) and `hybrid.py` (7), plus the 29 that survived the review arms' mutation runs (ifs-feed-code-1), re-run after new tests: all killed (separately: 6 planted defects against the real-data equivalence gate, 4 silent plants against the open-path A/B).

## 0.10.0 (release note)

**Raw single-level datasets for the paid feed** (plan `ifs-feed-raw-plan-1`, wrf-forecasts hub, reviewed by Fable 5.2
and Sonnet 5.5). New: `IfsFeedRawIngest`, `IFS_FEED_RAW_MAPPING` / `IFS_FEED_RAW_KEYS`, `RAW_SOURCE_UNITS`,
`ACCUM_SOURCES`, and `IfsFeedIngest.unmapped` (counts, by placement, of messages no feed dataset stores). The raw reader stores every
single-level field as `float32(decode)`; on eight real files of the 2026-11-12 12z delivery all 420 single-level
messages are stored bit for bit. A directory input now finds both ECMWF name templates (`hwh_*` and LEGACY `A1D…`;
`IfsIngest` accepts a tuple of globs and lists files only). The WRF reader's catalogue is unchanged on a full-order cycle
(a test pins its 27 pairs). The synthetic generator writes the full order: `cp`, `sf`, `e`, `pev`, `ssr`, `str`, and
`mx2t`/`mn2t` with the order's windows (1 h to 90 h, 3 h to 144 h, 6 h after; `stepType` max, step 0 the 0 K placeholder),
`extra=` for an unmapped field, and model levels only on the 3-hourly steps to 144 h, as on the real files.
`test_ifs_feed_raw.py`: 25 tests. Mutants: 9 author mutants, then the 15 survivors of code review
`ifs-feed-raw-code-1` (Fable 5.2 + Sonnet 5.5), re-run after the new tests with 7 more for the fixes: 31 killed, the no-op control passes (the hub record). Equivalent mutants:
`startStep`-`endStep` equals `stepRange` (ecCodes derives both), and "step 0 accepts any `stepRange`" (ecCodes
normalises every range ending at 0 to `'0'`, so no other step-0 range can be encoded). The review's fixes: `unmapped`
by placement, the accumulation check, `.`-names skipped, the attr wording, a generator with no spatially constant
field, and tests pinning each window field alone, heights, attrs, appended values, units of the new fields.

## 0.9.0 (release note)

**The ECMWF dissemination feed and model levels** (plan `ifs-feed-plan-1`, wrf-forecasts hub, reviewed by Fable 5.2 and
Sonnet 5.5). New: `IfsFeedIngest` / `cfdb-ingest ifs-feed`, `cfdb_ingest.hybrid`, `cfdb_ingest.ifs_feed_synthetic`, and a
model-level mode in `cfdb-to-int`. Checked on ECMWF's real test delivery (two cycles, 0-144 h by 3): ingest about 50 s and
1.9 GB per cycle; the export of every lead equals the prototype converter's 33,320 records within storage bounds fixed
beforehand (PRESSURE, PSFC, TT and SPECHUMD identical; HGT within 0.002 m), and six planted defects exceed them.
**Behaviour change for existing users:** `cfdb-to-int` now refuses a dataset in which a variable it exports (e.g.
`air_temperature`) sits on an unrecognised coordinate; before, it fell into the surface group and the files carried no
upper air. The open-data path (`IfsIngest`, and `cfdb-to-int` on pressure levels) is byte-identical to 0.8.1, with one
deliberate exception on every route: **`cfdb-to-int` writes an exact-0.0 `UU`/`VV` as `WIND_ZERO_NUDGE` (1e-6 m/s)**,
because metgrid's 16-point `oned` mishandles pairs of exact zeros (met_em winds jumped by up to 0.64 m/s on the paid
test cycle; packed 0.01 m/s winds make thousands of such cells per step, ECMWF's own packing about 21). The module
tables (`IFS_VARIABLE_MAPPING`, `IFS_SOURCE_UNITS`, ...) are read through properties at call time, so rebinding them
still takes effect as in 0.8.1. `fc.validate_target` / `validate_spatial` take `level_name` (default `'pressure'`).
**Code review `ifs-feed-code-1` (Fable 5.2 + Sonnet 5.5)** changed: unmapped feed messages are skipped before any check
(an extra field, area or stream ECMWF adds can no longer refuse a cycle); NaN winds on model levels are refused; the
seam tolerance is `ifs_feed.seam_tolerance`; and the tests pin the export's values, the 6-hourly lead subset and every
reader guard (the 29 surviving mutants re-run: all killed; one, the seam slack between 1.05 and 2, pinned through `seam_tolerance`).

## 0.8.1 (release note)

**IFS 0.1 deg.** The `IfsIngest` dataset `source` attr names the grid's resolution, read from the GRIB
(`iDirectionIncrementInDegrees`), instead of the literal "0.25 deg"; the attr is set at creation, so a 0.1 deg archive
created with 0.8.0 would carry the wrong one. Nothing else in the reader assumed 0.25 deg. `ifs_synthetic.write_cycle(...,
dlon=5.0)` (and `grid_shape`, `grid_lons_lats(dlon)`, `field_values(..., dlon)`) takes the grid spacing; the default and
every value are unchanged. Test: `test_source_attr_names_the_grid_resolution` (fails with the literal restored).
**SSRD clipped at 0** (`accumulation_to_mean_flux_nonneg`): since 2026-10-20 the open data packs `ssrd` in 10 bits
(16 before, at both 0.25 and 0.1 deg), so a night-time 3 h difference of two packed accumulations dips one quantum
below zero (-3.03 W m-2 on 2026-10-30 12z) and the packed-range guard refused the whole init. `tp` increments were
already clipped; `strd` never comes near 0 and is unchanged. Test: `test_ssrd_packing_dither_below_zero_is_clipped_not_refused`
(fails with the mapping or the clip reverted).

## 0.8.0 (release note)

**New `convert()` options (grid mode, WRF):** `names={key: stored_name}` (store under another name with the
key's cfdb-vars encoding -- one choke point, `H5Ingest._stored_name`, used by every create/existence/nonneg
site); `frame_step_minutes` (epoch-aligned strided axis, e.g. daily 00 UTC; instantaneous fields only);
`valid_time` (one frame stored at a chosen time, for static fields). **`WrfIngest(..., static_path=)`**: a full
wrfout or wrfinput lends COSALPHA/SINALPHA to files that lack them (`_init_rotation` moved up from
`WrfPlevIngest`; grid attrs, XLAT/XLONG and the formula must agree). Instantaneous grid-mode fields get
`cell_methods='time: point'`. `Q2_SH` is `nonneg`. Requires cfdb-vars >= 0.2.8 (`wind_direction` is labelled
`wind_from_direction`; the stored value always was the FROM direction).

**Key provenance (review `cfdb-ingest-080-code-1`):** every variable created now records its mapping key(s) in
`cfdb_ingest_key`; an existing target (grid extend, forecast append) refuses another key into it, or the same key
under a second name. `frame_step_minutes` requires `extend=True`; `valid_time` refuses accumulations and non-times;
a `static_path` of another grid is refused even when the inputs carry COSALPHA.

**Fixes:** an `extend` window whose `end_date` is off the step grid no longer adds a placeholder slot past it
(`_window_slots`); level, soil and region variables get the `extend` strict encoding/chunk check and the
pre-check before the axis is touched (surface ones already had it); soil fields go through the cross-file
rechunker (`soil_3d` block transform) and a contiguous run of levels/layers is written in one assignment, so each
chunk is stored once (was once per input file and layer: 48 writes per chunk for 12 files x 4 layers); `clip_nonneg`
on a height-suffixed name (`mixing_ratio_2m`) was silently skipped -- the floor list is now built from the stored
names. Tests: `test_wrf_options_080.py` (53); 34 re-applied mutants all killed (after review: the 19 originals,
the reviewer's survivors, and one per new guard).

## 0.7.0 (release note)

**New:** `WrfPlevIngest` -- WRF `p_lev_diags` output (`wrfplevels_d0N_*`, stream auxhist23) on a native
`pressure` coordinate (the files' `P_PL`; no interpolation; grid mode only). WRF's `p_lev_missing` (-999)
becomes NaN before any transform -- `geopotential_height` is the one template whose packed range would store
-999 as a real height, so `check_encodable` cannot catch it -- and `convert` returns `masked_cells` per
(variable, level) and warns about a level missing everywhere (a non-descending `press_levels`, or a level
above the model top). U_PL/V_PL are grid-relative in the file, and the stream carries no COSALPHA: they are
rotated with `wrf.grid_rotation`, analytic from TRUELAT1/2, STAND_LON and XLONG, validated for the
tangent-cone Lambert against real COSALPHA (2.7e-7 rad); secant-cone / polar / Mercator need `static_path=`
a wrfout whose COSALPHA must agree to 1e-5 rad. `wrf_synthetic.write_wrfplevels` generates such files (winds
built from the finite-difference grid basis, independent of the formula).

**Fixes (silent before):**
- **Native levels stored in descending order were mislabelled.** `convert`'s native-level shortcut compared
  the *sorted* levels, so a file holding the same set in another order wrote level k into slot k (1000 hPa data
  under the 500 hPa label). Now compared in file order. ERA5 is unaffected (NCAR files are ascending).
- **The multi-source path ignored level selection** (all of `target_levels`): a subset request wrote the first
  native levels under the requested labels (850 hPa slot <- 700 hPa data) -- latent: no multi-source level
  variable existed before `U_PL`/`V_PL`. It now reads the requested span and picks, like the single-source path;
  both pick the levels BEFORE `_post_block_transform`. Every block writer now refuses a block whose level count
  differs from its output indices, and a native-level variable reaching the per-timestep batch path (which does
  neither the selection nor the source hook) is refused.

**Behaviour change:** `WrfIngest` on a projected grid without COSALPHA/SINALPHA (an auxiliary stream, or a
wrfout pruned without them) no longer rotates by the identity: every key whose *active* transform rotates winds
(U10/V10/WIND_DIR10, the 3-D U/V/WIND_DIR, the VIMF_U/V fallback) is withheld with a warning, and a request for
one is refused with the reason (`'U10'` would otherwise have resolved by source name to WIND10, the speed).
Measured on a real auxhist22 file: the old output was grid-relative wind under `eastward_wind`, 13 m/s wrong.
Wind speed, vorticity and native VIMF stay. `wrf_synthetic.write_wrfout` now writes WRF's true rotation for
MAP_PROJ 1-3 (it wrote the identity).

**Guards added by code review `cfdb-ingest-plev-code-1`** (three arms; every defect found was in the TESTS -- 12
surviving mutants, all now killed): `convert(variables=None)` warns again naming the withheld winds; the CLI
`--preset wps` refuses instead of exporting without winds; `WrfPlevIngest` refuses `missing_value=0` (a real value,
and the value of the zero pad rows) and forecast-only kwargs; ERA5's `_block_vimf` refuses a level-selected block
(it broadcast a 2-level block against the full-column `dp` silently). `grid_rotation`'s secant/polar/Mercator
branches are now checked against the finite-difference geometry of WPS-placed grids (<= 8.6e-6 rad), not only
against the circular synthetic companion -- still no real-WRF check, so they still need `static_path`.

**Test counts depend on extras:** the full 585 (0.10.0; 560 in 0.9.0, 485 in 0.8.1) needs `uv sync --extra ifs --extra archive`, about
80 s; without them the IFS and feed tests are skipped at module level and the count is much lower.

## 0.6.0 (release note)

**Behaviour changes (defaults):**
- **WRF CRS on the WPS sphere.** Lambert / polar / Mercator grids use the WPS projection parameters on a
  6 370 000 m sphere (WPS `EARTH_RADIUS_M`), not the WGS84 ellipsoid; the Lambert origin is `MOAD_CEN_LAT`
  (a convention: WPS has no such parameter; it makes every nest of a run share one CRS). `x`/`y` are the
  file's `XLAT`/`XLONG` projected and fitted to the `DX`/`DY` lattice, asserted within `xy_tolerance_m`
  (25 m; healthy 1.6-4.7 m over 114 real files). < 0.6.0 outputs are off by up to 2.5 km (3 km d03) to
  ~8 km (12 km d01): their `x`/`y`/CRS values change, and appending to them (forecast archive or grid
  extend) is refused with a "rebuild" message (`forecast.check_crs`, run before the `x`/`y` comparison).
  Moving nests are refused; missing `XLAT`/`XLONG` falls back to `CEN_LAT`/`CEN_LON` with a warning.
- Every input file's grid header (projection, `DX`/`DY`, dimensions, `BUCKET_MM`, `PREC_ACC_DT`) must match
  the first file's; each file's `SIMULATION_START_DATE` is recorded (`_file_run_starts`).
- `PREC_ACC` negatives are clipped to 0 (transform `sum_nonneg`), as `RAIN`'s increments are.
- **Refused:** values outside a packed variable's storable range, checked in the variable's decoded dtype
  (cfdb stored them as NaN silently; `checks.check_encodable`), and `RAIN`/`RAIN_TR` over a window whose
  frames come from more than one run (the first interval of each later run became 0). A RAIN window
  starting at a run's first frame is not seeded from the previous run (NaN there).
- `RAIN` differences consecutive KEPT frames: where two overlapping input files disagree at a duplicated
  time, the increment after it is taken against the copy that was stored (0.5.1: against the later file's
  copy). Identical for non-overlapping or byte-identical inputs.
- ERA5 multi-source variables (`VIMF_U`/`VIMF_V`) match each source's frames by time, so per-variable file
  lists that sort differently pair correctly; sources covering different times are refused.
- Coordinate VALUES change for Lambert grids: besides the km-scale ellipsoid fix, `y` shifts by the
  `MOAD_CEN_LAT` origin (356 km on the v33 d03, whose `CEN_LAT` is 3.2 degrees south of it).
- Grid `convert` returns a status dict (was `None`).

**Fix:** cross-file write blocks are aligned to the OUTPUT chunk grid (`_TimeMappedSource`, `_time_plan`),
so every output chunk is written once per call; before, a `start_date` dropping leading frames rewrote the
first chunk once per timestep and later chunks twice (values were right; file size and re-uploads were
not). Frames outside the window are no longer read, and each source's own HDF5 chunking is kept, so every
source chunk is decompressed once (measured on 36 real d03 files: 6 720 reads, one per chunk; 322 output
chunks, one write each; 3.0 GB peak per 840-h band).

**New (opt-in, WRF grid mode only; other sources refuse):**
- `extend=True` -- write into / grow an existing dataset in bands (`cfdb_ingest.grid`), in any order, across
  placeholder gaps; frames missing from a window stay unwritten and are listed in `missing_frames`;
  existing variables keep their chunk shape and encoding (checked before anything is written).
- `time_label='start'` -- accumulations labelled by interval start (`frame - PREC_ACC_DT`); lead-0 frames
  dropped per file; `time.attrs['time_label']`, `cell_methods`.
- `squeeze_height=True` -- surface fields as `(time, y, x)`; 3-D `chunk_shape`.
- `wrf_synthetic` writes `PREC_ACC_DT`. Requires cfdb-vars >= 0.2.5 (CF standard names corrected, e.g.
  `precipitation` -> `lwe_thickness_of_precipitation_amount`).
- No CLI flags for the new options yet.

## 0.5.0 (release note)

- **Incremental forecast inits.** `convert(..., leads=)` bakes the FULL `forecast_period` axis into a new
  `grid_forecast` dataset when the creating call holds only part of the run (`--leads 0:144:1`);
  `convert(..., mark_complete=False)` (`--no-mark-complete`) leaves the init unmarked so the next call is a
  back-fill and no `complete_inits`-gated reader sees a partial init as whole. `unmark_init_complete` now
  creates the marker on a dataset that had none (seeded with the inits that hold chunks). The
  `ForecastWriter` buffers the call's lead-span, not the whole axis (98 MB -> 16 MB per live variable for
  a daily file on the 3 km domain) and flushes only contiguous runs of FILLED leads -- a source coarser than
  the axis leaves the gaps absent, never NaN chunks (which `missing_chunks` could not see); spatially partial
  blocks are refused. Result dict gains `'complete'`.
- `forecast.missing_chunks(ds, init)` -- every absent chunk of an init, probed by key presence (no fetch);
  the completeness check for incremental writers and the sweep a remote reader runs after `load()`.
  `forecast.init_index(ds, init)` matches by value.
- **0.10.1** (wrf-forecasts plan `olr-archive-plan-1`): `missing_chunks(ds, init, variables=[...])` checks only the named
  stored variables (a variable added to an archive later has no chunks for older inits; a writer checks what it writes,
  a reader what it reads) and refuses an empty list, a bare string, an unknown name and a variable without an init
  axis. `base.stored_names(mapping, keys)` gives the names `convert` stores (its own grouping and naming);
  `base.has_template(cfdb_name)` says whether cfdb-vars has the template (without one a variable is stored unpacked,
  and a later stack is refused). `WRF_VARIABLE_MAPPING['OLR']` (`olr`, top-of-atmosphere outgoing longwave; needs
  cfdb-vars >= 0.2.11).
- `WRF_VARIABLE_MAPPING['PREC_ACC']` -- `precip` from `PREC_ACC_NC + PREC_ACC_C` (new `sum` transform):
  stateless per-frame increments (namelist `prec_acc_dt` = history interval), the precipitation source for
  file-by-file ingests; innermost domain only. Refused together with `RAIN`.
- `cfdb_ingest.forecast_archive` (extra `archive`) -- the S3 archive protocol lifted from `ifs-download`
  0.1: `open_target`, `refuse_create`, `inits_to_drop`/`apply_retention`, `push_twice`/`push_and_mark`
  (two commits), sidecar, `run_lock`, SIGTERM handler, and `break_locks` (all tickets; `force_lock=True`
  is age-gated to 2 h). `ifs-download` still carries its own copy until its next release.
- `cfdb_ingest.wrf_synthetic` -- a deterministic wrfout generator (`write_wrfout`, `write_run`,
  closed forms in `expected`) with `SIMULATION_START_DATE`, `PREC_ACC_*`, consistent `RAINNC/RAINC`
  (optionally bucketed), for downstream tests.

## 0.4.2 (release note)

- `IfsIngest` pass 1 now **refuses** three things it used to guess at, ahead of IFS Cycle 50r2 (e-suite Q4 2026, operational Q2 2027 -- its GRIB2-migration sample shows the encodings): a mapped source variable whose GRIB `units` differ from `IFS_SOURCE_UNITS` (50r2 carries `sd`/`tp` in kg m-2 under the same shortNames; the m-based transforms would be 1000x off); the same `(shortName, category, level, step)` twice (a field disseminated in two encodings); a mapped source on a level type outside `_CATEGORY` + `_SURFACE_LEVEL_TYPES` (50r2's `snowLayer` with layers 1..N would otherwise collapse to "surface, level 0"). Unmapped gap-filler messages are still ignored. Mixed inits are now detected per message, before the duplicate check.

## 0.4.1 (release note)

- `cfdb_ingest.ifs_synthetic` -- the synthetic IFS GRIB2 cycle generator moved out of `tests/` (which the wheel does not ship) so downstream packages can use it.
- `cfdb-to-int`: a surface quantity stored at several heights (IFS 10 m AND 100 m winds from the extras bundle) exports the WPS one (2 m for T/Td/RH, 10 m for winds) instead of raising on the name collision; two heights with neither the WPS one is still refused.
- **IFS variables now use the cfdb-vars packed templates** (were float32 in 0.4.0): measured against the GRIB's own quantisation the templates lose nothing; 30 % smaller. `cape` and `land_sea_mask` stay float32 (`dtype` override in the mapping); `soil_moisture` is clipped at 0; a block outside a packed template's range raises (`check_packed_range`) instead of being stored as missing. **A 0.4.0 float32 dataset and a 0.4.1 packed one differ in dtype -- create the production archive with 0.4.1.**
- `cfdb_ingest.ifs.required_messages(variables)` -- the `{(category, shortName, invariant)}` set a variable selection needs, resolved exactly as `IfsIngest.convert` resolves it; `ifs-download` derives its byte-range manifest from it so the download and the ingest cannot drift.

## Naming rules that changed in 0.4.0 (release note)

- Surface variables that need a height suffix are stored under the **full** cfdb-vars name (`air_temperature_2m`, not `air_temp_2m`) and carry the template's attrs/dtype; a name that appears at more than one height gets a suffix at every height (`u_wind_10m` / `u_wind_100m` -- previously the last height silently won).
- `relative_humidity` is a **fraction** at 0.001 resolution in every source (WRF already stored a fraction, but the precision-1 template quantised it to 0.1; ERA5 `R` is now divided by 100; cfdb-vars 0.2.4 carries the precision-3 template). The exporter writes percent. cfdb-vars 0.2.4 also lifts the −0.9 m floor on `terrain_height`/`geopotential_height` and adds `wind_gust`.
- ERA5 variables now receive the cfdb-vars templates (packed dtype + CF attrs); before 0.4.0 the full-name mapping entries never matched the short-name templates and every ERA5 variable was generic float32 with no attrs.
- `cfdb-to-int` previously exported no surface field at all (4-D surface variables were skipped) and no 3-D `TT` (short-name tables never matched stored names), and put `SOILHGT` at level 1.0 instead of 200100.

## Named Height Coordinates

Surface variables at specific heights use named coordinates (`height_0m`, `height_2m`, `height_10m`, `height_100m`) so they can coexist with pressure-level variables in a combined dataset:

- Variables at the same height share a coordinate (e.g. VAR_2T and VAR_2D both use `height_2m`)
- When a multi-level vertical coord exists (pressure/height), it gets `axis='Z'`; named height coords get `axis=None`
- When the same cfdb_name exists at both surface and pressure levels (e.g. `air_temperature`), the surface variant is suffixed: `air_temperature_2m`

## Variable Mapping Pattern

Both `WRF_VARIABLE_MAPPING` and `ERA5_VARIABLE_MAPPING` follow the same structure:

```python
'VAR_KEY': {
    'cfdb_name': 'air_temperature',  # cfdb-vars registered name
    'source_vars': ['VAR_2T'],       # source HDF5 dataset names needed
    'transform': None,               # transform method name, or None
    'height': 2.0,                   # float (m), 'levels', or 'soil'
}
```

- `height: <float>` -- surface variable at fixed height, gets `height_{int}m` coordinate
- `height: 'levels'` -- variable on vertical levels (pressure or height), shared multi-value coordinate
- `height: 'soil'` -- soil variable using depth coordinate

An entry may also declare optional `fallback_source_vars` (and an optional `fallback_transform`). When the primary `source_vars` are missing from a file but the fallback sources are present, `_init_variables()` in `base.py` promotes the entry to use the fallback sources/transform. This lets one cfdb output be served either by a native field (emitted directly by newer WRF builds) or computed from 3D fields on older `wrfout` files. Used by WRF `SLP`, `PWAT`, `PWAT_TR`, `VIMF_U`, `VIMF_V`.

Variable metadata (dtype, encoding, CF attributes) comes from the [cfdb-vars](https://github.com/mullenkamp/cfdb-vars) package. Template creation methods (`ds.create.data_var.<cfdb_name>()`) auto-apply the registered metadata. Unregistered names fall back to generic float32.

## Adding a New Source

To add support for a new data source (e.g. GFS, HRRR):

1. Create `cfdb_ingest/new_source.py` with a class inheriting from `H5Ingest`
2. Set class attributes: `file_glob_pattern`, `x_coord_name`/`y_coord_name` (if not x/y)
3. Override `_init_source_metadata()` if the file structure differs from "first file is representative"
4. Override `_init_time()` and `_init_variables()` if the time/variable structure differs
5. Implement abstract methods: `_parse_crs()`, `_parse_time()`, `_parse_spatial_coords()`, `_get_variable_mapping()`, `_read_variable()`
6. Override `_populate_*()` methods if the base class file iteration pattern doesn't fit
7. Add a CLI command in `cli.py`
8. Add any new variables to cfdb-vars
9. Export from `__init__.py`

## CI/CD

Three GitHub Actions workflows in `.github/workflows/`:
- **build.yml** -- lint + test (Python 3.10-3.12) + publish to PyPI on tag push
- **test.yml** -- tests on `dev` branch pushes and PRs to `main`
- **documentation.yml** -- builds and deploys MkDocs to GitHub Pages on push to `main`

# IFS Ingestion

`IfsIngest` reads one **ECMWF IFS open-data forecast cycle** (GRIB2) and appends it to a cfdb
`grid_forecast` dataset. It needs the `ifs` extra:

```bash
pip install 'cfdb-ingest[ifs]'      # eccodes + eccodeslib (bundled libeccodes with CCSDS support)
```

## The source

ECMWF publishes its IFS forecasts as open data (CC-BY-4.0) on AWS (`s3://ecmwf-forecasts`), Google Cloud and
`https://data.ecmwf.int/forecasts`, at 0.25° as one GRIB2 file per forecast step and, since 2026-10-20, at 0.1° as
two (pressure levels, and everything else including soil):

```
YYYYMMDD/HHz/ifs/0p25/oper/YYYYMMDDHH0000-<step>h-oper-fc.grib2          (+ .index)
YYYYMMDD/HHz/ifs/0p1/oper/YYYYMMDDHH0000-<step>h-oper-fc-{pl,sfc}.grib2  (+ .index)
```

The field inventory and encoding are the same at both resolutions; the reader takes the grid from the GRIB.

An `IfsIngest` takes the files of ONE cycle (any split of that cycle's messages -- whole step files,
or byte-range subsets assembled from the `.index`) and refuses files that mix inits.

Encoding facts the reader handles (verified against the production files):

- the grid's first longitude is 180°E, so the array seam sits on the dateline -- longitudes are
  rolled to run 0 → 360 and a bounding box may cross the dateline;
- latitudes scan north → south and are flipped to ascending;
- `grid_ccsds` packing (why `eccodeslib` is required);
- soil layers are `typeOfLevel=soilLayer` with layer **indices** 1..4;
- `sithick` is bitmapped over land (missing → no ice);
- orography (`z` on `surface`) exists only in the 0 h message set (broadcast to every lead);
- the IFS `r` field ranges outside 0-100 % and is not used: RH is diagnosed from `q` and `t`;
- 00/12z cycles are 3-hourly to 144 h then 6-hourly -- pass `max_lead_hours=144`.

## Usage

```bash
cfdb-ingest ifs /data/ifs/2026091300/ nz_ifs.cfdb --preset wps --bbox 142,-54,192,-14 --max-lead-hours 144
```

```python
from cfdb_ingest.ifs import IfsIngest, IFS_WPS_PRESET_KEYS

ingest = IfsIngest('/data/ifs/2026091300/')        # pass 1: index every message's headers
print(ingest.init, ingest.leads, ingest.pressure_levels)
result = ingest.convert('nz_ifs.cfdb', variables=IFS_WPS_PRESET_KEYS,
                        bbox=(142, -54, 192, -14), max_lead_hours=144)
# {'init': '2026-09-13T00:00', 'init_index': 0, 'status': 'new', 'autofilled': 0,
#  'n_leads': 49, 'variables': [...], 'chunk_writes': 106}
```

`variables` accepts mapping keys (`T2`), GRIB shortNames (`2t`) or cfdb names (`air_temp`); see
[IFS Variables](../reference/ifs-variables.md). `target_levels` (Pa) subsets the native levels
without interpolation.

## Appending cycles

The target may be an existing dataset (same bbox / levels) or an open cfdb handle:

```python
from cfdb import open_edataset

with open_edataset(remote_conn, 'nz_ifs.cfdb', flag='w') as ds:
    IfsIngest('/data/ifs/2026091312/').convert(ds, variables=IFS_WPS_PRESET_KEYS,
                                               bbox=(142, -54, 192, -14), max_lead_hours=144)
    ds.push()
    ds.prune()
```

Rules (see [Forecast Datasets](forecast-datasets.md) for the full set):

- a **path** to a remote-backed (S3) file is refused -- pass the `open_edataset` handle, whose
  `push()` / `prune()` the caller owns;
- a missed cycle leaves an auto-filled slot on the init axis (six-hourly step), which a later
  ingest of that cycle fills (`status='backfill'`);
- an init the dataset already holds **complete** is immutable unless `overwrite=True`;
- every (init, variable, level) chunk-row is written exactly once (`chunk_writes` in the result).

Peak memory is one global field plus one chunk-row `(n_lead, ny, nx)`. Size scales with the box:
the 49-lead cycle for `bbox=(142, -54, 192, -14)` -- 201 x 161 points at 0.25 deg, all 14 levels,
the WPS preset plus the extras bundle, 29 variables -- is ~220 MB (packed templates; see
[IFS Variables](../reference/ifs-variables.md) for the encodings and the range guard).

Two things the ingest does **not** check, because it cannot: that every step of the cycle is on
disk, and that every step is complete. `leads` come from the files it is given, so a cycle with one
step file missing ingests as 48 leads and is marked complete. A downloader must therefore pass the
explicit step files (not the directory), compare `IfsIngest(files).leads` with the step set it
expects **before** `convert`, and check `result['n_leads']` after. The message set it has to fetch
comes from the same mapping the ingest uses:

```python
from cfdb_ingest.ifs import required_messages
required_messages(IFS_WPS_PRESET_KEYS)
# {('pl', 't', False), ('pl', 'u', False), ..., ('sfc', 'z', True), ('soil', 'sot', False), ...}
```

`category` is `pl` (every pressure level), `soil` (every layer) or `sfc`; `invariant=True` marks a
source that exists in the 0 h file only.

The ingest refuses, rather than guesses at, three upstream changes (0.4.2): a source variable in
other GRIB `units` than `cfdb_ingest.ifs.IFS_SOURCE_UNITS` lists, the same field/level/step twice,
and a source on a level type it cannot place (`snowLayer` in IFS Cycle 50r2). Each raises a
`ValueError` naming the file and message; the fix is a mapping change, never a silent conversion.

Synthetic cycles for tests come from `cfdb_ingest.ifs_synthetic.write_cycle(out_dir, init, steps,
levels_hpa, dlon=5.0)` -- real GRIB2 with the production quirks (dateline seam, CCSDS packing, `soilLayer`
indices, `sithick` bitmap, 0 h-only orography) and closed-form values for assertions.

## Downstream: WRF forcing

```bash
cfdb-to-int nz_ifs.cfdb --init 2026-09-13T00 -h 3 -p /run/IFS
```

writes `IFS:2026-09-13_00`, `IFS:2026-09-13_03`, ... for `metgrid.exe` -- see [WPS Export](wps-export.md).

## The dissemination feed (`IfsFeedIngest`)

ECMWF's paid dissemination pushes one file per forecast step, plus one `an` file per cycle holding the land-sea mask.
Files are named by one of ECMWF's two templates, both without an extension: `hwh_<feed>_..._<step>h`, or the LEGACY
`A1D<base MMDDHHmm><valid MMDDHHmm>1` (a directory input finds both). `IfsFeedIngest` (`cfdb_ingest/ifs_feed.py`) reads them into the same
`grid_forecast` layout, with model levels instead of pressure levels:

```python
from cfdb_ingest import IfsFeedIngest
from cfdb_ingest.ifs_feed import IFS_FEED_WPS_KEYS

files = an_file + fc_files_0_to_144_every_3h          # one regular lead axis per dataset
IfsFeedIngest(files).convert('nz_paid_0p1_3h.cfdb', variables=IFS_FEED_WPS_KEYS)
```

```bash
cfdb-ingest ifs-feed <cycle dir or files> nz_paid_0p1_3h.cfdb     # default: the WRF-forcing set
```

What it handles, and refuses rather than guesses:

- GRIB1 (`grid_simple`) and GRIB2 (`grid_ccsds`) messages in one file; nothing keys on `stepType`.
- Two areas split at 180 E (GRIB1 spells the east origin -180): both must hold every field, on fixed grids that
  share the 180 column; the copies are compared within 1.05 packing steps and the west one is kept.
- `t`/`q`/`u`/`v` on `hybrid` levels, which must be contiguous and end at the surface; `lnsp` and `z` on hybrid
  level 1; identical hybrid coefficients (`pv`) in every model-level message.
- `stl1-4` / `swvl1-4` on `depthBelowLandLayer`, each at its layer's top depth.
- `lsm` from the `an` file only, broadcast to every lead (per source); every other source must be present at every
  lead, or the cycle is refused before anything is written.
- One init and one run fingerprint (centre, class, stream, expver, generating process) per cycle; scanning
  west-east, north-south.
- Units checked per source, as in `IfsIngest`.

Variables: [IFS feed variables](../reference/ifs-feed-variables.md). Fixtures: `cfdb_ingest.ifs_feed_synthetic`
builds a cycle the way ECMWF builds the real files (both editions, both areas, interleaved messages, real L137
coefficients). After indexing, `unmapped` counts the messages that no feed dataset stores, by placement: a field ECMWF added, a
known name on another level type, or a second field in the `an` file. A directory input skips names containing `.`
(a download cache's `.meta.json` / `.part` siblings).

### Raw single-level datasets (`IfsFeedRawIngest`)

`IfsFeedRawIngest` stores every single-level field of a cycle's `fc` files as delivered: float32 of the decoded value,
ECMWF units, accumulations from step 0, no transform and no mask. It is the lossless home of those messages, so that
the raw files can be deleted; the model-level messages' home is the WRF dataset above. One dataset per cadence, because
`mx2t` / `mn2t` cover the step spacing ("since previous post-processing"):

```python
from cfdb_ingest import IfsFeedRawIngest
from cfdb_ingest.ifs_feed import IFS_FEED_RAW_KEYS

IfsFeedRawIngest(fc_files_0_to_90, window_hours=1).convert('nz_paid_0p1_sfc_1h.cfdb', variables=IFS_FEED_RAW_KEYS)
```

Every `mx2t` / `mn2t` message's `stepRange` must cover exactly `window_hours` (step 0 reads `'0'`), and every
accumulation must be encoded as accumulated from step 0, or the cycle is refused. The WRF dataset stores `z` as terrain
height (`z / g`), so it is the one model-level field not kept bit for bit. Its units table is its own: the WRF reader's is not extended, so a change to a field WRF never reads cannot
refuse the WRF cycle. Variables: [IFS feed raw variables](../reference/ifs-feed-raw-variables.md).

# IFS feed raw variables

The single-level fields of ECMWF's dissemination feed stored AS DELIVERED by `IfsFeedRawIngest`
(`cfdb_ingest/ifs_feed.py::IFS_FEED_RAW_MAPPING`), for the raw datasets of the paid feed: one per cadence (steps 0-90
hourly, 93-144 3-hourly, 150-360 6-hourly). This page is checked against the mapping by `scripts/check_var_docs.py`.

## What "as delivered" means

- **Every value is `float32` of the decoded GRIB value**, in ECMWF's units, with no transform and no mask. The feed
  packs these fields in 8-16 bits. float32 keeps every packed value distinct (no two lattice points collapse, checked on
  3,516 real messages), though a decoded value is not always exactly a float32 (worst relative error 6e-8).
- **Accumulations stay accumulations from step 0** (`tp`, `cp`, `sf`, `e`, `pev`, `ssrd`, `strd`, `ssr`, `str`); a
  message encoded otherwise (an interval, a time span) refuses the cycle.
  Difference two leads for the amount over the interval between them, across datasets if needed: the three cadences
  share one accumulation. `e`, `pev` and `str` are negative by ECMWF's sign convention.
- **`mx2t` / `mn2t` are the max / min over the window ending at each lead**, whose length is the lead spacing (the
  dataset attribute `window_hours`; checked on every message's `stepRange`). In the hourly dataset, lead 0 holds
  ECMWF's placeholder 0 K; the first window ends at lead 1. The check holds within one cycle: appending a cycle of
  another window length to an existing dataset is not compared with its `window_hours` attribute (ifs-feed's fixed
  lead steps keep each dataset to one).
- **`sst` keeps its values over land.** The land-sea mask is not in these datasets: it is `land_sea_mask` in the WRF
  dataset (`ifs-feed-variables.md`).
- **Not kept:** the east copy of the 180 deg column (the two copies agree within one packing step; the west copy, the
  coarser one, is stored), and the GRIB headers (packing parameters, `generatingProcessIdentifier`).
- **The model-level messages' home is the WRF dataset** (`ifs-feed-variables.md`), where `t`, `q`, `u`, `v` and `lnsp`
  are float32 as delivered, but `z` is stored as `terrain_height = z / g`: the packed values are recoverable, but
  `float32(height * g)` differs from `float32(z)` by one ulp in about 10 % of cells.
- **`unmapped`** counts the messages that no dataset stores, by where they would be stored, not by name: a new field, a
  known name on another level type, or a second field in the `an` file.
- Each variable's attrs carry ECMWF's `ecmwf_short_name`, `ecmwf_param_id`, `units` and `long_name`. The names lie
  outside cfdb-vars on purpose: their templates mean other units (for example `precipitation` is mm per lead).

## Variables

| Key | cfdb name | Height | ECMWF short name | paramId | Units | Kind |
|---|---|---|---|---|---|---|
| `IFS_2T` | `ifs_2t` | 2 m | 2t | 167 | K | instantaneous |
| `IFS_2D` | `ifs_2d` | 2 m | 2d | 168 | K | instantaneous |
| `IFS_MX2T` | `ifs_mx2t` | 2 m | mx2t | 201 | K | max over the window |
| `IFS_MN2T` | `ifs_mn2t` | 2 m | mn2t | 202 | K | min over the window |
| `IFS_10U` | `ifs_10u` | 10 m | 10u | 165 | m s**-1 | instantaneous |
| `IFS_10V` | `ifs_10v` | 10 m | 10v | 166 | m s**-1 | instantaneous |
| `IFS_100U` | `ifs_100u` | 100 m | 100u | 228246 | m s**-1 | instantaneous |
| `IFS_100V` | `ifs_100v` | 100 m | 100v | 228247 | m s**-1 | instantaneous |
| `IFS_MSL` | `ifs_msl` | 0 m | msl | 151 | Pa | instantaneous |
| `IFS_SP` | `ifs_sp` | 0 m | sp | 134 | Pa | instantaneous |
| `IFS_SKT` | `ifs_skt` | 0 m | skt | 235 | K | instantaneous |
| `IFS_SST` | `ifs_sst` | 0 m | sst | 34 | K | instantaneous |
| `IFS_CI` | `ifs_ci` | 0 m | ci | 31 | (0 - 1) | instantaneous |
| `IFS_SD` | `ifs_sd` | 0 m | sd | 141 | m of water equivalent | instantaneous |
| `IFS_RSN` | `ifs_rsn` | 0 m | rsn | 33 | kg m**-3 | instantaneous |
| `IFS_TCC` | `ifs_tcc` | 0 m | tcc | 164 | (0 - 1) | instantaneous |
| `IFS_TCWV` | `ifs_tcwv` | 0 m | tcwv | 137 | kg m**-2 | instantaneous |
| `IFS_MUCAPE` | `ifs_mucape` | 0 m | mucape | 228235 | J kg**-1 | instantaneous |
| `IFS_TP` | `ifs_tp` | 0 m | tp | 228 | m | accumulated from step 0 |
| `IFS_CP` | `ifs_cp` | 0 m | cp | 143 | m | accumulated from step 0 |
| `IFS_SF` | `ifs_sf` | 0 m | sf | 144 | m of water equivalent | accumulated from step 0 |
| `IFS_E` | `ifs_e` | 0 m | e | 182 | m of water equivalent | accumulated from step 0 |
| `IFS_PEV` | `ifs_pev` | 0 m | pev | 228251 | m | accumulated from step 0 |
| `IFS_SSRD` | `ifs_ssrd` | 0 m | ssrd | 169 | J m**-2 | accumulated from step 0 |
| `IFS_STRD` | `ifs_strd` | 0 m | strd | 175 | J m**-2 | accumulated from step 0 |
| `IFS_SSR` | `ifs_ssr` | 0 m | ssr | 176 | J m**-2 | accumulated from step 0 |
| `IFS_STR` | `ifs_str` | 0 m | str | 177 | J m**-2 | accumulated from step 0 |
| `IFS_STL` | `ifs_stl` | soil (4 layers) | stl1-4 | 139, 170, 183, 236 | K | instantaneous |
| `IFS_SWVL` | `ifs_swvl` | soil (4 layers) | swvl1-4 | 39, 40, 41, 42 | m**3 m**-3 | instantaneous |

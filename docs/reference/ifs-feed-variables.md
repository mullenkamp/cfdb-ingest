# IFS feed variables

Fields of ECMWF's dissemination feed (the files ECMWF pushes per forecast step) mapped to cfdb-vars names by
`IfsFeedIngest` (`cfdb_ingest/ifs_feed.py::IFS_FEED_VARIABLE_MAPPING`). This is the WRF-forcing set of the 3-hourly
dataset (steps 0-144). This page is checked against the mapping by `scripts/check_var_docs.py`.

## What differs from the open data (`ifs-variables.md`)

- **Model levels, not pressure levels.** `t`, `q`, `u` and `v` are stored on `model_level` (the IFS full-level
  number, int16, e.g. 44..137), with the half-level hybrid coefficients in the coordinate's attrs
  (`hybrid_a_half`, `hybrid_b_half`, 138 values each, from the GRIB `pv` array; CF
  `atmosphere_hybrid_sigma_pressure_coordinate`). Pressure on full level `k` is the mean of the half levels
  `k - 1` and `k`, each `a + b * exp(log_surface_pressure)`. Height, pressure and relative humidity on model levels
  are not stored: the WPS export computes them (`cfdb_ingest/hybrid.py`).
- **`log_surface_pressure`** is ECMWF's `lnsp`. Use `exp(lnsp)` for model-level pressure, never the stored
  `surface_pressure` (`sp`): the two differ by up to about 1.2 kPa over land.
- **Real SST and sea-ice fraction** (`sst`, `ci`) instead of skin temperature over water and a thickness flag.
- **Classic soil parameters** `stl1-4` / `swvl1-4`, stored on the same `depth` coordinate as the open data's `sot` /
  `vsw`.
- **Precision.** The feed is packed in 12-16 bits, finer than several cfdb-vars templates. `air_temperature` and
  `specific_humidity` on model levels, every wind, `terrain_height`, `log_surface_pressure` and `land_sea_mask` are
  stored as float32 (exactly). The rest use the templates, whose steps (0.01 K, 0.1 Pa, ...) are below anything WRF
  resolves. Winds are float32 because a 0.01 m/s template turns every |u| < 0.005 into an exact 0.0, and metgrid's
  16-point interpolation tests neighbour products against zero as missing-data markers: around pairs of such cells it
  jumps by up to 0.64 m/s (measured on ECMWF's test cycle).

## Variables

| Key | cfdb name | Height | Source vars | Transform |
|---|---|---|---|---|
| `T` | `air_temp` | model levels | t | direct (float32) |
| `U` | `u_wind` | model levels | u | direct (float32) |
| `V` | `v_wind` | model levels | v | direct (float32) |
| `Q` | `specific_humidity` | model levels | q | direct (float32) |
| `LNSP` | `log_surface_pressure` | 0 m | lnsp | direct (float32) |
| `T2` | `air_temp` | 2 m | 2t | direct |
| `TD2` | `dew_temp` | 2 m | 2d | direct |
| `RH2` | `relative_humidity` | 2 m | 2t, 2d | rh from t td |
| `U10` | `u_wind` | 10 m | 10u | direct (float32) |
| `V10` | `v_wind` | 10 m | 10v | direct (float32) |
| `U100` | `u_wind` | 100 m | 100u | direct (float32) |
| `V100` | `v_wind` | 100 m | 100v | direct (float32) |
| `MSL` | `mslp` | 0 m | msl | direct |
| `SP` | `surface_pressure` | 0 m | sp | direct |
| `SKT` | `skin_temp` | 0 m | skt | direct |
| `SD` | `snow_water_equiv` | 0 m | sd | m to kg m-2 |
| `SNOWH` | `snow_depth` | 0 m | sd, rsn | snow physical depth |
| `RSN` | `snow_density` | 0 m | rsn | direct |
| `TP` | `precip` | 0 m | tp | accumulation increment, m to mm (lead 0 missing) |
| `SSRD` | `shortwave_radiation` | 0 m | ssrd | accumulation to mean flux, >= 0 (lead 0 missing) |
| `STRD` | `longwave_radiation` | 0 m | strd | accumulation to mean flux (lead 0 missing) |
| `TCWV` | `pwat` | 0 m | tcwv | direct |
| `CAPE` | `cape` | 0 m | mucape | direct (float32) |
| `SST` | `sea_surface_temp` | 0 m | sst, lsm | sst where the land fraction is below 0.1 |
| `LSM` | `land_sea_mask` | 0 m | lsm (the `an` file, every lead) | direct (float32) |
| `SEAICE` | `sea_ice` | 0 m | ci | clipped to 0-1 |
| `Z_SFC` | `terrain_height` | 0 m | z (hybrid level 1, every step) | geopotential to height (float32) |
| `STL` | `soil_layer_temp` | soil | stl1-4 | direct |
| `SWVL` | `soil_moisture` | soil | swvl1-4 | clipped at 0 |

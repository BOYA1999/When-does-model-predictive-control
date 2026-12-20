# Rolling dispatch on radial distribution feeders

Run `run.py` from this directory. The code operates on local files. Only `demo` supplies its own inputs. Other commands require separate inputs or prior runs. The labels R2 through R5 identify calculation stages retained in the R8 release.

## Environment and quick check

The tested interpreter is 64-bit CPython 3.12.0. The requirements pin direct numerical dependencies and time-zone data. Use a virtual environment outside this directory. For example, in Windows PowerShell run

```powershell
py -3.12 -m venv ../dispatch-env
../dispatch-env/Scripts/python.exe -m pip install -r requirements.txt
../dispatch-env/Scripts/python.exe -B run.py demo
```

For an existing environment use `python -B run.py demo`. In the commands below, `python` denotes the interpreter with the requirements installed. Keep assertions enabled. Use `python -B run.py --help` or `python -B run.py core --help` to inspect options.

The demo creates temporary synthetic load, solar and feeder inputs. It checks one held-out day on two artificial radial networks, three admission rules and four control policies. Expect one `PASS` line for each size, with 12 schedules and 96 independent AC checks per line. This is a software test. It cannot establish annual performance.

For every disk-backed run give `--out` a **new path outside the code and input directories**. The runner stages modules and selected input files there, writes calculations under `results` and refuses to reuse the directory. Keep raw data, staged copies, results and environments private and outside the repository. Use trusted files only. No command downloads data.

The default is four workers for parallel stages. Use `--workers 1` for a lower memory footprint. Annual control and request sweeps preserve the original solver batches independently of the process count. Solver versions, hardware and execution order can still affect rounding. Compare records by case keys, with separate checks for numerical differences and decision changes. Some modules assert cohort sizes for the specified source versions. Use `demo` to test the software with generated inputs.

## Annual inputs

Two local building directories and two local feeder cases are needed to run `prepare`. The folder names below are placeholders.

- Use the [CityLearn dataset tree](https://github.com/citylearn-project/CityLearn/tree/599a970669daf77f8409ce970aca79e9f03d9047/data/datasets) at revision `599a970669daf77f8409ce970aca79e9f03d9047`. Use `citylearn_challenge_2022_phase_all_plus_evs` for C22 (17 buildings) and `citylearn_challenge_2020_climate_zone_1` for C20 (9 buildings).
- Each directory must contain `Building_1.csv` through the final building number. Each file needs 8,760 ordered hourly rows with `hour`, `non_shiftable_load` and `solar_generation`. C22 uses hours 0–23 and C20 uses 1–24. Preserve the original scales.
- Use the [MATPOWER data directory](https://github.com/MATPOWER/matpower/tree/master/data) for `case33bw.m` and `case69.m`. The converter reads the numeric bus and branch matrices before unit conversion. It does not execute MATLAB. Supply rows ordered by bus and receiving bus with a single in-service radial parent per non-root bus. Check versions if your copy uses different units or row order. The MATPOWER link tracks upstream changes.

```powershell
python -B run.py prepare --city22 ../raw/C22 --city20 ../raw/C20 --case33 ../raw/case33bw.m --case69 ../raw/case69.m --out ../runs/prepared
```

You can skip preparation if `--inputs` already points to a directory with the following four files.

- `profiles20.csv` and `profiles22.csv` contain 8,760 rows and headers `L1` through `Ln` followed by `G1` through `Gn` in building order, with no index column.
- `network33.txt` and `network69.txt` are comma-delimited without headers. The first N rows contain bus number, type, kW and kvar. The remaining N−1 rows contain sending bus, receiving bus, R and X in ohms. Both use 12.66 kV and 1 MVA bases.

## Main calculations

```powershell
python -B run.py core --inputs ../runs/prepared/input --out ../runs/main --workers 4 --ecos
python -B run.py sweep --inputs ../runs/prepared/input --out ../runs/sweep --workers 4
python -B run.py compare --results ../runs/main/results --sweep ../runs/sweep/results --out ../runs/gap
```

1. `core` fits admission plans, dispatches fixed and rolling policies, independently checks power flow and energy balance, then calculates paired statistics and diagnostics. Omit `--ecos` to skip the second-solver comparison. Inspect `r5_plans.csv`, `r5_outcomes.csv`, `r5_summary.csv` and `r5_pairs.csv`. Review warnings, fallback counts and threshold checks in the log. An infeasible or unsuccessful service request is a modeled outcome.
2. `sweep` builds annual forecasts, fixed commitments and control variants, then tests requests from 50 to 1,000 kW in 50 kW steps. Inspect `bid_outcomes.csv` and `bid_summary.csv`.
3. `compare` uses `r5_plans.csv` and `r5_outcomes.csv` from the first run and `bid_outcomes.csv` from the second. It prints strict 500 kW comparisons against feedback-free schedules and two information benchmarks. Paired intervals use 10,000 draws of seven-day blocks. Save console output outside this directory if needed.

For a separate equipment and deadline analysis, run

```powershell
python -B run.py base --inputs ../runs/prepared/input --out ../runs/equipment --workers 4
```

## Recheck prior runs

```powershell
python -B run.py replay --inputs ../runs/prepared/input --results ../runs/main/results --out ../runs/recheck
python -B run.py summary --counts ../counts
```

`replay` checks stored decisions without fitting new plans. It needs the same four input files and matching `r5_plans.csv`, `r5_plans.npz`, `r5_recourse.npz`, `r5_controls.npz` and `r5_outcomes.csv`.

`summary` is an independent shortcut for precomputed counts. Supply an unpacked directory with `main_counts.csv`, `meter12_counts.csv`, `cap_transitions.csv`, `meter12_error.csv`, `sweep.csv` and their original `SHA256SUMS.txt`. These optional files are separate from the outputs of `core`. This command checks file hashes and recomputes statistics without solving dispatch.

## Additional demand and solar inputs

With raw data, both commands below read only the two prepared feeder files from `--inputs`.

```powershell
python -B run.py external --inputs ../runs/prepared/input --zone3 ../raw/C20Z3 --household ../raw/household_power_consumption.txt --out ../runs/external
python -B run.py meters --inputs ../runs/prepared/input --meter ../raw/ausgrid.csv --out ../runs/meters
```

- `external` needs the nine `citylearn_challenge_2020_climate_zone_3` building files from the same revision and the [UCI household demand series](https://doi.org/10.24432/C58K54). Supply the original semicolon-delimited minute file with `Date`, `Time` and `Global_active_power` for 2008. The converter removes leap day, computes hourly means and pairs the common load with the first zone 3 solar profile.
- `meters` needs authorized local access to Ausgrid *Solar home electricity data*, July 2012 to June 2013, version 2. Preserve the leading description row, daily headers, half-hour channels and quality flags. The converter selects 12 complete pairs in customer order and computes the 10-pair sensitivity. Treat derived profiles as restricted local data.

If the hourly profiles have already been prepared, place the authorized files alongside the two network files outside the repository. The external scenarios require `profiles51.csv` (nine pairs) and `profiles52.csv` (four pairs sharing one load shape). The meter scenarios require `profiles53.csv` (12 pairs). The code recalculates `profiles54.csv`. Use the same ordered L and G columns as for the annual profiles.

```powershell
python -B run.py external --inputs ../private/inputs --prepared --out ../runs/external-prepared
python -B run.py meters --inputs ../private/inputs --prepared --out ../runs/meters-prepared
```

## Three-phase network and vehicle sessions

```powershell
python -B run.py network --inputs ../data/ieee13 --out ../runs/network
python -B run.py vehicles --inputs ../runs/prepared/input --ieee ../data/ieee13 --acn ../acn/cal ../acn/jpl1 ../acn/jpl2 --out ../runs/vehicles
```

`network` requires only `ieee13_network.json` and `ieee13_reference.json` in the supplied directory. See [INPUTS_13.md](INPUTS_13.md) for the schema. `vehicles` additionally needs the four annual inputs and three authorized [ACN-Data](https://ev.caltech.edu/dataset) page directories in this order, with UTC start inclusive and end exclusive.

1. Caltech from `2018-09-01T07:00Z` to `2018-10-01T07:00Z`.
2. JPL from `2018-09-06T07:00Z` to `2018-11-05T08:00Z`.
3. JPL from `2018-11-05T08:00Z` to `2018-12-05T08:00Z`.

Each directory needs a local `download_manifest.json` with a `pages` array. Each page entry has a relative `file`, integer `items` count and lowercase `sha256` of the page bytes. Each page contains an `_items` array. The loader uses `_id` for uniqueness, `spaceID` for grouping, `connectionTime` and `disconnectTime` in `%a, %d %b %Y %H:%M:%S GMT` format, and `kWhDelivered`. Keep identifiers and raw pages local. Do not put access credentials in any file. Aggregate charging profiles alone cannot recover individual connection windows.

Use each source under its own access and redistribution terms. The scripts include no source datasets, stored controls or benchmark files.

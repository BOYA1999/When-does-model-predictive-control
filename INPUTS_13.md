# Local IEEE 13-node inputs

Supply both UTF-8 JSON files in one external directory. The input directory is passed to `network --inputs` or `vehicles --ieee`. Use the [IEEE distribution test feeder specification](https://doi.org/10.1109/PESW.2001.916993) and the matching legacy line matrices and solved case. Reference quantities must come from the external solution. Do not fill them with the output of this solver.

## ieee13_network.json

The top-level object requires all of the following fields. Keep each bus identifier numeric inside arrays. Use strings for JSON object keys. Conductor order must be consistent across phases, matrices and reference values.

- `kv_ll` is the nominal primary line-to-line voltage in kV.
- `sites` lists four distinct three-phase buses in the resource order. For this configuration use 632, 633, 671 and 675, in that order.
- `ref_taps` contains the three post-regulator phase magnitudes in per unit, in ABC order. Use the reference solution at full demand. The separate operating scenario uses `TAPS` from `src/ieee13.py`.
- `codes` maps each decimal configuration number to `[phases, R, X, B]`. Omit missing phases from the phase string. Use the upper triangle in row order for each symmetric matrix, e.g. AA, AB, AC, BB, BC, CC for a three-phase line. R and X are ohms per mile. B is total shunt susceptance in microsiemens per mile. Use the historical configuration 606.
- `branches` is a topologically ordered list of `[from, to, length_ft, code]`. The single first branch starts at `"slack"` and has all three phases. Use integer line codes and `"xfm"` for the transformer. Collapse the closed 671–692 switch and attach downstream elements to 671. Use each receiving bus exactly once.
- `distributed_bus` is the receiving bus of the distributed-load segment, 671. Reserve bus numbers from 1000 upward for the solver. It divides the 632–671 load into ten parts at the section centers.
- `xfm` is `[series_r_pu, series_x_pu, rating_MVA]` on the transformer base. Refer secondary quantities to the primary.
- `shunts` contains `[bus, phases, rated_MVAr_per_phase]` entries for capacitors. Enter positive injection magnitudes.
- `loads` contains `[bus, connection, kW, kvar, exponent]`. Use one phase letter for a wye load or two letters for a delta leg. Enter each phase or leg separately. Exponents 0, 1 and 2 select constant power, constant current magnitude and constant impedance.
- `distributed` contains `[phase, total_kW, total_kvar]` for each phase over the whole distributed segment. Do not repeat this demand in `loads`.

## ieee13_reference.json

Use the reference regulator settings, full background demand and zero site power. Supply the following fields.

- `voltages` maps bus labels to `[phases, magnitudes_pu, angles_deg]`. The last two fields are arrays in the given phase order. The source phase angles follow 0, −120 and +120 degrees.
- `voltage_alias` maps a collapsed label to the retained numeric bus, e.g. `{"692": 671}`.
- `currents` maps receiving bus labels to `[phases, sending_end_amperes]`. For the distributed segment use the current upstream of its first subsection.
- `series_loss_kw` is the total series loss in kW excluding substation and regulator losses.

For source conventions, see the [line matrix transcription](https://theses.gla.ac.uk/83008/) and the [reference voltage and current comparison](https://resolver.tudelft.nl/uuid:0d750fa1-b349-4459-8ba7-5f2a3bbf0c87). See `src/check_ieee13.py` for numerical tolerances and the separate rectangular Newton check. Keep both JSON files outside the repository.

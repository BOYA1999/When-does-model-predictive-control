"""Build hourly inputs from local CityLearn files and radial cases from MATPOWER."""
import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd


def network(file, n):
    """Extract native input units before MATLAB's per-unit conversion code."""
    lines = Path(file).read_text(encoding='utf-8-sig').splitlines()
    rows = []
    for field in ('bus', 'branch'):
        pattern = re.compile(r'^\s*mpc\.' + field + r'\s*=\s*\[')
        start = next((k for k, line in enumerate(lines) if pattern.match(line)), None)
        if start is None:
            raise ValueError(f'Missing MATPOWER {field} matrix')
        for line in lines[start + 1:]:
            line = line.split('%')[0].strip()
            if line.startswith(']'):
                break
            cols = line.rstrip(';').split()
            if cols and (field == 'bus' or float(cols[10]) == 1):
                rows.append(cols[:4])
        if field == 'bus' and len(rows) != n:
            raise ValueError('Incorrect bus count')
    v = np.asarray(rows, dtype=float)
    if v.shape != (2*n-1, 4) or not np.isfinite(v).all():
        raise ValueError('Expected finite bus and in-service radial branch rows')
    if (not np.array_equal(v[:n, 0], np.arange(1, n+1)) or
            not np.array_equal(v[n:, 1], np.arange(2, n+1)) or
            np.any(v[n:, 0] < 1) or np.any(v[n:, 0] >= v[n:, 1])):
        raise ValueError('Bus order or radial branch order does not match the solver')
    return '\n'.join(','.join(row) for row in rows)


def profiles(root, system):
    count = {22: 17, 20: 9, 51: 9}[system]
    hours = (np.arange(8760) + (system != 22)) % 24
    loads, solar = {}, {}
    for i in range(1, count+1):
        a = pd.read_csv(Path(root) / f'Building_{i}.csv',
                        usecols=['hour', 'non_shiftable_load', 'solar_generation'])
        if len(a) != 8760 or not np.array_equal(a.hour.to_numpy() % 24, hours):
            raise ValueError('Unexpected hour index in building input')
        loads[f'L{i}'] = a.non_shiftable_load.to_numpy()
        solar[f'G{i}'] = a.solar_generation.to_numpy()
    df = pd.DataFrame({**loads, **solar})
    raw = df.to_numpy(dtype=float)
    if not np.isfinite(raw).all() or (raw < 0).any() or not raw[:, count:].any():
        raise ValueError('Check profile values and solar input')
    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['buildings22', 'buildings20', 'case33', 'case69']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    out = Path('input')
    out.mkdir(exist_ok=True)
    for root, scenario in [(args.buildings22, 22), (args.buildings20, 20)]:
        profiles(root, scenario).to_csv(out / f'profiles{scenario}.csv',
                                       index=False, lineterminator='\n')
    for case, n in [(args.case33, 33), (args.case69, 69)]:
        (out / f'network{n}.txt').write_text(network(case, n)+'\n', encoding='utf8',
                                             newline='\n')

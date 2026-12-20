"""Prepare the additional climate and shared-demand scenarios from local source files."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from prepare import profiles

ROOT = Path('input')


def zone3(folder):
    return profiles(folder, 51)


def household(f, z):
    # UCI Individual Household Electric Power Consumption, DOI 10.24432/C58K54.
    d = pd.read_csv(Path(f), sep=';', usecols=['Date','Time','Global_active_power'],
                    na_values='?')
    d = d.loc[d.Date.str.endswith('/2008')].copy()
    d.index = pd.to_datetime(d.Date+' '+d.Time, format='%d/%m/%Y %H:%M:%S')
    if not d.index.equals(pd.date_range('2008-01-01','2008-12-31 23:59',freq='min')):
        raise ValueError('A complete 2008 minute index is required')
    d = d.loc[~((d.index.month == 2) & (d.index.day == 29))]
    h = d.Global_active_power.groupby(d.index.floor('h')).mean()
    if len(h) != 8760 or not np.isfinite(h).all() or h.min() < 0:
        raise ValueError('Expected at least one usable reading per retained hour')
    return pd.DataFrame({**{f'L{i}': h.to_numpy() for i in range(1,5)},
                         **{f'G{i}': z.G1.to_numpy() for i in range(1,5)}})


def validate(folder):
    data = {}
    for key, size in [(51,9),(52,4)]:
        df = pd.read_csv(Path(folder)/f'profiles{key}.csv')
        expected = [f'{s}{i}' for s in 'LG' for i in range(1, size+1)]
        if (list(df) != expected or len(df) != 8760 or
                not np.isfinite(df.to_numpy()).all() or df.min().min() < 0):
            raise ValueError('Invalid profile dimensions or values')
        data[key] = df
    if not np.array_equal(data[51].G1, data[52].G1):
        raise ValueError('Missing shared solar input')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zone3', type=Path)
    parser.add_argument('--household', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT)
    args = parser.parse_args()
    if args.zone3 or args.household:
        if not (args.zone3 and args.household):
            parser.error('Supply both inputs for regeneration')
        args.output.mkdir(parents=True, exist_ok=True)
        zone = zone3(args.zone3)
        home = household(args.household, zone)
        for key, frame in [(51,zone),(52,home)]:
            frame.to_csv(args.output / f'profiles{key}.csv', index=False, lineterminator='\n')
    validate(args.output)

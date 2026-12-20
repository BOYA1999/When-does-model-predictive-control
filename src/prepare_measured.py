"""Extract twelve complete annual load and generation pairs from an authorized local CSV."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path('input')
DAYS = pd.date_range('2012-07-01','2013-06-30',freq='D')
HALF_HOURS = [f'{i//2%24}:{i%2*30:02d}' for i in range(1,49)]


def rebuild(file):
    # Avoid loading location fields. Preserve the empty actual-reading quality flag.
    keys = ['Customer','Generator Capacity','Consumption Category','date','Row Quality']
    df = pd.read_csv(Path(file), skiprows=1, keep_default_na=False,
                     usecols=keys+HALF_HOURS, encoding='latin1')
    df['date'] = pd.to_datetime(df.date, format='%d/%m/%Y', errors='coerce')
    df['Customer'] = pd.to_numeric(df.Customer, errors='coerce')
    df['Generator Capacity'] = pd.to_numeric(df['Generator Capacity'], errors='coerce')
    loads, pv = {}, {}
    for _, frame in df.groupby('Customer',sort=True):
        channels = set(frame['Consumption Category'])
        capacity = frame['Generator Capacity'].unique()
        if (channels not in ({'GC','GG'},{'GC','GG','CL'}) or len(capacity) != 1
                or not 0 < capacity[0] < np.inf or frame['Row Quality'].ne('').any()):
            continue
        daily = {}
        for channel, group in frame.groupby('Consumption Category'):
            group = group.set_index('date').sort_index()
            half = group[HALF_HOURS].apply(pd.to_numeric, errors='coerce').to_numpy()
            if not (group.index.equals(DAYS) and np.isfinite(half).all() and (half>=0).all()):
                break
            hourly = half.reshape(8760,2).sum(axis=1)
            assert np.isclose(half.sum(),hourly.sum())
            daily[channel] = hourly
        else:
            n = len(loads)+1
            loads[f'L{n}'] = daily['GC'] + daily.get('CL',0)
            pv[f'G{n}'] = daily['GG'] * 1000 / capacity[0]
            if n == 12:
                break
    if len(loads) != 12:
        raise ValueError('Not enough eligible annual meter pairs')
    return pd.DataFrame({**loads,**pv}).to_csv(
        index=False, float_format='%.9f', lineterminator='\n').encode('ascii')


def validate(data):
    import io
    df = pd.read_csv(io.BytesIO(data))
    cols = [f'{s}{i}' for s in 'LG' for i in range(1,13)]
    if (list(df) != cols or len(df)!=8760 or not np.isfinite(df.to_numpy()).all()
            or df.min().min()<0 or df.iloc[:28*24].max().min()<=0):
        raise ValueError('Unexpected measured profiles')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, nargs='?')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    target = args.out or ROOT/'profiles53.csv'
    if not args.source and args.out:
        parser.error('--out requires the input CSV')
    raw = rebuild(args.source) if args.source else target.read_bytes()
    validate(raw)
    if args.source:
        target.parent.mkdir(exist_ok=True,parents=True)
        target.write_bytes(raw)

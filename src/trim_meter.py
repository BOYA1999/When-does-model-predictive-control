"""Drop the pair with the most all-zero load days and the pair with the most all-zero PV days."""
from pathlib import Path
import csv
import numpy as np


def main():
    root = Path('input')
    src = root/'profiles53.csv'
    data = np.loadtxt(src, delimiter=',', skiprows=1)
    if data.shape != (8760,24) or not np.isfinite(data).all() or data.min() < 0:
        raise ValueError('Expected twelve complete load and generation pairs')
    blank = (data.reshape(365,24,2,12).sum(axis=1) == 0).sum(axis=0)
    omit = set()
    for counts in blank:
        if counts.max() == 0 or (counts == counts.max()).sum() != 1:
            raise ValueError('Expected a unique largest zero-day count for each channel')
        omit.add(int(counts.argmax()))
    if len(omit) != 2:
        raise ValueError('Expected two distinct profiles to exclude')
    keep = [k for k in range(24) if k % 12 not in omit]
    with src.open('r',newline='') as f, (root/'profiles54.csv').open('w',newline='') as g:
        rows = csv.reader(f)
        assert next(rows) == [f'{s}{i}' for s in 'LG' for i in range(1,13)]
        writer = csv.writer(g,lineterminator='\n')
        writer.writerow([f'{s}{i}' for s in 'LG' for i in range(1,11)])
        for row in rows:
            writer.writerow([row[k] for k in keep])


if __name__ == '__main__':
    main()

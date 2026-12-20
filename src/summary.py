"""Reproduce main numerical comparisons from counts across the simulated feeders."""
from pathlib import Path
import argparse
import csv
import hashlib
import numpy as np

def check(folder):
    expected = {"main_counts.csv", "meter12_counts.csv", "sweep.csv", "meter12_error.csv", "cap_transitions.csv"}
    checked = set()
    for line in (folder / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines():
        digest, name = line.split("  ", 1)
        if name not in expected: continue
        checked.add(name)
        p = (folder / name).resolve()
        if folder.resolve() not in p.parents or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise RuntimeError("File outside the directory or altered: " + name)

    if checked != expected:
        raise ValueError("Incomplete summary manifest")

def read(folder, file):
    with (folder / (file + ".csv")).open(encoding="utf8", newline="") as h:
        return list(csv.DictReader(h))

def annual(rows, bid):
    selection = [x for x in rows if int(x["bid_kW"]) == bid]
    fields = list(selection[0])[3:]
    total = np.zeros(len(fields))
    draws = np.zeros((10000,len(fields)))
    for source in sorted(set(x["cohort"] for x in selection)):
        sub = sorted((x for x in selection if x["cohort"]==source),key=lambda x:int(x["position"]))
        assert [int(x["position"]) for x in sub] == list(range(1,310))
        values = np.array([[int(x[k]) for k in fields] for x in sub])
        assert (values>=0).all() and (values<=2).all()
        assert (values<=values[:,0:1]).all()
        total += values.sum(0)
        starts = np.random.default_rng(310700+int(source)).integers(0,303,(10000,45))
        # Pair all policies and both feeders by sharing date weights.
        # The last of 45 non-wrapping seven-day blocks contributes only one day.
        for left in range(0,10000,250):
            sample = (starts[left:left+250,:,None]+np.arange(7)).reshape(250,-1)[:,:309]
            draws[left:left+250] += values[sample].sum(1)
    return dict(zip(fields,total)),dict(zip(fields,draws.T))

def contrast(summary, draws, ref, test, unit, denominator="N"):
    def ratio(t):
        bottom = t["N"] if denominator=="N" else t[denominator]-t[ref]
        assert np.all(bottom>0)
        return unit*(t[test]-t[ref])/bottom
    point = ratio(summary)
    lo,hi = np.quantile(ratio(draws),[.025,.975])
    label = "credit (kW)" if denominator=="N" else denominator+" gap closed (%)"
    print(f"  {test} vs {ref}, {label} = {point:.2f} [{lo:.2f}, {hi:.2f}]")
    return np.array([point,lo,hi])

def run(data):
    check(data)
    main = read(data, "main_counts")
    homes = read(data, "meter12_counts")
    sweep = read(data, "sweep")
    assert [int(x["requested_kW"]) for x in sweep] == list(range(50,1001,50))
    print("All calendar cases, strict peak rule. Pointwise 95% block intervals.")
    for label,t in [("Main",main),("12 homes",homes)]:
        for bid in (300,500):
            v,d = annual(t,bid)
            print(f"\n{label}, {bid} kW, {int(v['N'])} eligible feeder-days")
            for c in ("U","Q","S"):
                cols = [(k,int(v[k])) for k in v if len(k)==2 and k.startswith(c)]
                print(f"  {c} admitted {int(v['in_'+c])}, successes " + ", ".join(f"{k} {m}" for k,m in cols))
            assert v["UM"] == v["UM_shared"] + v["UM_forgone"]
            assert v["UM"]-v["US"] == v["UM_rescued"]-v["UM_lost"]
            print("  SH vs UM successes, shared {:+d}, foregone {:d}, net {:+d}".format(
                int(v["SH"]-v["UM_shared"]),int(v["UM_forgone"]),int(v["SH"]-v["UM"])))
            main_effect = contrast(v,d,"US","UM",bid)
            combined = contrast(v,d,"UM","SH",bid)
            cap = contrast(v,d,"QR","QH",bid)
            if label=="Main":
                base = next(x for x in sweep if int(x["requested_kW"])==bid)
                assert all(int(base[k])==v[k] for k in base if k!="requested_kW")
                print("  Admission counts, shared {}, forecast only {}, full only {}, neither {}".format(
                    int(v["both"]),int(v["in_U"]-v["both"]),int(v["in_full"]-v["both"]),
                    int(v["N"]-v["in_U"]-v["in_full"]+v["both"])))
                if bid==500:
                    contrast(v,d,"UF","UM",bid)
                    for ref in ("US","UF"):
                        for denom in ("recovery","full"):
                            contrast(v,d,ref,"UM",100,denom)
    print("\nFirst-hour cap vs risk control at 500 kW")
    for rule in ("q90","recourse"):
        rows = [r for r in read(data,"cap_transitions") if r["admit"]==rule]
        def count(a,b): return sum(int(r["n"]) for r in rows if r["from_risk"]==a and r["to_cap"]==b)
        print(f"  {rule}, early to later {count('first','later')}, early to success {count('first','ok')}, success to later {count('ok','later')}")
    err = read(data,"meter12_error")[0]
    a,b = float(err["initial_next_kW"]),float(err["lag_next_kW"])
    print("\n12 homes, mean absolute error on {} admissions: {:.2f} to {:.2f} kW ({:.2f}% decrease)".format(err["calls"],a,b,100*(a-b)/a))

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable Python assertions.")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,help="External directory of aggregate inputs and original manifest")
    run(parser.parse_args().directory)

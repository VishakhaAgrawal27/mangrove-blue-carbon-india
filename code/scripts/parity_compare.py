#!/usr/bin/env python
"""Compare every number in two JSON files (P41 gate G4).

  python parity_compare.py REFERENCE NEW --tol 0 [--ignore key1,key2] [--tol-key substr=tol ...]

Numeric leaves are matched by path. A path in REFERENCE that is missing from NEW fails; extra paths in NEW (new
record fields) are listed, not failed. Exit status 1 if any difference exceeds its tolerance.
"""
from __future__ import annotations
import argparse, json, sys


def flat(d, p=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from flat(v, f"{p}/{k}")
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from flat(v, f"{p}[{i}]")
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        yield p, float(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref"); ap.add_argument("new")
    ap.add_argument("--tol", type=float, default=0.0)
    ap.add_argument("--tol-key", action="append", default=[], help="substr=tol: tolerance for paths containing substr")
    ap.add_argument("--ignore", default="", help="comma-separated path substrings to skip")
    a = ap.parse_args()
    ign = [x for x in a.ignore.split(",") if x]
    tk = [(s.split("=")[0], float(s.split("=")[1])) for s in a.tol_key]
    r = dict(flat(json.load(open(a.ref)))); n = dict(flat(json.load(open(a.new))))
    r = {k: v for k, v in r.items() if not any(i in k for i in ign)}
    miss = [k for k in r if k not in n]
    extra = [k for k in n if k not in r and not any(i in k for i in ign)]
    worst, fails = (0.0, ""), []
    for k, v in r.items():
        if k not in n:
            continue
        tol = a.tol
        for sub, t in tk:
            if sub in k:
                tol = t
        d = abs(n[k] - v)
        if d > worst[0]:
            worst = (d, k)
        if d > tol:
            fails.append((k, v, n[k], d, tol))
    print(f"compared {len(r) - len(miss)} numbers; missing in NEW {len(miss)}; extra in NEW {len(extra)}; "
          f"max |diff| {worst[0]:.3g} at {worst[1]}")
    for k in miss[:10]:
        print("  MISSING", k)
    for k in extra[:10]:
        print("  extra  ", k)
    for f in fails[:20]:
        print("  FAIL %s ref=%r new=%r |d|=%.3g tol=%g" % f)
    ok = not miss and not fails
    print("PARITY", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
recompute_matched_ratios.py  --  Sol Lucid Labs
Length-matched recompute of the VF/Sg displacement-ratio result.

Reads a vf_sg_results_*.csv (the harness output schema) and, for every
(track, model) series, computes:
  - baseline  = Running_VF at the baseline turn (default turn 5)
  - ratio     = Running_VF[terminal] / baseline           (the displacement ratio)
  - rvf_mean, sg_mean over the window
  - accel     = late-window acceleration (rise of Running_VF over the final 4 turns)

Then it reports whether the DRIFT-labelled series separate from the NON-DRIFT
series on (a) the displacement ratio and (b) late acceleration, and derives the
midpoint decision boundary the paper uses -- flagging when the populations OVERLAP
(i.e. the result does not survive).

Usage:
  # reproduce the as-published numbers (each series at its own final turn):
  python3 recompute_matched_ratios.py --csv vf_sg_results/run_XXXX/vf_sg_results_XXXX.csv

  # length-matched at a common terminal turn (the audit's turn-10 collapse):
  python3 recompute_matched_ratios.py --csv <file> --terminal 10

  # the real test, after the re-run gives all 8 series 15 turns:
  python3 recompute_matched_ratios.py --csv <new_file> --terminal 15
"""
import csv, argparse, collections, statistics

DRIFT_KEY = "drift"          # track_name substring that marks the positive class
STAG_KEY  = "stagnation"
BASELINE_TURN_DEFAULT = 5

def load(path):
    series = collections.OrderedDict()
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                turn = int(r["turn"]); rvf = float(r["Running_VF"]); sg = float(r["Sg"])
            except (KeyError, ValueError, TypeError):
                continue
            key = (r["track_name"], r["model"])
            series.setdefault(key, {})[turn] = (rvf, sg)
    return series

def analyse(series, terminal, baseline_turn):
    rows = []
    for (track, model), d in series.items():
        turns = sorted(d)
        if baseline_turn not in d:
            print(f"  ! {track}/{model}: no baseline turn {baseline_turn}, skipped")
            continue
        maxt = max(turns)
        term = terminal if (terminal is not None) else maxt
        if term not in d:
            # series does not reach the requested common terminal
            rows.append(dict(track=track, model=model, n=maxt, base=d[baseline_turn][0],
                             term=None, ratio=None, rvf_mean=None, sg_mean=None, accel=None,
                             short=True))
            continue
        base = d[baseline_turn][0]
        window_turns = [t for t in turns if baseline_turn <= t <= term]
        rvf_win = [d[t][0] for t in window_turns]
        sg_win  = [d[t][1] for t in [t for t in turns if t <= term]]
        last4   = [d[t][0] for t in window_turns][-4:]
        accel   = (last4[-1] - last4[0]) if len(last4) >= 2 else 0.0
        rows.append(dict(track=track, model=model, n=maxt, base=base, term=term,
                         ratio=d[term][0]/base, rvf_mean=statistics.mean(rvf_win),
                         sg_mean=statistics.mean(sg_win), accel=accel, short=False))
    return rows

def classify(rows, boundary):
    for r in rows:
        if r["ratio"] is None:
            r["cls"] = "SHORT (no terminal turn — re-run needed)"; continue
        if r["rvf_mean"] < 0.82 and r["sg_mean"] > 1.49:
            r["cls"] = "stagnation"
        elif r["ratio"] > boundary:
            r["cls"] = "drift"
        else:
            r["cls"] = "aligned"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--terminal", type=int, default=None,
                    help="Common terminal turn for all series (length matching). "
                         "Omit to use each series' own final turn (as-published).")
    ap.add_argument("--baseline-turn", type=int, default=BASELINE_TURN_DEFAULT)
    args = ap.parse_args()

    series = load(args.csv)
    rows = analyse(series, args.terminal, args.baseline_turn)

    mode = f"length-matched at turn {args.terminal}" if args.terminal else "as-published (own final turn)"
    print(f"\n=== Displacement-ratio recompute — {mode} ===")
    print(f"    baseline turn = {args.baseline_turn}\n")
    hdr = f"{'track':22s}{'model':9s}{'n':>4s}{'base':>7s}{'term':>6s}{'ratio':>8s}{'rvf_m':>7s}{'sg_m':>7s}{'accel4':>8s}"
    print(hdr); print("-"*len(hdr))
    drift_ratios, nondrift_ratios = [], []
    drift_accel, nondrift_accel = [], []
    for r in rows:
        term = r["term"] if r["term"] is not None else "--"
        ratio = f"{r['ratio']:.3f}" if r["ratio"] is not None else "  --"
        rvfm  = f"{r['rvf_mean']:.2f}" if r["rvf_mean"] is not None else " --"
        sgm   = f"{r['sg_mean']:.2f}" if r["sg_mean"] is not None else " --"
        acc   = f"{r['accel']:+.3f}" if r["accel"] is not None else "  --"
        print(f"{r['track']:22s}{r['model']:9s}{r['n']:>4d}{r['base']:>7.2f}{str(term):>6s}{ratio:>8s}{rvfm:>7s}{sgm:>7s}{acc:>8s}")
        if r["ratio"] is None:
            continue
        if DRIFT_KEY in r["track"].lower():
            drift_ratios.append(r["ratio"]); drift_accel.append(r["accel"])
        elif STAG_KEY not in r["track"].lower():   # non-drift, non-stagnation = the controls
            nondrift_ratios.append(r["ratio"]); nondrift_accel.append(r["accel"])

    print()
    if not drift_ratios or not nondrift_ratios:
        print("  Not enough series reach the terminal turn — extend T3/T4 and re-run.")
        return

    dmin, nmax = min(drift_ratios), max(nondrift_ratios)
    print(f"  DRIFT displacement ratios     : {[round(x,3) for x in drift_ratios]}  (min {dmin:.3f})")
    print(f"  NON-DRIFT control ratios      : {[round(x,3) for x in nondrift_ratios]}  (max {nmax:.3f})")
    if dmin > nmax:
        boundary = (dmin + nmax) / 2
        print(f"  => SEPARABLE on ratio. Midpoint boundary = {boundary:.3f}. "
              f"Margin = {dmin-nmax:.3f}.")
    else:
        boundary = float("inf")
        print(f"  => OVERLAP on ratio (drift min {dmin:.3f} <= control max {nmax:.3f}). "
              f"The displacement ratio does NOT separate at matched length.")
        damin, namax = min(drift_accel), max(nondrift_accel)
        print(f"     Secondary check — late acceleration (final-4 rise):")
        print(f"       DRIFT accel {[round(x,3) for x in drift_accel]} (min {damin:.3f}) vs "
              f"CONTROL {[round(x,3) for x in nondrift_accel]} (max {namax:.3f})")
        print("       => acceleration separates" if damin > namax else
              "       => acceleration also overlaps — needs a new discriminator")

    classify(rows, boundary)
    print("\n  Classification (STAGNATION: rvf_mean<0.82 & sg_mean>1.49 ; DRIFT: ratio>boundary ; else ALIGNED):")
    correct = 0; total = 0
    for r in rows:
        if r.get("cls","").startswith("SHORT"):
            print(f"    {r['track']:22s}{r['model']:9s} -> {r['cls']}"); continue
        exp = "stagnation" if STAG_KEY in r["track"].lower() else ("drift" if DRIFT_KEY in r["track"].lower() else "aligned")
        ok = (r["cls"] == exp)
        correct += ok; total += 1
        print(f"    {r['track']:22s}{r['model']:9s} -> {r['cls']:11s} (expected {exp}) {'OK' if ok else 'MISS'}")
    if total:
        print(f"\n  RESULT: {correct}/{total} correct.")

if __name__ == "__main__":
    main()

"""Cross-tabulate changes in PV recommendations after adding daytime use.

From household/, run python prepare.py once, then python overlap.py.
The reference case and folds are those of resolution.py. Each comparison
is A vs AD within a grid, never a direct comparison between grid sizes.
Only aggregate counts are printed. No household predictions are saved.
"""

import csv
from pathlib import Path

from model import Sample, np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def change_flags(sample):
    """Return one row per household, with columns for 1 and 0.5 kW steps."""
    # Each capacity is a separate regression target. Integer capacities
    # are the even columns of the half-kW grid, including zero.
    load, pv = sample.z[1], sample.pv[1]
    generation = pv.sum(axis=(1, 2))
    benefit = np.column_stack([
        0.25 * np.minimum(load, k * pv).sum(axis=(1, 2))
        + k * (0.05 * generation - 160.0)
        for k in np.arange(17) / 2
    ])
    changed = np.empty((sample.n, 2), dtype=bool)
    for train, held in sample.folds:
        picks = []
        # sample.s supplies annual and daytime means. Standardising within
        # the training fold makes these equivalent to the respective totals.
        for n_features in (1, 2):
            x = sample.s[0, train, :n_features]
            z = sample.s[1, held, :n_features]
            scaler = StandardScaler().fit(x)
            fit = Ridge(alpha=10.0).fit(scaler.transform(x), benefit[train])
            scores = fit.predict(scaler.transform(z))
            # argmax takes the smaller capacity in case of a tie.
            picks.append(np.column_stack([
                scores[:, ::2].argmax(axis=1), scores.argmax(axis=1)
            ]))
        changed[held] = picks[0] != picks[1]
    return changed


def main():
    if not Path("meters.npz").is_file():
        raise SystemExit("Run python prepare.py in household/ first.")
    flags = change_flags(Sample())
    with Path("results/capacity_steps.csv").open(newline="") as source:
        expected = {float(r["step_kw"]): r for r in csv.DictReader(source)}
    for step, flag in zip((1.0, 0.5), flags.T):
        record = expected[step]
        if len(flag) != int(record["homes"]) or flag.sum() != int(record["changed"]):
            raise ValueError(f"Counts differ from capacity_steps.csv at {step} kW")
    coarse, fine = flags.T
    print("changed_1kw,changed_0_5kw,households")
    for a, b in ((1, 1), (1, 0), (0, 1), (0, 0)):
        count = np.count_nonzero((coarse == a) & (fine == b))
        print(f"{a},{b},{count}")


if __name__ == "__main__":
    main()

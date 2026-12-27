"""Analysis of the controlled follow-up study, following docs/protocol.md."""
import glob, json, pathlib, sys
import numpy as np, pandas as pd
from stats import holm, mean_ci, paired, wilson

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/controlled"
OVERRIDE = 0.20


def load(study):
    fs = sorted(glob.glob(str(RES / f"{study}_*.csv*")))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    key = ["label", "grasp_mode", "view_set", "train_seed", "scene_seed"]
    assert not d.duplicated(key).any(), "duplicate episodes"
    d["motion_j"] = d.move_energy_j + d.grasp_energy_j
    return d


def by_seed(d, col, scale=1.0):
    """Rows: policy. Columns: test seed. Training seeds are averaged first."""
    return d.groupby(["label", "eval_seed"])[col].mean().unstack() * scale


def compare(d, ref="PICLAW"):
    sr, en, mv = by_seed(d, "success", 100), by_seed(d, "motion_j"), by_seed(d, "active_moves")
    rows = []
    for lab in sr.index:
        r = dict(label=lab, n=int((d.label == lab).sum()), sr=sr.loc[lab].mean(), sr_ci=mean_ci(sr.loc[lab])[1],
                 energy=en.loc[lab].mean(), moves=mv.loc[lab].mean(), coll=100 * d[d.label == lab].collision.mean())
        if lab != ref:
            r["diff"], r["diff_ci"], r["p"] = paired(sr.loc[ref], sr.loc[lab])
            r["e_diff"], r["e_diff_ci"], _ = paired(en.loc[ref], en.loc[lab])
        rows.append(r)
    t = pd.DataFrame(rows).set_index("label")
    m = t.p.notna()
    t.loc[m, "p_holm"] = holm(t.p[m])
    return t


def threshold(scores, delta=0.05):
    """Largest conformal threshold; abort when score <= threshold. None if the target is not reachable."""
    s = np.sort(scores)
    k = int(np.ceil((len(s) + 1) * (1 - delta)))
    return None if k > len(s) or not np.isfinite(s[k - 1]) else float(s[k - 1])


def scores(d, kind):
    if kind == "visibility":
        return np.where(d.active_moves >= 1, d.final_best_vis, np.inf)
    ok = (d.active_moves >= 1) & (d.final_best_vis < OVERRIDE)
    return np.where(ok, d.final_p_exist, np.inf)


def safety(present):
    cal, absent, rows = load("cal"), load("absent"), []
    for vs in ("all", "side"):
        for lab, kind in (("GeomRay", "visibility"), ("MLP", "visibility"), ("PICLAW", "visibility"), ("PICLAW", "existence")):
            for ts in sorted(cal[(cal.label == lab)].train_seed.unique()):
                pick = lambda d: d[(d.label == lab) & (d.view_set == vs) & (d.train_seed == ts)]
                c, a, p = pick(cal), pick(absent), pick(present)
                lam = threshold(scores(c, kind))
                cut = -np.inf if lam is None else lam
                unsafe = scores(a, kind) > cut
                fa = scores(p, kind) <= cut
                rows.append(dict(view_set=vs, label=lab, kind=kind, train_seed=ts, lam=lam, n_cal=len(c), n_absent=len(a), n_present=len(p),
                                 not_abortable=100 * np.mean(~np.isfinite(scores(c, kind))), unsafe=100 * unsafe.mean(), false_abort=100 * fa.mean(),
                                 success=100 * (p.success.to_numpy() * ~fa).mean(), success_no_abort=100 * p.success.mean()))
    return pd.DataFrame(rows)


def everything():
    m, s, n = load("matched"), load("stop"), load("nooverhead")
    ad = m[m.grasp_mode == "adaptive"]
    out = {"matched_adaptive": compare(ad), "matched_single": compare(m[m.grasp_mode == "single"]), "stop080": compare(s), "nooverhead": compare(n)}
    a, b = by_seed(ad, "success", 100), by_seed(m[m.grasp_mode == "single"], "success", 100)
    out["grasp_effect"] = pd.DataFrame({l: dict(zip(("diff", "ci", "p"), paired(a.loc[l], b.loc[l]))) for l in a.index}).T
    out["safety"] = safety(pd.concat([ad, n], ignore_index=True))
    off = {ts: json.load(open(RES / f"offline_seed{ts}.json")) for ts in sorted(int(p.stem[len("offline_seed"):]) for p in RES.glob("offline_seed*.json"))}
    out["offline"] = pd.DataFrame({k: dict(mae=np.mean([off[t][k]["mae"] for t in off]), lo=min(off[t][k]["mae"] for t in off), hi=max(off[t][k]["mae"] for t in off),
                                           brier=np.mean([off[t][k].get("exist_brier", np.nan) for t in off])) for k in next(iter(off.values())) if k != "n_heldout_sequences"}).T
    return out, (m, s, n)


if __name__ == "__main__":
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    out, (m, s, n) = everything()
    for k, t in out.items():
        print(f"\n== {k}\n{t.round(3).to_string()}")
        t.to_csv(RES.parent / f"summary_{k}.csv")
    for name, d in (("matched", m), ("stop", s), ("nooverhead", n)):
        print("\nmoves", name); print(d.groupby("label").active_moves.value_counts(normalize=True).unstack().fillna(0).round(3).to_string())

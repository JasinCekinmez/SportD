"""Rebuild a committed run's derived files (results.csv, results.jsonl, summary.json)
from its per-event JSONs, without any API calls.

bench.py writes those three derived files at run time from the events it just answered.
When the committed event set changes on disk --- e.g. the men's runs were trimmed to the
released 726-event key, dropping the 28 events from the two games (FRA_MAR, MAR_POR) that
are not in the Hugging Face release --- the derived files go stale (their n_events and
aggregate scores still describe the old, larger set). This script re-derives them from the
events actually present, so the folder is internally consistent again.

It recomputes exactly what bench.summarise / the bench.py writers compute, over the events
on disk. Run-level metadata that cannot be re-derived (the original timestamp, wall-clock
minutes, provider) is preserved from the existing summary.json.

Every number is re-derived under the ONE options rule (metrics.score_event / bench.py score):
the per-event scores AND the constant baselines. The always-SHOOT and imitate-the-player
baselines are "is SHOOT / the player's action a highest-EV option", not "does it equal the
annotated a*" --- the annotated rule disagrees on the 76 events where a* is not the highest-EV
option and would put the player at 39.7% instead of 35.3% on the men's 726.

The per-event JSONs themselves are left untouched: they carry whatever scores were written when
the event ran (bench.py's resume re-scores them in memory the same way this script does).

    python eval/analysis/recompute_run_summaries.py results/anon_gpt-5.6-sol_0.55s ...
    python eval/analysis/recompute_run_summaries.py --all-men     # every anon_/labeled_/risk_ men run
    python eval/analysis/recompute_run_summaries.py --all         # every run dir with an events/ subdir
"""
from __future__ import annotations
import argparse, csv, glob, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve()
EVAL = HERE.parent.parent                       # eval/
DROP = {"model", "interval", "inputs", "options", "prompt", "reply"}
STRATA = ("low_vaep", "medium_vaep", "high_vaep")


def _key(split: str):
    """(ground_truth rows, option tables) for a split ('men'|'women'), each keyed by uid."""
    import csv, collections
    gtf = EVAL / ("women_ground_truth.csv" if split == "women" else "ground_truth.csv")
    optf = EVAL / ("women_options.csv" if split == "women" else "options.csv")
    gt = {r["uid"]: r for r in csv.DictReader(gtf.open(encoding="utf-8"))} if gtf.is_file() else {}
    opt = collections.defaultdict(dict)
    if optf.is_file():
        for r in csv.DictReader(optf.open(encoding="utf-8")):
            opt[r["uid"]][r["action"]] = float(r["ev"])
    return gt, opt


def _rescore(rec: dict, g: dict, evs: dict) -> tuple[bool, bool]:
    """Re-score one event record in place under the ONE options rule (highest-EV optimum, no
    annotated-optimum special case), against the released key --- every value metric, not just
    accuracy. Matches metrics.score_event / eval/run_hf.py.

    Returns (shoot_correct, human_correct): whether SHOOT / the real player's action is a
    highest-EV option under the same rule. bench.py stores these per event; older event JSONs
    lack them, so they are returned rather than read back."""
    ans = rec.get("answer")
    ranked = sorted(evs.values(), reverse=True)
    v_opt, v_chance, v_worst = ranked[0], sum(ranked) / len(ranked), ranked[-1]
    valid = ans in evs
    v = evs[ans] if valid else v_worst
    hv = evs.get(g["human_letter"], v_worst)
    human_regret = v_opt - hv
    span = v_opt - v_chance
    rec.update({
        "valid": valid, "correct": valid and v >= v_opt - 1e-12,
        "matched_human": ans == g["human_letter"],
        "rank": 1 + sum(1 for x in ranked if x > v + 1e-12), "n_options": len(ranked),
        "V_model": round(v, 4), "V_optimal": round(v_opt, 4), "V_chance": round(v_chance, 4),
        "pct_of_optimal": round(v / v_opt, 3) if v_opt > 1e-9 else None,
        "skill": round((v - v_chance) / span, 3) if span > 1e-9 else 1.0,
        "regret": round(v_opt - v, 4), "human_regret": round(human_regret, 4),
        "beat_player": (v_opt - v) < human_regret - 1e-9,
    })
    return ("SHOOT" in evs) and (evs["SHOOT"] >= v_opt - 1e-12), hv >= v_opt - 1e-12


def recompute(run_dir: Path) -> dict:
    ev_dir = run_dir / "events"
    files = sorted(ev_dir.glob("*.json"))
    if not files:
        sys.exit(f"{run_dir}: no events/*.json")
    split = "women" if run_dir.name.startswith("women_") else "men"
    GT, KEYOPT = _key(split)
    log = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    # Re-score EVERY metric under the one options rule against the released key, so a run scored
    # under the older annotated-optimum rule (or with a stale option snapshot) is re-aggregated
    # consistently with metrics.py and eval/run_hf.py.
    base = {}   # uid -> (shoot_correct, human_correct), options rule
    for r in log:
        if r.get("errored"):
            continue
        opt = KEYOPT.get(r.get("uid")); g = GT.get(r.get("uid"))
        if opt and g:
            base[r["uid"]] = _rescore(r, g, opt)
        else:
            sys.exit(f"{run_dir}: {r.get('uid')} is not in the released {split} key")
    rows = [{k: v for k, v in r.items() if k not in DROP} for r in log]
    ok = [r for r in rows if not r.get("errored")]
    if not ok:
        sys.exit(f"{run_dir}: no scoreable events")
    n = len(ok)
    m = lambda k: sum(r[k] for r in ok) / n

    # results.csv --- one row per event (all events, including any errored), bench.py schema.
    with (run_dir / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # results.jsonl --- the full per-event records.
    (run_dir / "results.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in log), encoding="utf-8")

    # summary.json --- recompute the aggregate; keep un-derivable run metadata from the old one.
    old = {}
    sp = run_dir / "summary.json"
    if sp.is_file():
        old = json.loads(sp.read_text(encoding="utf-8"))
    summary = {
        "model": old.get("model"), "provider": old.get("provider"),
        "interval_s": old.get("interval_s"), "frames_only": old.get("frames_only", False),
        "n_events": n, "n_errored": sum(1 for r in rows if r.get("errored")),
        "n_games": len({r["game"] for r in ok}),
        "run": old.get("run"), "minutes": old.get("minutes"),
        "model_scores": {
            "accuracy": round(m("correct"), 4),
            "skill": round(m("skill"), 4),
            "mean_rank": round(m("rank"), 3),
            "pct_of_optimal": round(m("pct_of_optimal"), 4),
            "mean_regret": round(m("regret"), 5),
            "top1": round(sum(r["rank"] <= 1 for r in ok) / n, 4),
            "top2": round(sum(r["rank"] <= 2 for r in ok) / n, 4),
            "top3": round(sum(r["rank"] <= 3 for r in ok) / n, 4),
            "shoot_rate": round(sum(r["answer"] == "SHOOT" for r in ok) / n, 4),
            "invalid": sum(not r["valid"] for r in ok),
            "beat_player": round(m("beat_player"), 4),
            "matched_human": round(m("matched_human"), 4),
        },
        # Baselines under the SAME options rule the model is graded on (bench.py summary):
        # always-SHOOT = SHOOT is a highest-EV option; imitator = the player's action is one
        # (exactly the real player's accuracy). NOT the annotated a*.
        "baselines": {
            "always_shoot_accuracy": round(sum(base[r["uid"]][0] for r in ok) / n, 4),
            "imitator_accuracy": round(sum(base[r["uid"]][1] for r in ok) / n, 4),
            "player_mean_regret": round(m("human_regret"), 5),
        },
        "per_stratum": {
            s: {"n": len(rs),
                "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 4),
                "skill": round(sum(r["skill"] for r in rs) / len(rs), 4),
                "agrees_with_player": round(sum(r["matched_human"] for r in rs) / len(rs), 4)}
            for s in STRATA if (rs := [r for r in ok if r["stratum"] == s])
        },
        "coinflips": sum(r["coinflip"] for r in ok),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"dir": run_dir.name, "n_events": n, "n_games": summary["n_games"],
            "accuracy": summary["model_scores"]["accuracy"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="*", help="run directories (each with an events/ subdir)")
    ap.add_argument("--all-men", action="store_true",
                    help="every anon_*/labeled_*/risk_* men run under eval/results/")
    ap.add_argument("--all", action="store_true",
                    help="every run directory under eval/results/ that has an events/ subdir")
    args = ap.parse_args()
    dirs = [Path(d) for d in args.run_dirs]
    if args.all_men or args.all:
        os.chdir(EVAL)
        pats = ("results/*",) if args.all else (
            "results/anon_*_0.55s", "results/labeled_*_0.55s", "results/risk_*_0.55s_*")
        dirs += [Path(d) for pat in pats
                 for d in sorted(glob.glob(pat)) if (Path(d) / "events").is_dir()]
    if not dirs:
        ap.error("pass run dirs, --all-men, or --all")
    for d in dirs:
        info = recompute(d)
        print(f"  {info['dir']:40} n={info['n_events']}  games={info['n_games']}  "
              f"acc={info['accuracy']}")


if __name__ == "__main__":
    main()

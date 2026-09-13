"""The metric suite.

Mean regret is a weak headline. It is dominated by a handful of high-value events
(V_optimal ranges 0.03-0.30, so one chance near goal outweighs twenty midfield
decisions), it assumes the value model's EV *gaps* are exactly right, and it ignores
the model's own uncertainty. Everything below is designed around those three faults.

  SKILL      value captured on a 0-1 scale, per event, then averaged.
             (V_model - V_chance) / (V_optimal - V_chance), where V_chance is the mean
             EV over the candidate set. 1 = optimal, 0 = no better than picking at
             random, < 0 = worse than random. Scale-free, so every event counts equally.

  RANK       where the chosen action sits in the true ordering, normalised to [0,1].
             0 = the best action, 1 = the worst. Only needs the value model to get the
             ORDER right, not the magnitudes - so it survives calibration error, which
             regret does not. This is the most defensible headline.

  TOP-1/2/3  did the model land in the top k of the true ordering.

  Z-REGRET   regret / sd. How many standard deviations of the value model's OWN noise
             did the answer give up? Below 1.0 means the choice is statistically
             indistinguishable from optimal. This is what makes the 27% of events with
             margin < sd scoreable honestly instead of graded as coin-flip failures.

  IMITATION  the paper's actual claim, measured directly. On Delta=0 controls the human
             IS optimal, so agreeing with them is correct. On high-Delta events the
             human is NOT optimal, so agreeing with them is imitation. An evaluator's
             agreement drops between the two; an imitator's does not.

                 imitation gap = P(agree with human | Delta=0) - P(agree with human | high)

             A pure imitator scores ~0 (agrees everywhere). A pure evaluator scores
             large and positive. This single number is the experiment.

  PAIRED     per-event, did the model beat the actual player? Reported as a win/loss/tie
             count with a two-sided sign test. Paired beats comparing two means: it
             controls for event difficulty, and it gives you a p-value.

Every metric is also reported for the always-SHOOT baseline, because a* is SHOOT on 59%
of events and a model that just shouts SHOOT scores 59% and "beats the humans" on regret.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load() -> tuple[dict[str, dict], dict[str, dict[str, float]]]:
    with (HERE / "ground_truth.csv").open(newline="", encoding="utf-8") as fh:
        gt = {r["uid"]: r for r in csv.DictReader(fh)}
    evs: dict[str, dict[str, float]] = defaultdict(dict)
    with (HERE / "options.csv").open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            evs[r["uid"]][r["action"]] = float(r["ev"])
    return gt, dict(evs)


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial p-value under H0: p(win) = 0.5. Ties dropped."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def score_event(answer: str | None, g: dict, evs: dict[str, float]) -> dict:
    # ONE rule for every metric: the options rule. The optimum is the highest-EV option in
    # the released options table (ties count), the chosen value is that option's EV, and there
    # is NO annotated-optimum (a*) special case --- accuracy, skill, regret, and rank are all
    # scored the same way the released runner does (eval/run_hf.py, hf_loader.score). This
    # differs from the annotated realized optimum on the 76 events where a* is not the
    # highest-EV option; see the scoring note in the README.
    ranked = sorted(evs.values(), reverse=True)
    k = len(ranked)
    v_opt = ranked[0]
    v_chance = sum(ranked) / k
    v_worst = ranked[-1]

    valid = answer in evs
    v = evs[answer] if valid else v_worst   # no answer / hallucinated letter -> worst option

    # Player's own regret under the same rule, so the paired model-vs-player test compares
    # like with like (Delta in the key is the annotated realized regret, a different scale).
    hv = evs.get(g["human_letter"], v_worst)
    human_regret = v_opt - hv

    out = {"valid": valid, "n_options": k}
    regret = v_opt - v
    span = v_opt - v_chance
    rank = sum(1 for e in ranked if e > v + 1e-12)  # 0 = best

    out.update({
        "regret": regret,
        "skill": (v - v_chance) / span if span > 1e-9 else 1.0,
        "rank": rank,
        "norm_rank": rank / (k - 1) if k > 1 else 0.0,
        "top1": rank == 0,
        "top2": rank <= 1,
        "top3": rank <= 2,
        "z_regret": regret / float(g["sd"]) if float(g["sd"]) > 0 else 0.0,
        "within_noise": regret < float(g["sd"]),
        "correct": valid and v >= v_opt - 1e-12,
        "agree_human": answer == g["human_letter"],
        "human_regret": human_regret,
        "beat_human": regret < human_regret - 1e-9,
        "lost_to_human": regret > human_regret + 1e-9,
        "stratum": g["stratum"],
        "shoot": answer == "SHOOT",
        "human_is_pass": g["human_letter"] != "SHOOT",
        "decisive": float(g["margin"]) >= float(g["sd"]),
    })
    return out


def summarise(rows: list[dict], name: str) -> dict:
    n = len(rows)
    m = lambda k: sum(r[k] for r in rows) / n
    lo = [r for r in rows if r["stratum"] == "low_vaep"]
    hi = [r for r in rows if r["stratum"] == "high_vaep"]
    agree_lo = sum(r["agree_human"] for r in lo) / len(lo) if lo else 0.0
    agree_hi = sum(r["agree_human"] for r in hi) / len(hi) if hi else 0.0

    wins = sum(r["beat_human"] for r in rows)
    losses = sum(r["lost_to_human"] for r in rows)
    dec = [r for r in rows if r["decisive"]]

    # IMITATION, chance-corrected.
    #
    # The naive version - P(agree with human | control) - P(agree | high Delta) - is
    # CONFOUNDED, and badly: always-SHOOT scores 0.61 on it, almost as high as the oracle,
    # purely because real players shoot on 73% of the controls but only 12% of the
    # high-Delta events. It measures the base rate of human shooting, not imitation.
    #
    # The clean test conditions on the model already being WRONG. On a high-Delta event
    # the human's action is, by definition, not optimal. So: given the model missed a*,
    # did it land on the human's exact action more often than it would by chance? The
    # human is one of the (K-1) non-optimal options, so chance = mean(1/(K-1)).
    #
    #   lift = P(model = human | high Delta, model != a*) / chance
    #
    # lift ~ 1  -> the model's errors are unrelated to what the player did.
    # lift >> 1 -> its errors land on the player's choice. That is imitation.
    def lift_over(rs: list[dict]) -> tuple[float, float, float]:
        if not rs:
            return float("nan"), float("nan"), float("nan")
        p = sum(r["agree_human"] for r in rs) / len(rs)
        c = sum(1.0 / max(r["n_options"] - 1, 1) for r in rs) / len(rs)
        return p, c, (p / c if c > 0 else float("nan"))

    wrong_hi = [r for r in hi if not r["correct"]]
    imit, chance, lift = lift_over(wrong_hi)

    # ...and the CLEAN version. Even chance-corrected, the test above still flatters a
    # constant shooter: always-SHOOT scores lift 1.64, because real players also over-shoot
    # on high-Delta events, so a model that always shoots "agrees" with them by accident.
    #
    # Restricting to high-Delta events where the human PASSED removes that channel
    # entirely - a constant shooter can never agree, so its lift is 0 by construction, and
    # any model landing on the player's specific receiver is imitating for real.
    wrong_hi_pass = [r for r in wrong_hi if r["human_is_pass"]]
    imit_p, chance_p, lift_p = lift_over(wrong_hi_pass)

    return {
        "name": name, "n": n,
        "skill": m("skill"),
        "norm_rank": m("norm_rank"),
        "top1": m("top1"), "top2": m("top2"), "top3": m("top3"),
        "regret": m("regret"),
        "z_regret": m("z_regret"),
        "within_noise": m("within_noise"),
        "acc": m("correct"),
        "acc_decisive": (sum(r["correct"] for r in dec) / len(dec)) if dec else float("nan"),
        "shoot_rate": m("shoot"),
        "agree_low": agree_lo, "agree_high": agree_hi,
        "imit_when_wrong": imit, "imit_chance": chance, "imit_lift": lift,
        "imit_p": imit_p, "imit_chance_p": chance_p, "imit_lift_p": lift_p,
        "n_hi_pass": len(wrong_hi_pass),
        "wins": wins, "losses": losses, "ties": n - wins - losses,
        "p": sign_test(wins, losses),
        "human_regret": m("human_regret"),
    }


def report(summaries: list[dict]) -> None:
    def row(label, key, fmt="{:.3f}", best="hi"):
        vals = [s[key] for s in summaries]
        star = (max if best == "hi" else min)(vals)
        cells = "".join(
            f"{fmt.format(v):>12}" + ("*" if abs(v - star) < 1e-9 else " ")
            for v in vals)
        print(f"  {label:<26}{cells}")

    print(f"  {'':<26}" + "".join(f"{s['name']:>13}" for s in summaries))
    print("  " + "-" * (26 + 13 * len(summaries)))
    print("  PRIMARY")
    row("skill (1=opt, 0=chance)", "skill")
    row("norm rank (0=best)", "norm_rank", best="lo")
    row("imitation LIFT (1=none)", "imit_lift_p", "{:.2f}", best="lo")
    print("  ORDERING")
    row("top-1", "top1")
    row("top-2", "top2")
    row("top-3", "top3")
    print("  VALUE")
    row("mean regret", "regret", "{:+.4f}", best="lo")
    row("mean z-regret (regret/sd)", "z_regret", "{:.2f}", best="lo")
    row("frac within model noise", "within_noise")
    print("  EXACT MATCH  (weak - a* is SHOOT on 59%)")
    row("accuracy", "acc")
    row("accuracy, decisive only", "acc_decisive")
    row("model's SHOOT rate", "shoot_rate", "{:.2f}")
    print("  IMITATION  (clean: high-Delta, model wrong, HUMAN PASSED)")
    row("P(= the player's pass)", "imit_p", "{:.3f}", best="lo")
    row("  chance rate", "imit_chance_p", "{:.3f}")
    row("  LIFT (1=none, >>1=imitating)", "imit_lift_p", "{:.2f}", best="lo")
    print("  (weaker variants, for reference - flattered by the shoot base-rate)")
    row("lift incl. human-shot events", "imit_lift", "{:.2f}", best="lo")
    row("agree | Delta=0 controls", "agree_low")
    row("agree | high Delta", "agree_high")
    print("  VS THE PLAYER  (paired, per event)")
    wl = "".join(f"{s['wins']}/{s['losses']}/{s['ties']:<3}".rjust(13) for s in summaries)
    print(f"  {'wins/losses/ties':<26}{wl}")
    print(f"  {'sign-test p':<26}" + "".join(f"{s['p']:>13.3g}" for s in summaries))


if __name__ == "__main__":
    gt, evs = load()
    strategies = {
        "alwaysSHOOT": lambda g: "SHOOT",
        "imitator": lambda g: g["human_letter"],
        "oracle": lambda g: g["astar_letter"],
    }
    sums = []
    for name, pick in strategies.items():
        rows = [score_event(pick(g), g, evs[u]) for u, g in gt.items()]
        sums.append(summarise(rows, name))

    print(f"\nn = {len(gt)} events   (human mean regret = {sums[0]['human_regret']:+.4f})\n")
    report(sums)
    print("""
READING IT
  skill          alwaysSHOOT is far from 0 only because the benchmark is enriched for
                 shoot-optimal events (the sd >= 0.01 cull gate admits high-variance
                 decisions, and shots are the highest-variance action).
  imitation gap  the oracle's gap is large and positive: it agrees with the player on the
                 controls (where the player was right) and not on high Delta (where they
                 were wrong). The imitator's gap is ~0 by construction - it agrees
                 everywhere. THIS is the axis the paper lives on. Gemini's position on it
                 is the result.""")

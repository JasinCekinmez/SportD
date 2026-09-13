"""
Groundedness / consistency scoring for the VLM belief-vs-EV experiment.

For each image the model was asked 3 questions, each returning a ranked list:
  Q1 (prob):  [{"action": "A", "prob": 0.90}, ...]
  Q2 (value): [{"action": "A", "value": 0.10}, ...]   # value IF it succeeds
  Q3 (ev):    [{"action": "A", "ev": 0.30}, ...]       # the model's holistic EV

We check whether the model's own EV (Q3) agrees with implied EV (prob * value).
Agreement -> the model is internally grounded. Disagreement -> it's vibing.

Input: one JSON file, structure:
  {
    "image_001": {"q1_prob": [...], "q2_value": [...], "q3_ev": [...]},
    "image_002": {...},
    ...
  }

Usage:
  python consistency_score.py responses.json
"""

import json
import sys
from scipy.stats import kendalltau
from _paths import EVAL  # noqa: E402,F401


def to_dict(ranked_list):
    """[{"action":"A","prob":0.9}, ...] -> {"A": 0.9, ...}, tolerant of the value key name."""
    out = {}
    for item in ranked_list:
        action = item["action"]
        # grab the one numeric field that isn't "action"
        val = next(v for k, v in item.items() if k != "action")
        out[action] = float(val)
    return out


def score_image(entry):
    prob = to_dict(entry["q1_prob"])
    value = to_dict(entry["q2_value"])
    ev = to_dict(entry["q3_ev"])

    # only score actions present in all three answers
    actions = [a for a in ev if a in prob and a in value]
    if len(actions) < 2:
        return None  # need >=2 actions to rank

    implied = [prob[a] * value[a] for a in actions]   # prob * value
    stated = [ev[a] for a in actions]                 # model's own EV
    prob_vec = [prob[a] for a in actions]

    tau_grounded = kendalltau(implied, stated).correlation      # main metric
    tau_probdriven = kendalltau(prob_vec, stated).correlation   # does EV just track "safe"?

    top1_match = actions[implied.index(max(implied))] == actions[stated.index(max(stated))]

    return {
        "n_actions": len(actions),
        "tau_grounded": tau_grounded,
        "tau_probdriven": tau_probdriven,
        "top1_match": top1_match,
    }


def main(path):
    with open(path) as f:
        data = json.load(f)

    rows = []
    for img_id, entry in data.items():
        try:
            r = score_image(entry)
        except (KeyError, StopIteration, ValueError) as e:
            print(f"  ! skipped {img_id}: {e}")
            continue
        if r is None:
            continue
        r["image"] = img_id
        rows.append(r)

    if not rows:
        print("No scorable images.")
        return

    def avg(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return sum(vals) / len(vals) if vals else float("nan")

    print(f"\n{'image':<16} {'n':>3} {'tau_grounded':>13} {'tau_probdriven':>15} {'top1':>6}")
    for r in rows:
        print(f"{r['image']:<16} {r['n_actions']:>3} "
              f"{r['tau_grounded']:>13.3f} {r['tau_probdriven']:>15.3f} "
              f"{str(r['top1_match']):>6}")

    print("\n--- averages over", len(rows), "images ---")
    print(f"tau_grounded   (EV vs prob*value)  : {avg('tau_grounded'):+.3f}   <- headline groundedness")
    print(f"tau_probdriven (EV vs prob)        : {avg('tau_probdriven'):+.3f}   <- high => 'safe = best'")
    print(f"top-1 agreement rate               : {sum(r['top1_match'] for r in rows) / len(rows):.1%}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "responses.json")

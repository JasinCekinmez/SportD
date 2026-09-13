"""Score the text-modality decision runs with the SAME scorer as the benchmark.

No new grading logic: this just feeds each chosen action into metrics.score_event /
metrics.summarise, exactly as bench.py does, so the numbers drop straight next to the
main table (accuracy, top-X%, skill, regret) and are directly comparable.

    python score_text.py                 # every responses_*__text.json
    python score_text.py responses/responses_gpt-5.6-sol__text.json
"""
import glob
import os
import json
import sys

from _paths import EVAL  # noqa: E402
import metrics

GT, EVS = metrics.load()


def rows_for(path):
    model = os.path.basename(path).replace("responses_", "").replace("__text.json", "").replace(".json", "")
    data = json.load(open(path))
    rows = []
    for uid, e in data.items():
        a = e.get("decision") if isinstance(e, dict) else None
        if uid in GT and uid in EVS:
            rows.append(metrics.score_event(a, GT[uid], EVS[uid]))
    return model, rows


def main():
    paths = sys.argv[1:] or sorted(glob.glob("responses/responses_*__text.json"))
    if not paths:
        sys.exit("no responses_*__text.json found yet")
    summaries = []
    for p in paths:
        model, rows = rows_for(p)
        if rows:
            summaries.append(metrics.summarise(rows, f"{model} (text)"))
            print(f"{model}: scored {len(rows)} events", file=sys.stderr)
    metrics.report(summaries)


if __name__ == "__main__":
    main()

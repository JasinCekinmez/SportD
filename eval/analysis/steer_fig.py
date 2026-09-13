"""Risk-steering graph (replaces the steer table): skill under avoid -> neutral -> seek,
all events combined, one line per model, with the real player as a reference line. Men's set.

Values are READ FROM THE COMMITTED RUN SUMMARIES (never hard-coded), so the figure always
matches the data: each model's skill under avoid/neutral/seek comes from
results/{risk_<slug>_0.55s_avoid, anon_<slug>_0.55s, risk_<slug>_0.55s_seek}/summary.json, and
the player reference is scored from the released men's key under the same one options rule.
Writes eval/figures/steer.pdf."""
import os, csv, json
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _paths import FIG, EVAL  # noqa: E402
OUT = os.path.join(FIG, "steer.pdf")
plt.rcParams.update({"font.size":9,"font.family":"sans-serif",
    "font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
    "pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":False,"figure.dpi":150,"savefig.bbox":"tight"})

ARMS = ["avoid", "neutral", "seek"]
# model -> (slug, colour); skills are pulled from that model's committed summaries below.
MODELS = [
    ("GPT 5.6 Sol",      "gpt-5.6-sol",                            "#4C9DA4"),
    ("Gemini 3.5 Flash", "gemini-3.5-flash",                       "#3B75AF"),
    ("Claude Opus 4.8",  "claude-opus-4-8",                        "#8172B3"),
    ("Llama-4-Maverick", "openrouter_meta-llama_llama-4-maverick", "#55A868"),
]


def _skill(folder):
    p = os.path.join(EVAL, "results", folder, "summary.json")
    return json.load(open(p))["model_scores"]["skill"]


def _player_skill():
    """Mean one-rule skill of the real player's choice on the men's set, from the key."""
    opt = defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(EVAL, "options.csv"))):
        opt[r["uid"]][r["action"]] = float(r["ev"])
    gt = {r["uid"]: r for r in csv.DictReader(open(os.path.join(EVAL, "ground_truth.csv")))}
    sk = []
    for uid, ev in opt.items():
        vals = sorted(ev.values(), reverse=True)
        v_opt, v_ch, v_worst = vals[0], sum(vals) / len(vals), vals[-1]
        v = ev.get(gt[uid]["human_letter"], v_worst)
        if v_opt > v_ch:
            sk.append((v - v_ch) / (v_opt - v_ch))
    return sum(sk) / len(sk)


DATA = {name: ([_skill(f"risk_{slug}_0.55s_avoid"), _skill(f"anon_{slug}_0.55s"),
                _skill(f"risk_{slug}_0.55s_seek")], c) for name, slug, c in MODELS}
PLAYER = _player_skill()
x = [0, 1, 2]

fig, ax = plt.subplots(figsize=(5.0, 3.5))
ax.axhline(PLAYER, color="#E1812C", lw=1.8, ls="--", zorder=2,
           label=f"real player ({PLAYER:.2f})")
for name, (ys, c) in DATA.items():
    ax.plot(x, ys, color=c, lw=2.2, marker="o", ms=6, zorder=3, label=name)
ax.set_xlim(-0.15, 2.15)
ax.set_ylim(-0.03, 0.42)
ax.set_xticks(x); ax.set_xticklabels(["avoid", "neutral", "seek"])
ax.set_ylabel("skill")
ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
plt.tight_layout()
plt.savefig(OUT); plt.close()
print("wrote", OUT)

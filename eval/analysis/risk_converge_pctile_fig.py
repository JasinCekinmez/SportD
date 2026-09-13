"""Risk-tolerance convergence, measured by mean within-event risk percentile of the chosen
action (0=safest, 100=riskiest; 50=random). One line per model family, older generation ->
current frontier, labeled with the family logo. Values pooled men+women, computed by
risk_pctile_compute.py (analysis/risk_pctile.json).
"""
import os, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

from _paths import EVAL, FIG  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
LOGO = os.path.join(EVAL, "logos")
OUT = os.path.join(FIG, "riskconverge_pctile.pdf")
plt.rcParams.update({"font.size":9,"font.family":"sans-serif",
    "font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
    "pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":False,"figure.dpi":150,"savefig.bbox":"tight"})

rp = json.load(open(os.path.join(HERE, "risk_pctile.json")))
COL = {"GPT":"#4C9DA4","Gemini":"#3B75AF","Claude":"#CC785C"}
LOGOF = {"GPT":"logo_gpt.png","Gemini":"logo_gemini.png","Claude":"logo_claude.png"}
# family -> ((prev val), (curr val))
FAM = {
    "GPT":    (rp["gpt-4o"][1],            rp["gpt-5.6-sol"][1]),
    "Gemini": (rp["gemini-2.5-flash"][1],  rp["gemini-3.5-flash"][1]),
    "Claude": (rp["claude-haiku-4-5"][1],  rp["claude-opus-4-8"][1]),
}
PREV_DY = {"GPT":-7, "Claude":7, "Gemini":0}
CUR_DY  = {"GPT":0, "Gemini":13, "Claude":-8}
x0, x1 = 0.0, 1.0
ZOOM = 0.085   # logo size

fig, ax = plt.subplots(figsize=(5.4, 3.6))
imgs = {f: plt.imread(os.path.join(LOGO, LOGOF[f])) for f in FAM}

# spread band spanning the three family points in each column -- same style as the
# original convergence plot; wide on the older side, tight on the current frontier
prev = [v[0] for v in FAM.values()]; curr = [v[1] for v in FAM.values()]
for xc, ys in ((x0, prev), (x1, curr)):
    ax.add_patch(Rectangle((xc-0.06, min(ys)), 0.12, max(ys)-min(ys),
                           color="#BBBBBB", alpha=0.28, zorder=0, lw=0))

def logo(fam, xy, dx, dy):
    ab = AnnotationBbox(OffsetImage(imgs[fam], zoom=ZOOM), xy, xybox=(dx, dy),
                        xycoords="data", boxcoords="offset points", frameon=False, zorder=4)
    ax.add_artist(ab)

for fam, (pp, cp) in FAM.items():
    c = COL[fam]
    ax.plot([x0, x1], [pp, cp], color=c, lw=2.2, marker="o", ms=6, zorder=3)
    # older generation: logo then number, to the left of the point
    ax.annotate(f"{pp:.1f}", (x0, pp), xytext=(-8, PREV_DY[fam]), textcoords="offset points",
                ha="right", va="center", fontsize=8, color=c)
    logo(fam, (x0, pp), -34, PREV_DY[fam])
    # current frontier: number then logo, to the right of the point
    ax.annotate(f"{cp:.1f}", (x1, cp), xytext=(8, CUR_DY[fam]), textcoords="offset points",
                ha="left", va="center", fontsize=8, color=c)
    logo(fam, (x1, cp), 34, CUR_DY[fam])

ax.set_xlim(-0.82, 1.82)
ax.set_ylim(44, 61)
ax.set_xticks([x0, x1]); ax.set_xticklabels(["older\ngeneration", "current\nfrontier"])
ax.set_ylabel("mean risk percentile of chosen action")
ax.set_title("risk tolerance converges across model generations", fontsize=8.5)
plt.tight_layout()
plt.savefig(OUT); plt.close()
prev = [v[0] for v in FAM.values()]; curr = [v[1] for v in FAM.values()]
print("wrote", OUT, "| prev spread", round(max(prev)-min(prev),1), "-> curr", round(max(curr)-min(curr),1))

"""Path shim shared by the scripts in eval/analysis/.

Importing it makes a script runnable from any working directory: it puts eval/ on
sys.path (so `import metrics`, `import risk`, `from dataset import ...` resolve), changes
the working directory to eval/ (so `results/...`, `responses/responses_*.json` and
`../data/processed/*.csv` resolve exactly as they did when these scripts lived in eval/),
and gives every figure script one output folder, eval/figures/.
"""
import os
import sys

ANALYSIS = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.abspath(os.path.join(ANALYSIS, ".."))
REPO = os.path.abspath(os.path.join(EVAL, ".."))
FIG = os.path.join(EVAL, "figures")
DATA = os.path.join(REPO, "data", "processed")   # per-action master tables (actions*.csv)

os.makedirs(FIG, exist_ok=True)
for d in (EVAL, ANALYSIS):
    if d not in sys.path:
        sys.path.insert(0, d)
os.chdir(EVAL)

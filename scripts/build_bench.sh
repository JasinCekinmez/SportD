#!/usr/bin/env bash
# Build a benchmark's annotation package end to end, for whichever bench SDB_BENCH names.
#
#   scripts/build_bench.sh                       # men, every stage
#   SDB_BENCH=women scripts/build_bench.sh       # women, every stage (hours)
#   SDB_BENCH=women scripts/build_bench.sh curate   # skip train+score, curate from caches
#
# Stages (run in this order; each is also a valid single argument):
#   train     valuation/train_stack.py            -> <stack>          value stack, continental tournament
#   score     valuation/driver.py                 -> <caches>, <all_events>   every decision of the World Cup
#   curate    cull.py -> annotate_filter.py -> mv <filtered> <annotation> -> rerender_annotation_maps.py
#             -> build_roster_maps.py -> rerender_clean_maps.py
#   resume    the tail of curate after the rerender (roster maps -> clean maps), for reruns
#   verify    valuation/verify.py
#   manifest  valuation/make_manifest.py          -> <annotation>/MANIFEST.json
#   all       train score curate verify manifest
#
# rerender_clean_maps runs last within curate because it rewrites the template and
# the sidecars; build_roster_maps only needs the player-map paths.
#
# Environment:
#   SDB_BENCH        men (default) | women
#   SDB_PY           python interpreter (default: python from PATH)
#   STATSBOMB_DATA   StatsBomb open-data data/ folder (default: <repo>/open-data/data)
#   SDB_WORK_ROOT    where all_events/ and culled/ go (default: the repo, gitignored)
#   SDB_JOBS         parallel workers for score/render stages (default: 4)
set -euo pipefail

cd "$(dirname "$0")/.."
export SDB_BENCH="${SDB_BENCH:-men}"
PY="${SDB_PY:-python}"
JOBS="${SDB_JOBS:-4}"
V=valuation
STAGE="${1:-all}"

eval "$($PY - <<'PYEOF'
import sys; sys.path.insert(0, "valuation")
import bench_config as b
print(f'FILTERED={b.FILTERED!r}; ANNOTATION={b.ANNOTATION!r}; LOGS={b.LOGS!r}')
PYEOF
)"
mkdir -p "$LOGS"
log() { tee "$LOGS/$1.log"; }
echo "=== $($PY -c 'import sys; sys.path.insert(0,"valuation"); import bench_config; print(bench_config.describe())') ==="

stage_train()    { echo "--- train ---";  $PY $V/train_stack.py 2>&1 | log train_stack; }
stage_score()    { echo "--- score ---";  SDB_JOBS="$JOBS" $PY $V/driver.py 2>&1 | log driver; }
stage_verify()   { echo "--- verify ---"; $PY $V/verify.py 2>&1 | log verify; }
stage_manifest() { echo "--- manifest ---"; $PY $V/make_manifest.py 2>&1 | log manifest; }
stage_resume() {
  echo "--- roster maps ---";        $PY $V/build_roster_maps.py --jobs "$JOBS" 2>&1 | log roster
  echo "--- clean player maps ---";  $PY $V/rerender_clean_maps.py --jobs "$JOBS" 2>&1 | log clean
}
stage_curate() {
  echo "--- cull ---";    $PY $V/cull.py            2>&1 | log cull
  echo "--- filter ---";  $PY $V/annotate_filter.py 2>&1 | log annotate_filter
  # Never clobber a tracked (frozen, released) stimulus package: the culler recomputes the
  # tercile edges from the current caches, so a rebuild can differ from the release.
  if git ls-files --error-unmatch "$ANNOTATION" >/dev/null 2>&1 && [ "${SDB_OVERWRITE_TRACKED:-0}" != 1 ]; then
    echo "!! $ANNOTATION is tracked in git (the frozen release). Refusing to replace it." >&2
    echo "   Set SDB_OVERWRITE_TRACKED=1 to overwrite, or point bench_config annotation= elsewhere." >&2
    exit 2
  fi
  rm -rf "$ANNOTATION"
  mv "$FILTERED" "$ANNOTATION"
  echo "--- rerender (names, rosters, template, sidecars) ---"
  $PY $V/rerender_annotation_maps.py 2>&1 | log rerender
  stage_resume
}

case "$STAGE" in
  all)      stage_train; stage_score; stage_curate; stage_verify; stage_manifest ;;
  train)    stage_train ;;
  score)    stage_score ;;
  curate)   stage_curate ;;
  resume)   stage_resume ;;
  verify)   stage_verify ;;
  manifest) stage_manifest ;;
  *) echo "unknown stage: $STAGE (all|train|score|curate|resume|verify|manifest)" >&2; exit 2 ;;
esac
echo "=== $STAGE done: $ANNOTATION ==="

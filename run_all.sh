#!/bin/bash
# Regenerate every Paper 2 table and figure from the binned input arrays.
#
#   PAPER2_ARRAYS=/path/to/arrays ./run_all.sh [WORKDIR] [--mocks]
#
# PAPER2_ARRAYS must hold data/ (neutron spin sets, D0, common_cfg.npz) and data_dec/ (decuplet partners);
# see inputs/SHA256SUMS. The arrays are available from the authors on request.
# By default the mock-ensemble outputs (mocks_*.json, nonly_*.json; ~5 CPU-hours) are copied from
# reference_outputs/ and everything downstream of them is rerun. --mocks regenerates them too (seeded; bit-identical).
set -euo pipefail
PKG=$(cd "$(dirname "$0")" && pwd)
WORK=${1:-$PKG/work}; MOCKS=0; [[ "${2:-}" == "--mocks" || "${1:-}" == "--mocks" ]] && MOCKS=1
[[ "$WORK" == "--mocks" ]] && WORK=$PKG/work
: "${PAPER2_ARRAYS:?set PAPER2_ARRAYS to the folder holding data/ and data_dec/}"
mkdir -p "$WORK"; cp -r "$PKG"/analysis/. "$WORK"/
ln -sfn "$PAPER2_ARRAYS/data" "$WORK/data"; ln -sfn "$PAPER2_ARRAYS/data_dec" "$WORK/data_dec"; ln -sfn ../data "$WORK/step2/data"
(cd "$PAPER2_ARRAYS" && sha256sum -c "$PKG/inputs/SHA256SUMS" --quiet) || { echo "input arrays do not match inputs/SHA256SUMS"; exit 1; }
export PAPER2_ROOT=$WORK PYTHONPATH=$WORK
cd "$WORK"; log(){ echo "[$(date +%H:%M:%S)] $*"; }

log "1  transition fits (Delta windows 12:18, 14:20, 10:16; f<=4 and all-field variants)"
for w in "12,18:" "14,20:_D14_20" "10,16:_D10_16"; do
  DWIN=${w%%:*} TAG=_v3${w#*:} python3 run_step3.py > /dev/null
  DWIN=${w%%:*} TAG=${w#*:}    python3 run_step3_pre_le4.py > /dev/null
done
log "2  production fits, exact-minimum fits, injection test (Tables I-III)"
python3 production.py > /dev/null; python3 t2fix/indep_beta.py k00 k05 > /dev/null; python3 t2fix/indep_beta.py k01 k02 k03 k04 > /dev/null; python3 injection.py > /dev/null

if [[ $MOCKS == 1 ]]; then
  log "3  mock ensembles M1-M10 and neutron-only mock fits (long)"
  bash run_mocks_v3.sh; bash run_mocks_v4.sh; bash run_mocks_v5.sh
  (cd paired && bash run_nonly.sh && for k in 00 05; do for s in S4 S5 S6 S7 S8 S9 S10; do
     python3 mock_nonly.py "$WORK/mocks_v4_${k}_${s}.json" $k $s > /dev/null 2>&1; done
     python3 mock_nonly.py "$WORK/mocks_v4fresh_${k}_S2_50000.json" $k S2 > /dev/null 2>&1; done)
else
  log "3  mock ensembles: copying reference outputs"
  cp "$PKG"/reference_outputs/mocks_*.json "$PKG"/reference_outputs/nonly_*.json "$WORK"/
fi

log "4  bias correction (M1-M3), transition table, partner control"
python3 step5_v3.py > /dev/null; python3 p2_v3_numbers.py > /dev/null
python3 time_field_check.py > /dev/null
python3 delta_partner_v3.py > /dev/null
for p in n-D0 p-D+ p-D++ n-D-; do python3 transition_check.py $p 00 > /dev/null; done
log "5  paired neutron-only fits, diagnostics, sigma_ov, budget/results, coverage, stress summary, window test"
(cd paired
 for k in 05 00 04 01 02 03; do python3 paired.py $k geo > log_geo_$k.txt 2>&1; done
 python3 paired.py 00 > log_raw_00.txt 2>&1
 python3 eq14_check.py > /dev/null; python3 overlap_sys.py > /dev/null)
python3 step5_v4.py > /dev/null
(cd paired && for s in overlap_coverage analyze_v4 window_joint window_joint_loo; do python3 $s.py > /dev/null; done)
log "6  full-pipeline bootstrap of the corrected estimator (~20 min)"
(cd paired && for k in 05 00; do python3 boot_corrected.py $k 200 > /dev/null 2>&1; done)
log "7  spin-artefact scan and conventional comparison (Fig. 2, Table VI)"
python3 andrei_faithful.py > /dev/null; python3 compare_conventional.py > /dev/null
log "8  error calibration: variants and 500-replicate bootstrap (~40 min)"
(cd step2 && for k in 00 05; do python3 run_variants.py $k > /dev/null; python3 run_boot.py $k 500 > /dev/null; done
 python3 summarize_step2.py > /dev/null)
log "9  App. G models, Stieltjes bracket and LP interval"
(cd radius/three && python3 biastest_mp.py > /dev/null && python3 biastest_even.py > /dev/null && python3 make_model_spec.py > /dev/null)
(cd radius/bracket && python3 bracket_v3.py > /dev/null && python3 lp_refine.py > /dev/null)
log "10 Figs. 1-3 (fig2.py, fig4.py, fig6.py)"
(cd paper2_figs && for f in fig2 fig4 fig6; do python3 $f.py; done)
log "11 compare every table with the manuscript"
python3 verify.py "$WORK" "$PKG/manuscript/field_space_paper2.tex"

# Paper 2 reproducibility package

Scripts and derived outputs for

> S. Moerschbacher and F. X. Lee, *Field-space estimators for magnetic polarizabilities: validation and the neutron in quenched lattice QCD*, arXiv:2612.23631 [hep-lat] (2026), https://arxiv.org/abs/2612.23631.

Every table and figure in the paper can be regenerated from the binned correlator arrays with one command. A checker then compares each printed number with the manuscript.

## Layout

| Path | Contents |
|---|---|
| `analysis/` | All analysis scripts (Python), the shell drivers for the mock ensembles, and `verify.py` |
| `reference_outputs/` | The outputs of a full run: transition fits, jackknife samples, mock ensembles, bootstraps, App. G models and figures. The paths mirror the work tree |
| `inputs/SHA256SUMS` | Checksums of the 32 binned input arrays (`data/`, `data_dec/`) |
| `manuscript/field_space_paper2.tex` | The manuscript source (draft 18) the checker compares against |
| `manuscript/field_space_paper2_refs.bib`, `manuscript/figures/` | Bibliography and figure files; the manuscript compiles from `manuscript/` with `pdflatex`, `bibtex`, `pdflatex`, `pdflatex` |
| `run_all.sh` | Driver: stages 1–11 below, then `verify.py` |

**Input arrays are not included.** The per-configuration binned correlators (`data/`: neutron spin sets, Δ⁰, common configuration list; `data_dec/`: Δ⁺, Δ⁺⁺, Δ⁻ and proton) are available from the authors on reasonable request. `run_all.sh` checks them against `inputs/SHA256SUMS` before it runs anything.

## Running

```bash
pip install -r requirements.txt
PAPER2_ARRAYS=/path/to/arrays ./run_all.sh [WORKDIR] [--mocks]
```

`PAPER2_ARRAYS` is the folder that holds `data/` and `data_dec/`. The run takes about 40 minutes on two cores. With `--mocks` it also regenerates the mock ensembles M1–M10 and their neutron-only fits, which adds about 5 CPU-hours. Without it, those outputs are copied from `reference_outputs/`. All mock seeds are fixed (`20261022 + 100000k + 1000·scenario + offset + i`), so regenerated mocks are bit-identical.

Scripts resolve their root from the environment variable `PAPER2_ROOT`, which `run_all.sh` sets to the work directory. Input arrays are read from `data/` and `data_dec/` relative to that root.

## Paper item → script → output

| Paper item | Script(s) | Output |
|---|---|---|
| Table I (ensemble), Table XIII (results) | `production.py`, `step5_v4.py` | `production.csv`, `step5_v4.json` |
| Table II (injection test) | `production.py`, `t2fix/indep_beta.py`, `injection.py` | `injection.json` |
| Table III, Fig. 1 (error calibration) | `step2/run_variants.py`, `step2/run_boot.py`, `step2/summarize_step2.py`, `paper2_figs/fig2.py` | `step2/step2_error_calibration.csv` |
| Null-test statistics T², p (Tables II, III, VI; App. B) | `t2fix/indep_beta.py` (converged to the exact χ² minimum) | `t2fix/indep_beta_*.json` |
| Transition fits, Δ windows 12:18, 14:20, 10:16 | `step3.py`, `run_step3.py`, `run_step3_pre_le4.py` | `step3*_k0?.npz` |
| Table IV (bias-correction mocks M1–M3), Table XII (budget) | `step4.py`, `run_step4.py`, `estimators.py`, `run_mocks_v3.sh`, `step5_v3.py` | `mocks_v3_*.json`, `step5_v3.json`, `step5_v3_mocks.csv` |
| Table V (stress mocks M4–M10) | `run_mocks_v4.sh`, `run_mocks_v5.sh`, `paired/mock_nonly.py`, `paired/analyze_v4.py` | `paired/v4_summary.csv` |
| Table VI, Fig. 2 (spin artefact, recipes) | `andrei_faithful.py`, `paper2_figs/fig4.py` | `andrei_faithful.csv` |
| Table VII (Δ-partner control) | `delta_partner_v3.py` | `delta_partner_control_v3.csv` |
| Table VIII (transition moments), Fig. 3 | `p2_v3_numbers.py`, `transition_check.py`, `paper2_figs/fig6.py` | `p2_v3_numbers.json`, `trans_*.npz` |
| Table IX (paired neutron-only fits) | `paired/paired.py`, `paired/overlap_sys.py` | `paired/paired_0?_geo.json`, `paired/overlap_sys.json` |
| Table X (diagnostics) | `paired/eq14_check.py` with the files above | `paired/eq14_check.json` |
| Table XI (σ_ov coverage) | `paired/overlap_coverage.py` | `paired/overlap_coverage.csv` |
| Joint window test Q | `paired/window_joint.py`, `paired/window_joint_loo.py` | `paired/window_joint*.json` |
| Full-pipeline bootstrap of the corrected estimator | `paired/boot_corrected.py` | `paired/boot_corrected_0?.json` |
| Conventional comparison | `compare_conventional.py` | `conventional_comparison.csv` |
| Table XIV (stencils) | exact rationals, checked in `verify.py` | — |
| Table XV (mock calibration constants) | hard-coded in `step4.py` (`CAL`), from the excited-state fits | — |
| Paired cross-field check of the time rise (Sec. IV C) | `time_field_check.py` | `time_field_check.json` |
| App. G models, Stieltjes bracket, LP sensitivity interval | `radius/three/biastest_mp.py`, `biastest_even.py`, `make_model_spec.py`, `radius/bracket/bracket_v3.py`, `lp_refine.py` | `radius/three/appG_models.json`, `radius/bracket/*.json` |

Supplementary scripts that are not needed for any table are included for completeness: `twostate/twostate_p2.py` (two-state fits), and `radius/radius_jk.py`.

## Verification

`python3 analysis/verify.py <workdir> manuscript/field_space_paper2.tex` rebuilds the printed cells of Tables I–XIV, App. E, App. G and the numbers in Sec. IV E/F from the outputs. It compares them token by token with the manuscript and exits with status 0 only if every check passes.

Status for the submitted version (2026-11-13), Python 3.13, numpy 2.5.3, scipy 1.18.1:

- **Everything except the mock ensembles** was rerun from the input arrays in an empty work directory with `run_all.sh`. All 89 non-mock data outputs are byte-identical to `reference_outputs/`. The three figures are pixel-identical; only the PDF timestamps differ. `verify.py` passes all 15 checks.
- **Draft 17 (2026-12-11).** Figures 1–3 were regenerated with revised labels (Fig. 1 now takes its null-test p-values from the exact-minimum fits, as Table III does, and shows the robust spread), `summarize_step2.py` adds the robust-spread columns, and `time_field_check.py` was added. `verify.py` gained a check of the numbers quoted in the text and passes all 16 checks against the draft 17 manuscript. All other outputs are unchanged.
- **Draft 18 (2026-12-11).** Wording-only revision of the manuscript (Sec. IV F/G, Sec. V; no numbers changed). The included source is draft 18, and `verify.py` passes all 16 checks against it. The bibliography and figure files were added under `manuscript/` so the source compiles on its own.
- **Mock ensembles.** Four mocks from each of the 39 mock sets (156 mocks) were regenerated from their seeds, and the neutron-only fits were redone on four mocks from each of the 36 sets that have them (144 mocks). All are bit-identical.

## Licence

Code: MIT. Data and derived outputs: CC BY 4.0. See `LICENSE`. Please cite the paper and this archive (`CITATION.cff`).

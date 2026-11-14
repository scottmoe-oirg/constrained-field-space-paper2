# Step 2 (2026-10-21): neutron O6 beta error and null-test calibration, window 14:20, bins of 8

Inputs: spin sets a/b rebuilt in ../spin_rebuild (992 cfgs), kappa 0.1567 and 0.1546 only (arrays/N_{a,b}_k{00,05}.npy).
- beta_pipe.py      mirror of production Stage 3/4 + O6 (same objective, start values, tolerances). check_prod.py: reproduces
                    production beta and SE to 1e-6; O6-null p to <=0.002 (optimizer-tolerance sensitivity of the null contrast).
- run_variants.py   production (temporal cov re-estimated per replica), fixed cov (paper-1 convention), bins 4 and 16.
- run_boot.py       500-replicate full-pipeline block bootstrap (124 bins of 8 resampled; whole production analysis per replicate).
- summarize_step2.py -> step2_error_calibration.csv.
Ran in Claude's cloud workspace (background jobs are not possible on this VM); ~11-12 min per mass on 2 cores.

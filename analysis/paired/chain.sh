#!/bin/bash
cd $PAPER2_ROOT/paired
until grep -q ALLDONE $PAPER2_ROOT/log_mocks_v4.txt && grep -q V3DONE log_nonly.txt; do sleep 20; done
for k in 00 05; do for s in S4 S5 S6 S7 S8 S9 S10; do python3 mock_nonly.py $PAPER2_ROOT/mocks_v4_${k}_${s}.json $k $s 2>&1 | grep -v "Warn\|out.append" >> log_nonly.txt; done; done
echo V4DONE >> log_nonly.txt
for k in 05 00; do python3 boot_corrected.py $k 200 2>&1 | grep -v "Warn\|out.append" >> log_boot.txt; done
echo ALLDONE >> log_boot.txt

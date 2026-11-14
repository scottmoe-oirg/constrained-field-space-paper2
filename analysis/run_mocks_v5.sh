#!/bin/bash
cd $PAPER2_ROOT
export MTAG=_v5
for k in 05 00; do for s in S9 S10 S5 S6 S7 S8 S4; do python3 run_step4.py $k $s 50 70000 >> $PAPER2_ROOT/log_mocks_v5.txt 2>&1; done; done
for k in 05 00; do for s in S9 S10 S5 S6 S7 S8 S4; do python3 paired/mock_nonly.py $PAPER2_ROOT/mocks_v5_${k}_${s}_70000.json $k $s 2>&1 | grep -v "Warn\|out.append" >> $PAPER2_ROOT/paired/log_nonly_v5.txt; done; done
echo ALLDONE >> $PAPER2_ROOT/log_mocks_v5.txt

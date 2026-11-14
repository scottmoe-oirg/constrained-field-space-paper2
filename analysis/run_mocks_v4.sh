#!/bin/bash
cd $PAPER2_ROOT
export MTAG=_v4
for k in 00 05; do for s in S5 S6 S4 S9 S10 S7 S8; do python3 run_step4.py $k $s 50 >> $PAPER2_ROOT/log_mocks_v4.txt 2>&1; done; done
export MTAG=_v4fresh
for k in 00 05; do python3 run_step4.py $k S2 100 50000 >> $PAPER2_ROOT/log_mocks_v4.txt 2>&1; done
echo ALLDONE >> $PAPER2_ROOT/log_mocks_v4.txt

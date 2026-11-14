#!/bin/bash
cd $PAPER2_ROOT
for k in 00 05 04; do for s in S2 S3 S1; do
  MTAG=_v3 python3 run_step4.py $k $s 100 >> log_mocks_v3.txt 2>&1
done; done
echo ALLDONE >> log_mocks_v3.txt

#!/bin/bash
cd $PAPER2_ROOT/paired
for k in 00 05; do for s in S1 S2 S3; do python3 mock_nonly.py $PAPER2_ROOT/mocks_v3_${k}_${s}.json $k $s 2>&1 | grep -v "Warn\|out.append" >> log_nonly.txt; done; done
echo V3DONE >> log_nonly.txt

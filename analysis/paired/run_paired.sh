#!/bin/bash
cd $PAPER2_ROOT/paired
for k in 05 00 04 01 02 03; do python3 paired.py $k geo > log_geo_$k.txt 2>&1; done
for k in 00; do python3 paired.py $k > log_raw_$k.txt 2>&1; done
echo ALLDONE >> log_geo_03.txt

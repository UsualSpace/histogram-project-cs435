#!/bin/bash
rm out*.log
rm log*.json
echo -e "\nnew run" >> out.log
date >> out.log

for fname in ../data/black_small ../data/random_small ../data/image_small.pgm
do
    for tpb in 32 256 1024
    do
        for coarse in 1 2 4 8 16 32 64
        do
            pcmd="./a.out $fname 1024 1024 15 10 $coarse"
            echo "timing $pcmd"
            $pcmd 2>&1 | tee -a out.log
        done
        echo -e "\n"
    done
    echo -e "\n"
done
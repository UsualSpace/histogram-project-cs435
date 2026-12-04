#!/bin/bash
rm out*.log
rm log*.json
echo -e "\nnew run" >> out.log
date >> out.log

# for fname in ../data/black_small ../data/random_small ../data/image_small.pgm
for fname in ../data/black_large ../data/random_large ../data/image_large.pgm
do
    for tpb in 256 1024
    do
        for coarse in 1 2 4 8 16 32 64
        do
            pcmd="./a.out $fname 8192 8192 15 10 $coarse $tpb"
            echo "timing $pcmd"
            $pcmd 2>&1 | tee -a out.log
        done
        echo -e "\n"
    done
    echo -e "\n"
done
#!/bin/bash

# TFQE-Simple on GDELT dataset
python main.py \
    --cuda \
    --gpu_ids 0 \
    --data_path data/GDELT-betae \
    --do_train --do_valid --do_test \
    --max_steps 200000 \
    --valid_steps 5000 \
    --log_steps 100 \
    --test_batch_size 1 \
    -d 500 \
    -b 512 \
    -n 128 \
    -lr 0.0005 \
    --lr_scheduler annealing \
    --optimizer Adam \
    --projection_mode TFQE-Simple \
    --projection_type rtransform \
    --num_rel_base 30 \
    --gamma 0.5 \
    --logic godel

# TFQE-Complex on GDELT dataset
# python main.py \
#     --cuda \
#     --gpu_ids 0 \
#     --data_path data/GDELT-betae \
#     --do_train --do_valid --do_test \
#     --max_steps 200000 \
#     --valid_steps 5000 \
#     --log_steps 100 \
#     --test_batch_size 1 \
#     -d 500 \
#     -b 512 \
#     -n 128 \
#     -lr 0.0005 \
#     --lr_scheduler annealing \
#     --optimizer Adam \
#     --projection_mode TFQE-Complex \
#     --projection_type rtransform \
#     --num_rel_base 30 \
#     --gamma 0.5 \
#     --logic godel

# TFQE-Simple on ICEWS14 dataset
# python main.py \
#     --cuda \
#     --gpu_ids 0 \
#     --data_path data/ICEWS14-betae \
#     --do_train --do_valid --do_test \
#     --max_steps 200000 \
#     --valid_steps 5000 \
#     --log_steps 100 \
#     --test_batch_size 1 \
#     -d 500 \
#     -b 512 \
#     -n 128 \
#     -lr 0.0005 \
#     --lr_scheduler annealing \
#     --optimizer Adam \
#     --projection_mode TFQE-Simple \
#     --projection_type rtransform \
#     --num_rel_base 30 \
#     --gamma 0.5 \
#     --logic godel

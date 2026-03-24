#!/usr/bin/bash

python tools/train.py \
    -c configs/rtdetr_mask_sr/pr_detr_r50vd_3x_minicoco2017.yml \
    --resume output/pr_detr_r50vd_3x_minicoco2017/checkpoint.pth \
    --benchmark

sleep 5s

python tools/train.py \
    -c configs/rtdetr_mask_sr/pr_detr_r50vd_3x_minicoco2017.yml \
    --resume output/pr_detr_r50vd_3x_minicoco2017/checkpoint.pth \
    --prune_benchmark


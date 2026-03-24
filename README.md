# PR-DETR

This repository is an official implementation of the paper "PR-DETR for Efficient and Lightweight Object Detection via Weight-sharing Softmask Pruning and Spatial Reduction"


### Introduction

#### Overview of PR-DETR

![PR-DETR overview](figs/pr_detr_overview.png)

#### Abstract
DETR achieves competitive detection accuracy but suffers from high computational cost and large parameter size, limiting deployment on mobile and edge devices. In this paper, we propose PR-DETR, a lightweight detection transformer that combines weight-sharing softmask pruning with spatial reduction token compression to improve efficiency while preserving accuracy. The proposed weight-sharing softmask pruning strategy enables differentiable structural pruning across MLP, attention, and convolution blocks with flexible control of the pruning budget. In addition, the spatial reduction scheme compresses key and value tokens in attention to further reduce computation. Experiments on VOC0712 and MiniCOCO2017 demonstrate that PR-DETR achieves substantial reductions in parameters and FLOPs while maintaining comparable mAP to existing lightweight DETR models.


## Quick start

<details>
<summary>Install</summary>

```bash
pip install -r requirements.txt
```

</details>


<details>
<summary>Data</summary>

- Download and extract COCO 2017 train and val images.
```
dataset
├── coco2017
|  ├── annotations
|  ├── train2017
|  └── val2017
├── minicoco2017
|  ├── annotations
|  ├── train2017
|  └── val2017
└── voc0712
  ├── annotations
  ├── test0712
  └── trainval0712
```
- Modify config [`img_folder`, `ann_file`](configs/dataset/coco_detection.yml)
</details>



<details>
<summary>Training & Evaluation</summary>

### Training:

```shell
python tools/train.py -c path/to/config.yml
```

### Evaluation:

```shell
python tools/train.py -c path/to/config.yml -r path/to/checkpoint --test-only
```

</details>



<details>
<summary>Pruning</summary>

```shell
python tools/train.py -c path/to/config.yml --prune
```
</details>




<details open>
<summary>Benchmark</summary>

### for searched model
```shell
python tools/train.py -c path/to/config.yml --benchmark --max_iter 1000
```

### for pruned model
```shell
python tools/train.py -c path/to/config.yml --prune_benchmark --max_iter 1000
```

</details>

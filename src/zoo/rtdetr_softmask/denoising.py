"""by lyuwenyu
"""

import torch

from .utils import inverse_sigmoid
from .box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh


def get_contrastive_denoising_training_group(
    targets,
    num_classes,
    num_queries,
    class_embed,
    num_denoising=100,
    label_noise_ratio=0.5,
    box_noise_scale=1.0,
):
    """预处理对比去噪训练的对比组。

    Args:
        targets (dict): 图片中的类别和坐标信息
        num_classes (int): 数据集类别数量
        num_queries (int): decoder有几个query查询
        class_embed (int): 离散类别转换为向量的embedding矩阵
        num_denoising (int, optional): 对比去噪训练组的数量. Defaults to 100.
        label_noise_ratio (float, optional): 类别标签的噪声强度. Defaults to 0.5.
        box_noise_scale (float, optional): bbox坐标的噪声强度. Defaults to 1.0.

    Returns:
        input_query_class (torch.Tensor): 添加了噪声后，且向量化表示的query类别, 有num_group个2元组。
        input_query_bbox (torch.Tensor): 添加了噪声的query bbox坐标矩阵, 有num_group个2元组。
        attn_mask (torch.Tensor): 关注query，不关注denoising区域的注意力mask.
        dn_meta (dict): 去噪训练划分, 包含dn_positive_idx、dn_num_group、dn_num_split(num_denoising, num_queries)
    """
    if num_denoising <= 0:
        return None, None, None, None

    num_gts = [len(t['labels']) for t in targets]  # 每个样本有几个目标
    device = targets[0]['labels'].device

    max_gt_num = max(num_gts)  # 当前图片中最大可能有几个目标gt
    if max_gt_num == 0:
        return None, None, None, None

    num_group = num_denoising // max_gt_num  # 可能的给每个目标的去噪组
    num_group = 1 if num_group == 0 else num_group
    # pad gt to max_num of a batch
    bs = len(num_gts)

    # 初始化类别query和bbox query
    input_query_class = torch.full([bs, max_gt_num], 4, dtype=torch.int32, device=device)
    input_query_bbox = torch.zeros([bs, max_gt_num, 4], device=device)
    pad_gt_mask = torch.zeros([bs, max_gt_num], dtype=torch.bool, device=device)

    # 填充labels和boxes到类别和bbox的query里面
    for i in range(bs):
        num_gt = num_gts[i]
        if num_gt > 0:
            input_query_class[i, :num_gt] = targets[i]['labels']
            input_query_bbox[i, :num_gt] = targets[i]['boxes']
            pad_gt_mask[i, :num_gt] = 1

    # each group has positive and negative queries.
    input_query_class = input_query_class.tile([1, 2 * num_group])  # 使用tile铺地砖让每个组都有正样本和负样本
    input_query_bbox = input_query_bbox.tile([1, 2 * num_group, 1])
    pad_gt_mask = pad_gt_mask.tile([1, 2 * num_group])
    # positive and negative mask
    # 负 gtmask 的生成
    negative_gt_mask = torch.zeros([bs, max_gt_num * 2, 1], device=device)
    negative_gt_mask[:, max_gt_num:] = 1  # 超过max_gt_num的都是没有标注类别的负样本
    negative_gt_mask = negative_gt_mask.tile([1, num_group, 1])  # 把一个group的单个neg_gt_mask复制num_group个组
    positive_gt_mask = 1 - negative_gt_mask  # pos_gt_mask 是 neg的取反
    # contrastive denoising training positive index
    positive_gt_mask = positive_gt_mask.squeeze(-1) * pad_gt_mask  # 把无用的pad pos gt去掉
    dn_positive_idx = torch.nonzero(positive_gt_mask)[:, 1]
    dn_positive_idx = torch.split(dn_positive_idx, [n * num_group for n in num_gts])  # 划分每一个pos num gt idx到group
    # total denoising queries
    num_denoising = int(max_gt_num * 2 * num_group)  # denoising的数量计算，每个组有max_gt_num

    if label_noise_ratio > 0:
        mask = torch.rand_like(input_query_class, dtype=torch.float) < (label_noise_ratio * 0.5)  # 获取0.25的空间mask区域
        # randomly put a new one here
        new_label = torch.randint_like(mask, 0, num_classes, dtype=input_query_class.dtype)  # 生成一个随机类别的与mask同等大小的类别张量
        input_query_class = torch.where(mask & pad_gt_mask, new_label, input_query_class)  # 挑选在0.25区域范围内并且有真实目标的区域，填入随机类别，其他区域使用原本类别

    if box_noise_scale > 0:
        known_bbox = box_cxcywh_to_xyxy(input_query_bbox)
        diff = torch.tile(input_query_bbox[..., 2:] * 0.5, [1, 1, 2]) * box_noise_scale  # 计算w、h的噪声幅值，并复制成pos和neg两组
        rand_sign = torch.randint_like(input_query_bbox, 0, 2) * 2.0 - 1.0  # 构造一个随机的在[-1, 3]范围内的指派矩阵
        rand_part = torch.rand_like(input_query_bbox)  # 随机数在[0, 1]的与bbox相同大小的矩阵
        rand_part = (rand_part + 1.0) * negative_gt_mask + rand_part * (1 - negative_gt_mask)  # 负样本在[1, 2]，通过neg_mask获得区域。再与正样本经过pos_mask后的part相加
        rand_part *= rand_sign  # 与指派矩阵点乘
        known_bbox += rand_part * diff  # 要添加噪声的样本点，添加噪声
        known_bbox.clip_(min=0.0, max=1.0)  # 限制噪声后的坐标值为正
        input_query_bbox = box_xyxy_to_cxcywh(known_bbox)
        input_query_bbox = inverse_sigmoid(input_query_bbox)  # 反sigmoid，值域 [-无穷, +无穷]

    input_query_class = class_embed(input_query_class)  # 根据离散的query类别值获得向量化的类别表示

    tgt_size = num_denoising + num_queries
    # attn_mask = torch.ones([tgt_size, tgt_size], device=device) < 0
    attn_mask = torch.full([tgt_size, tgt_size], False, dtype=torch.bool, device=device)
    # match query cannot see the reconstruction
    attn_mask[num_denoising:, :num_denoising] = True

    # reconstruct cannot see each other
    for i in range(num_group):
        if i == 0:
            attn_mask[max_gt_num * 2 * i:max_gt_num * 2 * (i + 1), max_gt_num * 2 * (i + 1):num_denoising] = True
        if i == num_group - 1:
            attn_mask[max_gt_num * 2 * i:max_gt_num * 2 * (i + 1), :max_gt_num * i * 2] = True
        else:
            attn_mask[max_gt_num * 2 * i:max_gt_num * 2 * (i + 1), max_gt_num * 2 * (i + 1):num_denoising] = True
            attn_mask[max_gt_num * 2 * i:max_gt_num * 2 * (i + 1), :max_gt_num * 2 * i] = True

    dn_meta = {"dn_positive_idx": dn_positive_idx, "dn_num_group": num_group, "dn_num_split": [num_denoising, num_queries]}

    return input_query_class, input_query_bbox, attn_mask, dn_meta

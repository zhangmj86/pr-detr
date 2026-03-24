import torch
from torch import nn

from ...torch_pruning.pruner import BasePruningFunc
from ...torch_pruning.pruner.function import MultiheadAttentionPruner, PrunerBox
from .rtdetr_decoder import MSDeformableAttention
from ...torch_pruning.ops import OPTYPE


class MSDeformableAttentionPruner(MultiheadAttentionPruner):
    """多尺度可变形注意力机制的图剪枝器

    Args:
        MultiheadAttentionPruner (nn.Module): 多头注意力机制

    """
    TARGET_MODULES = MSDeformableAttention

    def check(self, layer, idxs, to_output):
        super().check(layer, idxs, to_output)
        assert (layer.embed_dim - len(idxs)) % layer.num_heads == 0, "embed_dim (%d) of MSDeformableAttention after pruning must divide evenly by `num_heads` (%d)" % (layer.embed_dim,
                                                                                                                                                                       layer.num_heads)

    def prune_out_channels(self, layer, idxs: list) -> nn.Module:
        # 获得应该保留的隐层维度元素的序号
        keep_idxs = list(set(range(layer.embed_dim)) - set(idxs))
        keep_idxs.sort()
        remain_embed_dim = layer.embed_dim - len(idxs)

        # sampling_offsets/attention_weights的输出维度是固定数值total_points，不可以剪枝，且bias的维度与输出维度相同
        layer.sampling_offsets = self._prune_parameter_and_grad(layer.sampling_offsets.weight, keep_idxs, 1)
        layer.sampling_offsets.in_features = remain_embed_dim
        layer.attention_weights = self._prune_parameter_and_grad(layer.attention_weights.weight, keep_idxs, 1)
        layer.attention_weights.in_features = remain_embed_dim
        # value_proj的输入和输出维度都可以剪枝
        layer.value_proj = self._prune_parameter_and_grad(layer.value_proj.weight, keep_idxs, 0)
        layer.value_proj = self._prune_parameter_and_grad(layer.value_proj.weight, keep_idxs, 1)
        if layer.value_proj.bias is not None:
            layer.value_proj = self._prune_parameter_and_grad(layer.value_proj.bias, keep_idxs, 0)

        layer.value_proj.in_features = remain_embed_dim
        layer.value_proj.out_features = remain_embed_dim
        # output_proj的输入和输出维度都可以剪枝
        layer.output_proj = self._prune_parameter_and_grad(layer.output_proj.weight, keep_idxs, 0)
        layer.output_proj = self._prune_parameter_and_grad(layer.output_proj.weight, keep_idxs, 1)
        if layer.output_proj.bias is not None:
            layer.output_proj = self._prune_parameter_and_grad(layer.output_proj.bias, keep_idxs, 0)

        layer.output_proj.in_features = remain_embed_dim
        layer.output_proj.out_features = remain_embed_dim

        # 调整剪枝后的多尺度可变形中注意力的属性
        layer.embed_dim = layer.embed_dim - len(idxs)
        layer.head_dim = layer.embed_dim // layer.num_heads

        return layer

    prune_in_channels = prune_out_channels

    def get_out_channels(self, layer):
        return layer.embed_dim

    def get_in_channels(self, layer):
        return self.get_out_channels(layer)

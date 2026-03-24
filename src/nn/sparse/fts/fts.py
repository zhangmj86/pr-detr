import torch
from torch import nn
import torch.nn.functional as F


class ForegroundTokenScorePredictor(nn.Module):

    def __init__(self, in_dim, h_dim):
        """
        情景分数预测器，对一个特征图中的所有token预测其属于前景token的分数。
        定义两个layer. layer1是一个linear+gelu，layer2由2个linear+gelu和一个linear组成。
        
        Args:
            in_dim (int): 输入特征的维度。
            h_dim (int): 隐藏层的维度。
        
        """
        assert h_dim % 2 == 0 and h_dim % 4 == 0, "h_dim must be exact divide by 2 and 4."
        super().__init__()
        self.in_dim = in_dim
        self.h_dim = h_dim
        self.layer1 = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, h_dim), nn.GELU())
        self.layer2 = nn.Sequential(nn.Linear(h_dim, h_dim // 2), nn.GELU(), nn.Linear(h_dim // 2, h_dim // 4), nn.GELU(), nn.Linear(h_dim // 4, 1))

    def forward(self, x):
        """
        x经过layer1处理后，得到z[bs, n, h_dim], 再平均split成local和glocal, glocal逐通道取均值后再与local进行concat。
        concat后再经过layer2处理得到score。
        
        Args:
            x (torch.Tensor): 输入张量，形状为 [batch_size, channels, height, width]。
        
        Returns:
            torch.Tensor: 经过两层网络处理后的输出张量，形状与输入x相同（除了通道数可能不同）。
        
        """
        z = self.layer1(x)
        z_local, z_global = torch.split(z, self.h_dim // 2, dim=-1)
        # 对z_global在第二个维度（即特征维度）进行求均值操作，并保持维度不变
        # 然后将结果扩展到与z_local相同的形状（除了第二个维度）
        z_global = z_global.mean(dim=1, keepdim=True).expand(-1, z_local.shape[1], -1)  # 获得每个通道channel的num_tokens范围的均值
        z = torch.cat([z_local, z_global], dim=-1)  # TODO: 尝试一个shufflenet的通道混洗操作
        out = self.layer2(z)
        return out


class MultiCategoryScorePredictor(nn.Module):

    def __init__(self, input_dim, num_classes):
        """
        多类别分数预测器，对一个特征图中的所有token预测其属于不同类别的分数。
        
        Args:
            input_dim (int): 输入特征的维度。
            num_classes (int): 类别数量。
        """
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.predictor = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        """
        对输入数据x进行前向传播计算, 预测x中每个token属于不同类别的分数。
        
        Args:
            x (torch.Tensor): 输入张量，[bs, num_token, h_dim]。
        
        Returns:
            out (torch.Tensor): 经过预测器处理后的输出张量，[bs, num_token, num_classes]。
        
        """
        out = self.predictor(x)
        return out


class ForeGroundScoreSeleter(nn.Module):

    def __init__(
        self,
        hidden_dim,
        # num_classes,
        num_layers,
        n_feat_lvl=3,
        cascade_end=0.5,
        token_remain_ratio=0.5,
        **kw_args,
    ):
        """
        前景分数选择器，从多类别分数预测器中选出每个token属于前景类的分数。
        """
        super().__init__()
        assert token_remain_ratio > 0. and token_remain_ratio <= 1., "token_remain_ratio must be in (0, 1]."
        self.token_remain_ratio = token_remain_ratio  # 保留token的比例
        self.n_feat_lvl = n_feat_lvl  # 特征图数量

        self.fgtoken_decay_ratios = torch.linspace(1.0, cascade_end, num_layers)  # 每一层docoder的衰减率
        self.fg_token_score_predictors = nn.ModuleList([ForegroundTokenScorePredictor(hidden_dim, hidden_dim) for _ in range(num_layers)])
        # self.multi_category_score_predictor = MultiCategoryScorePredictor(hidden_dim, num_classes)
        if self.n_feat_lvl > 1:
            self.alpha = nn.Parameter(data=torch.Tensor(self.n_feat_lvl - 1), requires_grad=True)
            self.alpha.data.uniform_(-0.3, 0.3)
        else:
            self.alpha = None

    def forward(self, feats_flatten: torch.Tensor, spatial_shapes: list[list[int]], level_start_index: list, do_gather=False, **kw_args):
        """分数选择器的前向推理，

        Arguments:
            ms_feats (torch.Tensor) -- 多尺度特征图。
            ms_feats (list[str]) -- 多尺度特征图的每个特征图的名字。
        """
        bs, num_tokens, hdim = feats_flatten.shape
        focus_token_nums = max(int(num_tokens * self.token_remain_ratio), 1)
        encoder_foreground_topk = self.fgtoken_decay_ratios * focus_token_nums  # 每一级encoder中的前景token的个数

        foreground_score = []
        self.n_feat_lvl = len(level_start_index)
        for i in range(self.n_feat_lvl):  # 从最顶层的高级语义特征图开始迭代
            if i == 0:
                backbone_lvl = feats_flatten[:, level_start_index[self.n_feat_lvl - 1]:, :]  # level_start_index[self.n_feat_lvl - 1]是最顶层的特征图的开始索引
                # 经过一个maskpredictor预测这个特征图的每个token的前景分数的mask，再从[bs, hw, 1] reshape 变成 [bs, 1, h, w]
                score_prediction_lvl = self.fg_token_score_predictors[self.n_feat_lvl - i - 1](backbone_lvl).reshape(bs, 1, spatial_shapes[self.n_feat_lvl - 1][0],
                                                                                                                     spatial_shapes[self.n_feat_lvl - 1][1])
                foreground_score.append(score_prediction_lvl.view(bs, -1, 1))  # 添加到情景分数列表，形状为[bs, num_tokens, 1]
            else:
                backbone_lvl = feats_flatten[:, level_start_index[self.n_feat_lvl - i - 1]:level_start_index[self.n_feat_lvl - i - 0], :]
                up_score = self.upsamplelike((score_prediction_lvl, (spatial_shapes[self.n_feat_lvl - i - 1][0], spatial_shapes[self.n_feat_lvl - i - 1][1])))
                re_backbone_lvl = backbone_lvl.reshape(bs, spatial_shapes[self.n_feat_lvl - i - 1][0], spatial_shapes[self.n_feat_lvl - i - 1][1], -1).permute(0, 3, 1, 2)
                # 论文中的做法，以上一个顶层的特征图情景分数图与当前图做注意力乘法后，经过一个alpha调制因子，再预测当前层的分数。
                backbone_lvl = backbone_lvl + (re_backbone_lvl * up_score * self.alpha[i - 1]).permute(0, 2, 3, 1).reshape(bs, -1, hdim)
                score_prediction_lvl = self.fg_token_score_predictors[self.n_feat_lvl - i - 1](backbone_lvl).reshape(bs, 1, spatial_shapes[self.n_feat_lvl - i - 1][0],
                                                                                                                     spatial_shapes[self.n_feat_lvl - i - 1][1])
                foreground_score.append(score_prediction_lvl)

        backbone_mask_prediction = torch.cat([foreground_score[self.n_feat_lvl - i - 1].view(bs, -1, 1) for i in range(len(foreground_score))], dim=1)  # 反转链表成从低到高的特侦图前景分数顺序
        backbone_mask_prediction = backbone_mask_prediction.squeeze(-1)  # [bs, num_tokens, 1] to [bs, num_tokens]
        foreground_inds = []  # 每个encoder应该保留的token的索引
        for i in range(len(encoder_foreground_topk)):
            # 根据一个剪枝率得到保留的token，再根据cascaded_set的指定的衰减系数，选择级联encoder的每个encoder衰减后应该保留的前景token的数量
            foreground_proposal = torch.topk(backbone_mask_prediction, int(encoder_foreground_topk[i]), dim=1)[1]
            foreground_inds.append(foreground_proposal)
            
        foreground_tokens = []
        if do_gather:
            for layer_id in range(len(encoder_foreground_topk)):
                fg_token_cur_layer = torch.gather(feats_flatten, dim=1, index=foreground_inds[layer_id])
                foreground_tokens.append(fg_token_cur_layer)

        return foreground_inds, foreground_score, foreground_tokens

    def upsamplelike(self, inputs):
        src, size = inputs
        return F.interpolate(src, size, mode='bilinear', align_corners=True)

import torch.nn as nn

from .attention import CrossAttentionBlock, PositionalEncoding, SelfAttentionBlock


class LowFidelityProcessor(nn.Module):
    """LF Transformer processor for workpiece deformation features."""

    def __init__(
        self,
        cross_layers=3,
        cross_heads=4,
        cross_fea_len=64,
        self_layers=3,
        self_heads=4,
        self_fea_len=64,
    ):
        super().__init__()
        self.pos_encoding_condition = PositionalEncoding(0, cross_fea_len)
        self.pos_encoding_workpiece = PositionalEncoding(0, cross_fea_len)
        self.pos_encoding_lf = PositionalEncoding(0, self_fea_len)
        self.cross_attention = nn.ModuleList(
            [
                CrossAttentionBlock(
                    dropout=0,
                    num_heads=cross_heads,
                    feature_dims=cross_fea_len,
                )
                for _ in range(cross_layers)
            ]
        )
        self.self_attention = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dropout=0,
                    num_heads=self_heads,
                    feature_dims=self_fea_len,
                )
                for _ in range(self_layers)
            ]
        )

    def forward(self, workpiece_feature, external_condition):
        condition_feature = self.pos_encoding_condition(external_condition)
        workpiece_feature = self.pos_encoding_workpiece(workpiece_feature)
        for cross_attention in self.cross_attention:
            workpiece_feature = cross_attention(condition_feature, workpiece_feature)
        workpiece_feature = self.pos_encoding_lf(workpiece_feature)
        for self_attention in self.self_attention:
            workpiece_feature = self_attention(workpiece_feature)
        return workpiece_feature

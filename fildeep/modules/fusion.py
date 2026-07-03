import torch
import torch.nn as nn


class WorkpieceRepresentationFusionEncoder(nn.Module):
    """WRFE: fuse cross-section and workpiece characteristic-line features."""

    def __init__(self, cl_dim=64, cs_dim=512):
        super().__init__()
        self.fc = nn.Linear(cs_dim, cl_dim)

    def forward(self, line_feature, section_feature):
        batch_size = line_feature.size(0)
        section_feature = section_feature.reshape(batch_size, 1, section_feature.shape[1])
        section_feature = self.fc(section_feature)
        return line_feature + section_feature


class ExternalConditionFusionEncoder(nn.Module):
    """ECFE: fuse motion-parameter and mold characteristic-line features."""

    def __init__(self, seq_length=60, emb_dim=64):
        super().__init__()
        self.seq_length = seq_length
        self.emb_dim = emb_dim
        self.fusion_fc = nn.Linear(emb_dim * 2, emb_dim)

    def forward(self, motion_feature, mold_feature):
        return self.fusion_fc(torch.cat((motion_feature, mold_feature), dim=2))

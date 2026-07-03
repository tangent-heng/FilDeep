import torch.nn as nn

from .modules.attention import AttentionEnabledCrossFidelityProcessor
from .modules.decoders import CharacteristicLineDecoder, CrossSectionDecoder
from .modules.encoders import (
    CharacteristicLineEncoder,
    CrossSectionEncoder,
    MotionParameterEncoder,
)
from .modules.fusion import (
    ExternalConditionFusionEncoder,
    WorkpieceRepresentationFusionEncoder,
)
from .modules.processors import LowFidelityProcessor


class TransformerBackbone(nn.Module):
    """Shared encoder-processor-decoder backbone from the FilDeep paper."""

    def __init__(
        self,
        input_dim=3,
        input_length=300,
        seq_length=60,
        emb_dim=64,
        output_length=300,
        cross_layers=3,
        cross_heads=4,
        cross_fea_len=64,
        self_layers=3,
        self_heads=4,
        self_fea_len=64,
        motion_degrees=6,
    ):
        super().__init__()
        self.workpiece_cle = CharacteristicLineEncoder(
            dim=input_dim,
            input_length=input_length,
            seq_length=seq_length,
            emb_dim=emb_dim,
        )
        self.mold_cle = CharacteristicLineEncoder(
            dim=input_dim,
            input_length=input_length,
            seq_length=seq_length,
            emb_dim=emb_dim,
        )
        self.cse = CrossSectionEncoder()
        self.csd = CrossSectionDecoder()
        self.mpe = MotionParameterEncoder(
            seq_length=seq_length,
            emb_dim=emb_dim,
            motion_degrees=motion_degrees,
        )
        self.wrfe = WorkpieceRepresentationFusionEncoder(cl_dim=emb_dim)
        self.ecfe = ExternalConditionFusionEncoder(seq_length=seq_length, emb_dim=emb_dim)
        self.lf_processor = LowFidelityProcessor(
            cross_layers=cross_layers,
            cross_heads=cross_heads,
            cross_fea_len=cross_fea_len,
            self_layers=self_layers,
            self_heads=self_heads,
            self_fea_len=self_fea_len,
        )
        self.cld = CharacteristicLineDecoder(
            dim=input_dim,
            seq_length=seq_length,
            emb_dim=emb_dim,
            output_length=output_length,
        )

    def encode(self, strip, mold, section, motion_params):
        strip_feature = self.workpiece_cle(strip)
        mold_feature = self.mold_cle(mold)
        section_feature = self.cse(section)
        motion_feature = self.mpe(motion_params)
        recovered_section = self.csd(section_feature)

        workpiece_feature = self.wrfe(strip_feature, section_feature)
        external_condition = self.ecfe(motion_feature, mold_feature)
        return workpiece_feature, external_condition, recovered_section

    def forward(self, strip, mold, section, motion_params):
        workpiece_feature, external_condition, recovered_section = self.encode(
            strip, mold, section, motion_params
        )
        lf_feature = self.lf_processor(workpiece_feature, external_condition)
        final_line = self.cld(lf_feature)
        return recovered_section, final_line


class FilDeep(nn.Module):
    """Multi-fidelity FilDeep model with ACF high-fidelity processor."""

    def __init__(
        self,
        input_dim=3,
        input_length=300,
        seq_length=60,
        emb_dim=64,
        output_length=300,
        cross_layers=3,
        cross_heads=4,
        cross_fea_len=64,
        self_layers=3,
        self_heads=4,
        self_fea_len=64,
        motion_degrees=6,
        acf_layers=3,
        acf_heads=4,
        acf_fea_len=64,
    ):
        super().__init__()
        self.transformer = TransformerBackbone(
            input_dim=input_dim,
            input_length=input_length,
            seq_length=seq_length,
            emb_dim=emb_dim,
            output_length=output_length,
            cross_layers=cross_layers,
            cross_heads=cross_heads,
            cross_fea_len=cross_fea_len,
            self_layers=self_layers,
            self_heads=self_heads,
            self_fea_len=self_fea_len,
            motion_degrees=motion_degrees,
        )
        self.hf_processor = AttentionEnabledCrossFidelityProcessor(
            emb_dim=emb_dim,
            acf_layers=acf_layers,
            acf_heads=acf_heads,
            acf_fea_len=acf_fea_len,
        )

    def forward(self, strip, mold, section, motion_params, fidelity=True):
        if not fidelity:
            return self.transformer(strip, mold, section, motion_params)

        workpiece_feature, external_condition, _ = self.transformer.encode(
            strip, mold, section, motion_params
        )
        lf_feature = self.transformer.lf_processor(workpiece_feature, external_condition)
        hf_feature = self.hf_processor(lf_feature, external_condition)
        return self.transformer.cld(hf_feature)

    def freeze_shared_modules(self):
        for parameter in self.transformer.parameters():
            parameter.requires_grad = False

    def thaw_shared_modules(self):
        for parameter in self.transformer.parameters():
            parameter.requires_grad = True

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, dropout, emb_dim=64, seq_length=60):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.pos_embedding = nn.Parameter(
            torch.arange(1, seq_length + 1, 1)[None, :, None] / emb_dim,
            requires_grad=True,
        )

    def forward(self, tokens):
        return self.dropout(tokens + self.pos_embedding.to(tokens.device))


class DotProductAttention(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values):
        dim = queries.size(-1)
        attention_weights = nn.functional.softmax(
            torch.bmm(queries, keys.transpose(1, 2)) / math.sqrt(dim),
            dim=-1,
        )
        return torch.bmm(self.dropout(attention_weights), values)


def transpose_qkv(tokens, num_heads):
    tokens = tokens.reshape(tokens.shape[0], tokens.shape[1], num_heads, -1)
    tokens = tokens.permute(0, 2, 1, 3)
    return tokens.reshape(-1, tokens.shape[2], tokens.shape[3])


def transpose_output(tokens, num_heads):
    tokens = tokens.reshape(-1, num_heads, tokens.shape[1], tokens.shape[2])
    tokens = tokens.permute(0, 2, 1, 3)
    return tokens.reshape(tokens.shape[0], tokens.shape[1], -1)


class MultiHeadAttention(nn.Module):
    def __init__(self, feature_dims=64, num_heads=4, dropout=0, bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.attention = DotProductAttention(dropout)
        self.W_q = nn.Linear(feature_dims, feature_dims, bias=bias)
        self.W_k = nn.Linear(feature_dims, feature_dims, bias=bias)
        self.W_v = nn.Linear(feature_dims, feature_dims, bias=bias)
        self.W_o = nn.Linear(feature_dims, feature_dims, bias=bias)

    def forward(self, query, key, value):
        queries = transpose_qkv(self.W_q(query), self.num_heads)
        keys = transpose_qkv(self.W_k(key), self.num_heads)
        values = transpose_qkv(self.W_v(value), self.num_heads)
        output = self.attention(queries, keys, values)
        return self.W_o(transpose_output(output, self.num_heads))


class AddNorm(nn.Module):
    def __init__(self, normalized_shape, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(normalized_shape)

    def forward(self, residual, update):
        return self.ln(self.dropout(update) + residual)


class PositionWiseFFN(nn.Module):
    def __init__(self, feature_dims=64, hidden_dims=64, activation="relu"):
        super().__init__()
        self.dense1 = nn.Linear(feature_dims, hidden_dims)
        self.activate = nn.ReLU() if activation == "relu" else nn.GELU()
        self.dense2 = nn.Linear(hidden_dims, feature_dims)

    def forward(self, tokens):
        return self.dense2(self.activate(self.dense1(tokens)))


class CrossAttentionBlock(nn.Module):
    def __init__(self, dropout=0, num_heads=4, feature_dims=64, bias=False):
        super().__init__()
        self.attention = MultiHeadAttention(feature_dims, num_heads, dropout, bias)
        self.add_norm = AddNorm(feature_dims, dropout)
        self.fc = PositionWiseFFN(feature_dims, feature_dims * num_heads // 2)
        self.add_norm_fc = AddNorm(feature_dims, dropout)

    def forward(self, condition_feature, workpiece_feature):
        workpiece_feature = self.add_norm(
            workpiece_feature,
            self.attention(condition_feature, workpiece_feature, workpiece_feature),
        )
        return self.add_norm_fc(workpiece_feature, self.fc(workpiece_feature))


class SelfAttentionBlock(nn.Module):
    def __init__(self, dropout=0, num_heads=4, feature_dims=64, bias=False):
        super().__init__()
        self.attention = MultiHeadAttention(feature_dims, num_heads, dropout, bias)
        self.add_norm = AddNorm(feature_dims, dropout)
        self.fc = PositionWiseFFN(feature_dims, feature_dims * num_heads // 2)
        self.add_norm_fc = AddNorm(feature_dims, dropout)

    def forward(self, workpiece_feature):
        workpiece_feature = self.add_norm(
            workpiece_feature,
            self.attention(workpiece_feature, workpiece_feature, workpiece_feature),
        )
        return self.add_norm_fc(workpiece_feature, self.fc(workpiece_feature))


class AttentionEnabledCrossFidelityBlock(nn.Module):
    """ACF block: MCA, MSA, and FFN with residual layer normalization."""

    def __init__(self, dropout=0, num_heads=4, feature_dims=64, bias=False):
        super().__init__()
        self.attention_cross = MultiHeadAttention(feature_dims, num_heads, dropout, bias)
        self.attention_self = MultiHeadAttention(feature_dims, num_heads, dropout, bias)
        self.add_norm = AddNorm(feature_dims, dropout)
        self.fc = PositionWiseFFN(feature_dims, feature_dims * num_heads // 2)
        self.add_norm_fc = AddNorm(feature_dims, dropout)

    def forward(self, lf_feature, external_condition):
        hf_feature = self.add_norm(
            lf_feature,
            self.attention_cross(external_condition, lf_feature, lf_feature),
        )
        hf_feature = self.add_norm(
            hf_feature,
            self.attention_self(hf_feature, hf_feature, hf_feature),
        )
        return self.add_norm_fc(hf_feature, self.fc(hf_feature))


class AttentionEnabledCrossFidelityProcessor(nn.Module):
    """HF processor composed of stacked ACF blocks plus LF-to-HF residual."""

    def __init__(self, emb_dim=64, acf_layers=3, acf_heads=4, acf_fea_len=64):
        super().__init__()
        self.pos_encoding_condition = PositionalEncoding(0, acf_fea_len)
        self.pos_encoding_lf = PositionalEncoding(0, acf_fea_len)
        self.acf_layers = nn.ModuleList(
            [
                AttentionEnabledCrossFidelityBlock(
                    dropout=0,
                    num_heads=acf_heads,
                    feature_dims=acf_fea_len,
                )
                for _ in range(acf_layers)
            ]
        )
        self.lf_to_hf_residual_norm = AddNorm(emb_dim, 0)

    def forward(self, lf_feature, external_condition):
        encoded_condition = self.pos_encoding_condition(external_condition)
        hf_feature = self.pos_encoding_lf(lf_feature)
        residual = lf_feature
        for acf_layer in self.acf_layers:
            hf_feature = acf_layer(hf_feature, encoded_condition)
        return self.lf_to_hf_residual_norm(residual, hf_feature)

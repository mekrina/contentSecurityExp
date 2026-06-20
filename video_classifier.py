import numpy as np
import torch
from torch import nn


def build_alignment_features(similarity_matrix):
    """Build per-frame audio-visual consistency features from cosine similarities.

    Args:
        similarity_matrix: Array with shape [T, 2 * vshift + 1]. Each row stores
            cosine similarities between one visual frame and neighboring audio
            frames under different offsets.

    Returns:
        np.ndarray with shape [T, W + 5], where W is the offset-window size.
    """
    similarities = np.asarray(similarity_matrix, dtype=np.float32)
    if similarities.ndim != 2:
        raise ValueError(
            f"similarity_matrix must have shape [T, W], got {similarities.shape}"
        )
    if similarities.shape[1] == 0:
        raise ValueError("similarity_matrix must contain at least one offset column")

    similarities = np.nan_to_num(similarities, nan=0.0, posinf=1.0, neginf=-1.0)
    center_index = similarities.shape[1] // 2
    max_similarity = similarities.max(axis=1, keepdims=True)
    best_offset_index = similarities.argmax(axis=1).astype(np.float32)
    if center_index > 0:
        best_offset = (best_offset_index - center_index) / float(center_index)
    else:
        best_offset = np.zeros_like(best_offset_index)
    best_offset = best_offset[:, None]
    mean_similarity = similarities.mean(axis=1, keepdims=True)
    std_similarity = similarities.std(axis=1, keepdims=True)
    center_similarity = similarities[:, center_index : center_index + 1]

    features = np.concatenate(
        [
            similarities,
            max_similarity,
            best_offset,
            mean_similarity,
            std_similarity,
            center_similarity,
        ],
        axis=1,
    )
    return features.astype(np.float32, copy=False)


def alignment_feature_dim(vshift):
    return 2 * vshift + 1 + 5


def pad_feature_tensors(feature_tensors):
    """Pad variable-length feature tensors.

    Args:
        feature_tensors: list of tensors with shape [T, F].

    Returns:
        padded_features: [B, max_T, F]
        valid_mask: [B, max_T], True for real frames and False for padding.
        lengths: [B]
    """
    if len(feature_tensors) == 0:
        raise ValueError("feature_tensors must not be empty")

    feature_dim = feature_tensors[0].shape[-1]
    lengths = torch.tensor([x.shape[0] for x in feature_tensors], dtype=torch.long)
    max_length = int(lengths.max().item())
    if max_length <= 0:
        raise ValueError("all feature tensors are empty")

    batch_size = len(feature_tensors)
    dtype = feature_tensors[0].dtype
    device = feature_tensors[0].device
    padded = torch.zeros(batch_size, max_length, feature_dim, dtype=dtype, device=device)
    valid_mask = torch.zeros(batch_size, max_length, dtype=torch.bool, device=device)

    for index, features in enumerate(feature_tensors):
        if features.ndim != 2:
            raise ValueError(f"features must have shape [T, F], got {features.shape}")
        if features.shape[-1] != feature_dim:
            raise ValueError(
                f"all feature tensors must share feature dim {feature_dim}, "
                f"got {features.shape[-1]}"
            )
        length = features.shape[0]
        if length == 0:
            continue
        padded[index, :length] = features
        valid_mask[index, :length] = True

    return padded, valid_mask, lengths


class AlignmentVideoClassifier(nn.Module):
    """Lightweight video-level classifier over audio-visual alignment features."""

    def __init__(self, input_dim, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)

        self.input_norm = nn.LayerNorm(self.input_dim)
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(self.input_dim, self.hidden_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Conv1d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        attention_hidden_dim = max(self.hidden_dim // 2, 1)
        self.attention = nn.Sequential(
            nn.Linear(self.hidden_dim, attention_hidden_dim),
            nn.Tanh(),
            nn.Linear(attention_hidden_dim, 1),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.hidden_dim * 3),
            nn.Linear(self.hidden_dim * 3, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, 1),
        )

    def get_config(self):
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
        }

    def forward(self, features, valid_mask=None):
        if features.ndim != 3:
            raise ValueError(f"features must have shape [B, T, F], got {features.shape}")
        if features.shape[-1] != self.input_dim:
            raise ValueError(
                f"expected feature dim {self.input_dim}, got {features.shape[-1]}"
            )

        if valid_mask is None:
            valid_mask = torch.ones(
                features.shape[:2], dtype=torch.bool, device=features.device
            )
        else:
            valid_mask = valid_mask.to(device=features.device, dtype=torch.bool)

        encoded = self.input_norm(features)
        encoded = self.temporal_encoder(encoded.transpose(1, 2)).transpose(1, 2)

        mask = valid_mask.unsqueeze(-1)
        mask_float = mask.to(dtype=encoded.dtype)
        lengths = mask_float.sum(dim=1).clamp_min(1.0)
        mean_pool = (encoded * mask_float).sum(dim=1) / lengths

        min_value = torch.finfo(encoded.dtype).min
        masked_encoded = encoded.masked_fill(~mask, min_value)
        max_pool = masked_encoded.max(dim=1).values

        attention_logits = self.attention(encoded).squeeze(-1)
        attention_logits = attention_logits.masked_fill(~valid_mask, min_value)
        attention_weights = torch.softmax(attention_logits, dim=1)
        attention_pool = (encoded * attention_weights.unsqueeze(-1)).sum(dim=1)

        pooled = torch.cat([mean_pool, max_pool, attention_pool], dim=-1)
        logits = self.classifier(pooled).squeeze(-1)
        return logits


def load_alignment_classifier(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    config = checkpoint.get("model_config")
    if config is None:
        input_weight = state_dict.get("input_norm.weight")
        conv_weight = state_dict.get("temporal_encoder.0.weight")
        if input_weight is None or conv_weight is None:
            raise ValueError(
                "classifier checkpoint must contain model_config or a compatible state_dict"
            )
        config = {
            "input_dim": int(input_weight.numel()),
            "hidden_dim": int(conv_weight.shape[0]),
            "dropout": 0.2,
        }

    model = AlignmentVideoClassifier(**config)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, checkpoint

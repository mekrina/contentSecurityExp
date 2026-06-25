import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def _build_similarity_features(similarity_matrix):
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


def build_alignment_features(visual_features, audio_features, similarity_matrix):
    """Build per-frame alignment features by concatenating visual/audio and similarity features.

    Args:
        visual_features: Array with shape [T, D_v].
        audio_features: Array with shape [T, D_a].
        similarity_matrix: Array with shape [T, 2*vshift+1].

    Returns:
        np.ndarray with shape [T, D_v + D_a + 2*vshift + 6].
    """
    visual_features = np.asarray(visual_features, dtype=np.float32)
    audio_features = np.asarray(audio_features, dtype=np.float32)
    if visual_features.ndim != 2:
        raise ValueError(
            f"visual_features must have shape [T, D_v], got {visual_features.shape}"
        )
    if audio_features.ndim != 2:
        raise ValueError(
            f"audio_features must have shape [T, D_a], got {audio_features.shape}"
        )
    if visual_features.shape[0] != audio_features.shape[0]:
        raise ValueError(
            "visual_features and audio_features must have the same length "
            f"for frame-wise concatenation, got {visual_features.shape[0]} and {audio_features.shape[0]}"
        )

    frame_features = np.concatenate([visual_features, audio_features], axis=1)
    similarity_features = _build_similarity_features(similarity_matrix)
    if similarity_features.shape[0] != frame_features.shape[0]:
        raise ValueError(
            "similarity_matrix must have the same number of frames as visual/audio features"
            f" got {similarity_features.shape[0]} and {frame_features.shape[0]}"
        )

    features = np.concatenate([frame_features, similarity_features], axis=1)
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


def pool_frames_to_segments(features, valid_mask=None, segment_frames=4):
    """Average-pool frame features into pseudo-phoneme segments.

    Args:
        features: Tensor with shape [B, T, F].
        valid_mask: Optional bool tensor with shape [B, T].
        segment_frames: Number of consecutive frames per pseudo-phoneme unit.

    Returns:
        segment_features: [B, K, F]
        segment_mask: [B, K], True for non-empty segments.
    """
    if features.ndim != 3:
        raise ValueError(f"features must have shape [B, T, F], got {features.shape}")
    if segment_frames <= 0:
        raise ValueError("segment_frames must be positive")

    batch_size, frame_count, feature_dim = features.shape
    if valid_mask is None:
        valid_mask = torch.ones(
            batch_size, frame_count, dtype=torch.bool, device=features.device
        )
    else:
        valid_mask = valid_mask.to(device=features.device, dtype=torch.bool)

    segment_count = (frame_count + segment_frames - 1) // segment_frames
    padded_frame_count = segment_count * segment_frames
    pad_count = padded_frame_count - frame_count
    if pad_count > 0:
        feature_pad = features.new_zeros(batch_size, pad_count, feature_dim)
        mask_pad = torch.zeros(batch_size, pad_count, dtype=torch.bool, device=features.device)
        features = torch.cat([features, feature_pad], dim=1)
        valid_mask = torch.cat([valid_mask, mask_pad], dim=1)

    features = features.view(batch_size, segment_count, segment_frames, feature_dim)
    valid_mask = valid_mask.view(batch_size, segment_count, segment_frames)
    mask_float = valid_mask.unsqueeze(-1).to(dtype=features.dtype)
    counts = mask_float.sum(dim=2).clamp_min(1.0)
    segment_features = (features * mask_float).sum(dim=2) / counts
    segment_mask = valid_mask.any(dim=2)
    segment_features = segment_features * segment_mask.unsqueeze(-1).to(segment_features.dtype)
    return segment_features, segment_mask


def pool_frames_by_boundaries(
    features, valid_mask=None, segment_boundaries=None, fallback_segment_frames=4
):
    """Average-pool frame features by externally supplied phoneme boundaries.

    Args:
        features: [B, T, F]
        valid_mask: optional [B, T]
        segment_boundaries: list of tensors/arrays, each with shape [K, 2],
            storing [start_index, end_index) feature boundaries.

    Returns:
        segment_features: [B, max_K, F]
        segment_mask: [B, max_K]
    """
    if features.ndim != 3:
        raise ValueError(f"features must have shape [B, T, F], got {features.shape}")
    if segment_boundaries is None:
        raise ValueError("segment_boundaries must be provided")
    if fallback_segment_frames <= 0:
        raise ValueError("fallback_segment_frames must be positive")

    batch_size, frame_count, feature_dim = features.shape
    if len(segment_boundaries) != batch_size:
        raise ValueError(
            f"expected {batch_size} boundary tensors, got {len(segment_boundaries)}"
        )
    if valid_mask is None:
        valid_mask = torch.ones(
            batch_size, frame_count, dtype=torch.bool, device=features.device
        )
    else:
        valid_mask = valid_mask.to(device=features.device, dtype=torch.bool)

    cleaned_boundaries = []
    max_segments = 0
    for batch_index, boundaries in enumerate(segment_boundaries):
        if boundaries is None:
            boundaries = torch.empty(0, 2, dtype=torch.long, device=features.device)
        elif not torch.is_tensor(boundaries):
            boundaries = torch.as_tensor(
                boundaries, dtype=torch.long, device=features.device
            )
        else:
            boundaries = boundaries.to(device=features.device, dtype=torch.long)
        if boundaries.numel() == 0:
            boundaries = boundaries.reshape(0, 2)
        if boundaries.ndim != 2 or boundaries.shape[-1] != 2:
            raise ValueError(f"boundaries must have shape [K, 2], got {boundaries.shape}")
        starts = boundaries[:, 0].clamp(0, max(frame_count - 1, 0))
        ends = boundaries[:, 1].clamp(1, frame_count)
        keep = ends > starts
        boundaries = (
            torch.stack([starts[keep], ends[keep]], dim=-1)
            if keep.any()
            else boundaries.new_empty(0, 2)
        )
        if boundaries.shape[0] == 0:
            valid_length = int(valid_mask[batch_index].sum().item())
            if valid_length > 0:
                starts = torch.arange(
                    0,
                    valid_length,
                    fallback_segment_frames,
                    dtype=torch.long,
                    device=features.device,
                )
                ends = (starts + fallback_segment_frames).clamp(max=valid_length)
                boundaries = torch.stack([starts, ends], dim=-1)
        cleaned_boundaries.append(boundaries)
        max_segments = max(max_segments, int(boundaries.shape[0]))

    if max_segments == 0:
        return pool_frames_to_segments(
            features, valid_mask=valid_mask, segment_frames=fallback_segment_frames
        )

    segment_features = features.new_zeros(batch_size, max_segments, feature_dim)
    segment_mask = torch.zeros(
        batch_size, max_segments, dtype=torch.bool, device=features.device
    )
    for batch_index, boundaries in enumerate(cleaned_boundaries):
        for segment_index, (start, end) in enumerate(boundaries.tolist()):
            frame_slice = features[batch_index, start:end]
            mask_slice = valid_mask[batch_index, start:end]
            if frame_slice.numel() == 0 or not mask_slice.any():
                continue
            weights = mask_slice.to(dtype=features.dtype).unsqueeze(-1)
            segment_features[batch_index, segment_index] = (frame_slice * weights).sum(
                dim=0
            ) / weights.sum().clamp_min(1.0)
            segment_mask[batch_index, segment_index] = True
    return segment_features, segment_mask


class LocalGraphAttentionLayer(nn.Module):
    """Local-window graph attention over pseudo-phoneme nodes."""

    def __init__(self, hidden_dim, num_heads=4, window_size=2, dropout=0.2):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.window_size = int(window_size)
        self.dropout = float(dropout)

        self.attention = nn.MultiheadAttention(
            self.hidden_dim,
            self.num_heads,
            dropout=self.dropout,
            batch_first=True,
        )
        self.dropout_layer = nn.Dropout(self.dropout)
        self.norm_attention = nn.LayerNorm(self.hidden_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim * 4, self.hidden_dim),
        )
        self.norm_feed_forward = nn.LayerNorm(self.hidden_dim)

    def _local_attention_mask(self, length, device):
        positions = torch.arange(length, device=device)
        distance = (positions[:, None] - positions[None, :]).abs()
        return distance > self.window_size

    def forward(self, features, valid_mask=None):
        if valid_mask is None:
            valid_mask = torch.ones(
                features.shape[:2], dtype=torch.bool, device=features.device
            )
        else:
            valid_mask = valid_mask.to(device=features.device, dtype=torch.bool)

        batch_size, length = features.shape[:2]
        local_mask = self._local_attention_mask(length, features.device)
        attention_mask = local_mask.unsqueeze(0).expand(batch_size, -1, -1)
        attention_mask = attention_mask | ~valid_mask.unsqueeze(1)
        attention_mask = torch.where(
            valid_mask.unsqueeze(-1), attention_mask, torch.zeros_like(attention_mask)
        )
        attention_mask = attention_mask.repeat_interleave(self.num_heads, dim=0)
        attended, _ = self.attention(
            features,
            features,
            features,
            attn_mask=attention_mask,
            need_weights=False,
        )
        features = self.norm_attention(features + self.dropout_layer(attended))
        updated = self.feed_forward(features)
        features = self.norm_feed_forward(features + self.dropout_layer(updated))
        features = features * valid_mask.unsqueeze(-1).to(dtype=features.dtype)
        return features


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

    def forward(self, features, valid_mask=None, segment_boundaries=None):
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


class PhonemeGraphVideoClassifier(nn.Module):
    """Pseudo-phoneme graph attention classifier for video-level detection."""

    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        segment_frames=4,
        gat_window=2,
        gat_heads=4,
        gat_layers=2,
        lstm_hidden_dim=128,
        dropout=0.2,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.segment_frames = int(segment_frames)
        self.gat_window = int(gat_window)
        self.gat_heads = int(gat_heads)
        self.gat_layers = int(gat_layers)
        self.lstm_hidden_dim = int(lstm_hidden_dim)
        self.dropout = float(dropout)

        self.input_norm = nn.LayerNorm(self.input_dim)
        self.input_projection = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.graph_layers = nn.ModuleList(
            [
                LocalGraphAttentionLayer(
                    hidden_dim=self.hidden_dim,
                    num_heads=self.gat_heads,
                    window_size=self.gat_window,
                    dropout=self.dropout,
                )
                for _ in range(self.gat_layers)
            ]
        )
        self.temporal_encoder = nn.LSTM(
            input_size=self.hidden_dim,
            hidden_size=self.lstm_hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        temporal_dim = self.lstm_hidden_dim * 2
        attention_hidden_dim = max(temporal_dim // 2, 1)
        self.attention = nn.Sequential(
            nn.Linear(temporal_dim, attention_hidden_dim),
            nn.Tanh(),
            nn.Linear(attention_hidden_dim, 1),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(temporal_dim * 3),
            nn.Linear(temporal_dim * 3, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, 1),
        )

    def get_config(self):
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "segment_frames": self.segment_frames,
            "gat_window": self.gat_window,
            "gat_heads": self.gat_heads,
            "gat_layers": self.gat_layers,
            "lstm_hidden_dim": self.lstm_hidden_dim,
            "dropout": self.dropout,
        }

    def _masked_pool(self, features, valid_mask):
        mask = valid_mask.unsqueeze(-1)
        mask_float = mask.to(dtype=features.dtype)
        lengths = mask_float.sum(dim=1).clamp_min(1.0)
        mean_pool = (features * mask_float).sum(dim=1) / lengths

        min_value = torch.finfo(features.dtype).min
        masked_features = features.masked_fill(~mask, min_value)
        max_pool = masked_features.max(dim=1).values

        attention_logits = self.attention(features).squeeze(-1)
        attention_logits = attention_logits.masked_fill(~valid_mask, min_value)
        attention_weights = torch.softmax(attention_logits, dim=1)
        attention_pool = (features * attention_weights.unsqueeze(-1)).sum(dim=1)
        return torch.cat([mean_pool, max_pool, attention_pool], dim=-1)

    def forward(self, features, valid_mask=None, segment_boundaries=None):
        if features.ndim != 3:
            raise ValueError(f"features must have shape [B, T, F], got {features.shape}")
        if features.shape[-1] != self.input_dim:
            raise ValueError(
                f"expected feature dim {self.input_dim}, got {features.shape[-1]}"
            )

        if segment_boundaries is None:
            segments, segment_mask = pool_frames_to_segments(
                features, valid_mask=valid_mask, segment_frames=self.segment_frames
            )
        else:
            segments, segment_mask = pool_frames_by_boundaries(
                features,
                valid_mask=valid_mask,
                segment_boundaries=segment_boundaries,
                fallback_segment_frames=self.segment_frames,
            )
        encoded = self.input_projection(self.input_norm(segments))
        encoded = encoded * segment_mask.unsqueeze(-1).to(dtype=encoded.dtype)
        for graph_layer in self.graph_layers:
            encoded = graph_layer(encoded, segment_mask)

        lengths = segment_mask.sum(dim=1).clamp_min(1).detach().cpu()
        packed = pack_padded_sequence(
            encoded, lengths, batch_first=True, enforce_sorted=False
        )
        packed_output, _ = self.temporal_encoder(packed)
        encoded, _ = pad_packed_sequence(
            packed_output, batch_first=True, total_length=segment_mask.shape[1]
        )
        encoded = encoded * segment_mask.unsqueeze(-1).to(dtype=encoded.dtype)

        pooled = self._masked_pool(encoded, segment_mask)
        logits = self.classifier(pooled).squeeze(-1)
        return logits


def load_alignment_classifier(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    config = checkpoint.get("model_config")
    model_type = checkpoint.get("model_type", "alignment")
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
        model_type = "alignment"

    if model_type in ("phoneme_graph", "phoneme_graph_no_gat"):
        model = PhonemeGraphVideoClassifier(**config)
    elif model_type == "alignment":
        model = AlignmentVideoClassifier(**config)
    else:
        raise ValueError(f"unsupported classifier model_type: {model_type}")
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, checkpoint

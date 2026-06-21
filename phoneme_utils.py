import json
from pathlib import Path

import numpy as np
import soundfile as sf


def find_phoneme_alignment_path(phoneme_dir, relative_path):
    """Return the expected phoneme-alignment JSON path for a sample."""
    if phoneme_dir is None:
        return None
    relative_path = Path(relative_path)
    return Path(phoneme_dir) / relative_path.parent / f"{relative_path.stem}_phoneme_alignment.json"


def load_phoneme_alignment(phoneme_path):
    with open(phoneme_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    alignments = data.get("alignments") or []
    phoneme_ids = data.get("phoneme_ids") or []
    if len(alignments) != len(phoneme_ids):
        raise ValueError(
            f"phoneme alignment length mismatch: {len(alignments)} vs {len(phoneme_ids)}"
        )
    return alignments, phoneme_ids


def get_audio_duration(audio_path):
    info = sf.info(str(audio_path))
    return float(info.frames) / float(info.samplerate)


def phoneme_alignments_to_feature_boundaries(alignments, feature_count, duration=None):
    """Map second-level phoneme alignments to feature-index boundaries.

    CoSyP pools frame/fused features within each phoneme segment. In this project
    the alignment feature length can differ slightly from raw video frames, so we
    map seconds to feature indices by the sample duration and clamp to valid range.
    """
    if feature_count <= 0:
        return np.zeros((0, 2), dtype=np.int64)

    raw_alignments = []
    max_end = 0.0
    for item in alignments:
        if len(item) < 2:
            continue
        start, end = float(item[0]), float(item[1])
        if end <= start:
            continue
        raw_alignments.append((max(start, 0.0), end))
        max_end = max(max_end, end)

    if not raw_alignments:
        return np.zeros((0, 2), dtype=np.int64)

    if duration is None or duration <= 0:
        duration = max_end
    duration = max(float(duration), 1e-6)

    valid_alignments = []
    for start, end in raw_alignments:
        if start >= duration:
            continue
        end = min(end, duration)
        if end <= start:
            continue
        valid_alignments.append((start, end))

    if not valid_alignments:
        return np.zeros((0, 2), dtype=np.int64)

    boundaries = []
    for start, end in valid_alignments:
        start_index = int(np.floor(start / duration * feature_count))
        end_index = int(np.ceil(end / duration * feature_count))
        start_index = int(np.clip(start_index, 0, feature_count - 1))
        end_index = int(np.clip(end_index, start_index + 1, feature_count))
        boundaries.append((start_index, end_index))

    return np.asarray(boundaries, dtype=np.int64)


def load_phoneme_boundaries_for_sample(
    phoneme_dir, relative_path, feature_count, duration=None
):
    phoneme_path = find_phoneme_alignment_path(phoneme_dir, relative_path)
    if phoneme_path is None or not phoneme_path.exists():
        return None
    alignments, _ = load_phoneme_alignment(phoneme_path)
    boundaries = phoneme_alignments_to_feature_boundaries(
        alignments, feature_count=feature_count, duration=duration
    )
    if len(boundaries) == 0:
        return None
    return boundaries

import argparse
import hashlib
import os
import os.path as osp
import random

import numpy as np
import torch
from sklearn import metrics
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import evaluate
from phoneme_utils import get_audio_duration, load_phoneme_boundaries_for_sample
from video_classifier import (
    AlignmentVideoClassifier,
    PhonemeGraphVideoClassifier,
    pad_feature_tensors,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cache_key(relative_path, max_length, vshift):
    raw_key = f"{relative_path}|max_length={max_length}|vshift={vshift}"
    return hashlib.sha1(raw_key.encode("utf-8")).hexdigest()


def get_media_paths(video_root, mouth_dir, relative_path):
    video_path = osp.join(video_root, relative_path)
    mouth_roi_path = video_path.replace(video_root, mouth_dir)
    wav_path = mouth_roi_path.replace('.mp4', '.wav')
    return video_path, mouth_roi_path, wav_path


def get_cache_path(cache_dir, relative_path, max_length, vshift):
    return osp.join(cache_dir, cache_key(relative_path, max_length, vshift) + ".npz")


def ensure_alignment_cache(
    sample,
    video_root,
    mouth_dir,
    cache_dir,
    max_length,
    vshift,
    phoneme_dir=None,
    overwrite_cache=False,
):
    relative_path, label = sample
    cache_path = get_cache_path(cache_dir, relative_path, max_length, vshift)
    if osp.exists(cache_path) and not overwrite_cache:
        if phoneme_dir:
            try:
                with np.load(cache_path, allow_pickle=False) as data:
                    if (
                        "phoneme_boundaries" in data
                        and len(data["phoneme_boundaries"]) > 0
                    ):
                        return cache_path
            except Exception:
                pass
        else:
            return cache_path

    _, mouth_roi_path, wav_path = get_media_paths(video_root, mouth_dir, relative_path)
    if not (osp.exists(mouth_roi_path) and osp.exists(wav_path)):
        return None

    features = evaluate.extract_alignment_features(
        mouth_roi_path, wav_path, max_length=max_length, vshift=vshift
    )
    if features.shape[0] == 0:
        return None

    phoneme_boundaries = None
    if phoneme_dir:
        duration = min(get_audio_duration(wav_path), float(max_length))
        phoneme_boundaries = load_phoneme_boundaries_for_sample(
            phoneme_dir,
            relative_path,
            feature_count=features.shape[0],
            duration=duration,
        )
        if phoneme_boundaries is None:
            return None

    os.makedirs(cache_dir, exist_ok=True)
    payload = {
        "features": features.astype(np.float32, copy=False),
        "label": np.asarray(label, dtype=np.int64),
        "relative_path": np.asarray(relative_path),
    }
    if phoneme_boundaries is not None:
        payload["phoneme_boundaries"] = phoneme_boundaries.astype(np.int64, copy=False)
    np.savez_compressed(cache_path, **payload)
    return cache_path


def build_cached_records(
    samples,
    video_root,
    mouth_dir,
    cache_dir,
    max_length,
    vshift,
    phoneme_dir=None,
    overwrite_cache=False,
):
    records = []
    missing = 0
    for sample in tqdm(samples, desc="Caching alignment features"):
        cache_path = ensure_alignment_cache(
            sample,
            video_root=video_root,
            mouth_dir=mouth_dir,
            cache_dir=cache_dir,
            max_length=max_length,
            vshift=vshift,
            phoneme_dir=phoneme_dir,
            overwrite_cache=overwrite_cache,
        )
        if cache_path is None:
            missing += 1
            continue
        relative_path, label = sample
        records.append((cache_path, int(label), relative_path))

    if missing > 0:
        print(
            f"Skipped {missing} samples because mouth ROI, wav, or phoneme alignment was missing."
        )
    return records


class CachedAlignmentDataset(Dataset):
    def __init__(self, records):
        if len(records) == 0:
            raise ValueError("records must not be empty")
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        cache_path, label, relative_path = self.records[index]
        with np.load(cache_path, allow_pickle=False) as data:
            features = data["features"].astype(np.float32, copy=False)
            if "phoneme_boundaries" in data:
                phoneme_boundaries = data["phoneme_boundaries"].astype(
                    np.int64, copy=False
                )
            else:
                phoneme_boundaries = np.zeros((0, 2), dtype=np.int64)
        features = torch.from_numpy(features).float()
        phoneme_boundaries = torch.from_numpy(phoneme_boundaries).long()
        label = torch.tensor(float(label), dtype=torch.float32)
        return features, phoneme_boundaries, label, relative_path


def collate_alignment_batch(batch):
    features, phoneme_boundaries, labels, relative_paths = zip(*batch)
    padded_features, valid_mask, lengths = pad_feature_tensors(list(features))
    labels = torch.stack(labels)
    return (
        padded_features,
        valid_mask,
        list(phoneme_boundaries),
        labels,
        lengths,
        relative_paths,
    )


def compute_binary_metrics(labels, scores):
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float32)
    preds = (scores >= 0.5).astype(np.int64)
    result = {
        "acc": metrics.accuracy_score(labels, preds),
        "f1": metrics.f1_score(labels, preds, zero_division=0),
    }
    try:
        result["auc"] = metrics.roc_auc_score(labels, scores)
    except ValueError:
        result["auc"] = float("nan")
    try:
        result["ap"] = metrics.average_precision_score(labels, scores)
    except ValueError:
        result["ap"] = float("nan")

    tn, fp, fn, tp = metrics.confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    result["fpr"] = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    result["fnr"] = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return result


def run_epoch(model, data_loader, criterion, optimizer=None, train_device=None):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_samples = 0
    all_labels = []
    all_scores = []

    for features, valid_mask, phoneme_boundaries, labels, _, _ in data_loader:
        features = features.to(train_device)
        valid_mask = valid_mask.to(train_device)
        phoneme_boundaries = [x.to(train_device) for x in phoneme_boundaries]
        segment_boundaries = None
        if any(x.numel() > 0 for x in phoneme_boundaries):
            segment_boundaries = phoneme_boundaries
        labels = labels.to(train_device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        logits = model(features, valid_mask, segment_boundaries=segment_boundaries)
        loss = criterion(logits, labels)

        if is_train:
            loss.backward()
            optimizer.step()

        batch_size = labels.shape[0]
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        scores = torch.sigmoid(logits).detach().cpu().numpy()
        all_scores.extend(scores.tolist())
        all_labels.extend(labels.detach().cpu().numpy().astype(np.int64).tolist())

    avg_loss = total_loss / max(total_samples, 1)
    metric_values = compute_binary_metrics(all_labels, all_scores)
    metric_values["loss"] = avg_loss
    return metric_values


def format_metrics(prefix, metric_values):
    ordered_keys = ["loss", "auc", "acc", "f1", "ap", "fpr", "fnr"]
    parts = []
    for key in ordered_keys:
        value = metric_values.get(key)
        if value is None:
            continue
        parts.append(f"{key}={value:.6f}")
    return f"{prefix}: " + ", ".join(parts)


def get_feature_dim(records):
    cache_path = records[0][0]
    with np.load(cache_path, allow_pickle=False) as data:
        return int(data["features"].shape[1])


def build_classifier(args, input_dim):
    if args.classifier_type == "alignment":
        return AlignmentVideoClassifier(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
        )
    if args.classifier_type in ("phoneme_graph", "phoneme_graph_no_gat"):
        gat_layers = 0 if args.classifier_type == "phoneme_graph_no_gat" else args.gat_layers
        return PhonemeGraphVideoClassifier(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            segment_frames=args.segment_frames,
            gat_window=args.gat_window,
            gat_heads=args.gat_heads,
            gat_layers=gat_layers,
            lstm_hidden_dim=args.lstm_hidden_dim,
            dropout=args.dropout,
        )
    raise ValueError(f"unsupported classifier_type: {args.classifier_type}")


def save_checkpoint(path, model, args, epoch, train_metrics, val_metrics):
    output_dir = osp.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model.get_config(),
            "model_type": args.classifier_type,
            "epoch": epoch,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "max_length": args.max_length,
            "vshift": args.vshift,
            "phoneme_dir": args.phoneme_dir,
            "uses_phoneme_boundaries": bool(
                args.phoneme_dir and args.classifier_type == "phoneme_graph"
            ),
        },
        path,
    )


def main(args):
    set_seed(args.seed)
    default_classifier_out = 'checkpoints/alignment_video_classifier.pt'
    if args.classifier_type == "phoneme_graph" and args.classifier_out == default_classifier_out:
        args.classifier_out = 'checkpoints/phoneme_graph_video_classifier.pt'
        print(f"Using phoneme graph classifier output: {args.classifier_out}")
    os.makedirs(args.feature_cache_dir, exist_ok=True)

    train_samples = evaluate.read_video_list(args.train_file_list)
    if len(train_samples) == 0:
        raise ValueError("train_file_list contains no valid samples")

    if args.val_file_list:
        val_samples = evaluate.read_video_list(args.val_file_list)
    else:
        val_samples = None
        print("No val_file_list provided; reporting validation metrics on the training set.")

    evaluate.load_speech_model(args.checkpoint_path)
    train_records = build_cached_records(
        train_samples,
        video_root=args.video_root,
        mouth_dir=args.mouth_dir,
        cache_dir=args.feature_cache_dir,
        max_length=args.max_length,
        vshift=args.vshift,
        phoneme_dir=args.phoneme_dir if args.classifier_type == "phoneme_graph" else None,
        overwrite_cache=args.overwrite_cache,
    )
    if val_samples is None:
        val_records = train_records
    else:
        val_records = build_cached_records(
            val_samples,
            video_root=args.video_root,
            mouth_dir=args.mouth_dir,
            cache_dir=args.feature_cache_dir,
            max_length=args.max_length,
            vshift=args.vshift,
            phoneme_dir=(
                args.phoneme_dir if args.classifier_type == "phoneme_graph" else None
            ),
            overwrite_cache=args.overwrite_cache,
        )

    if len(train_records) == 0:
        raise ValueError("no training samples were cached successfully")
    if len(val_records) == 0:
        raise ValueError("no validation samples were cached successfully")

    input_dim = get_feature_dim(train_records)
    model = build_classifier(args, input_dim).to(evaluate.device)

    train_dataset = CachedAlignmentDataset(train_records)
    val_dataset = CachedAlignmentDataset(val_records)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_alignment_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_alignment_batch,
    )

    train_labels = np.asarray([record[1] for record in train_records], dtype=np.float32)
    positive_count = float(train_labels.sum())
    negative_count = float(len(train_labels) - positive_count)
    if positive_count > 0 and negative_count > 0:
        pos_weight = torch.tensor([negative_count / positive_count], device=evaluate.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_score = -float("inf")
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, criterion, optimizer=optimizer, train_device=evaluate.device
        )
        with torch.no_grad():
            val_metrics = run_epoch(
                model, val_loader, criterion, optimizer=None, train_device=evaluate.device
            )

        print(format_metrics(f"Epoch {epoch} train", train_metrics))
        print(format_metrics(f"Epoch {epoch} val", val_metrics))

        val_auc = val_metrics.get("auc", float("nan"))
        current_score = val_auc if not np.isnan(val_auc) else -val_metrics["loss"]
        if current_score > best_score:
            best_score = current_score
            best_epoch = epoch
            save_checkpoint(
                args.classifier_out, model, args, epoch, train_metrics, val_metrics
            )
            print(f"Saved best checkpoint to {args.classifier_out}")

    print(f"Best epoch: {best_epoch}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a video-level classifier on SpeechForensics alignment features",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--checkpoint_path',type=str,default='checkpoints/large_vox_iter5.pt',help='AV-HuBERT checkpoint path')
    parser.add_argument('--video_root', type=str, required=True, help='video root dir')
    parser.add_argument('--train_file_list', type=str, required=True, help='training file list')
    parser.add_argument('--val_file_list', type=str, default=None, help='validation file list')
    parser.add_argument('--mouth_dir', type=str, required=True, help='cropped mouth dir')
    parser.add_argument('--feature_cache_dir', type=str, default='output/alignment_feature_cache', help='feature cache dir')
    parser.add_argument('--classifier_out', type=str, default='checkpoints/alignment_video_classifier.pt', help='output classifier checkpoint')
    parser.add_argument('--max_length', type=int, default=50, help='maximum video length consumed by model')
    parser.add_argument('--vshift', type=int, default=15, help='maximum offset frames for cosine window')
    parser.add_argument(
        '--phoneme_dir',
        type=str,
        default=None,
        help='phoneme alignment JSON root; enables CoSyP phoneme-boundary pooling for phoneme_graph',
    )
    parser.add_argument(
        '--classifier_type',
        type=str,
        default='alignment',
        choices=['alignment', 'phoneme_graph', 'phoneme_graph_no_gat'],
        help='classifier architecture',
    )
    parser.add_argument('--hidden_dim', type=int, default=128, help='classifier hidden dimension')
    parser.add_argument('--dropout', type=float, default=0.2, help='classifier dropout')
    parser.add_argument('--segment_frames', type=int, default=4, help='frames per pseudo-phoneme segment')
    parser.add_argument('--gat_window', type=int, default=2, help='local graph attention window over pseudo-phonemes')
    parser.add_argument('--gat_heads', type=int, default=4, help='graph attention heads')
    parser.add_argument('--gat_layers', type=int, default=2, help='number of graph attention layers')
    parser.add_argument('--lstm_hidden_dim', type=int, default=128, help='BiLSTM hidden dimension for phoneme graph classifier')
    parser.add_argument('--epochs', type=int, default=20, help='training epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='training batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight decay')
    parser.add_argument('--num_workers', type=int, default=0, help='DataLoader workers')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--overwrite_cache', action='store_true', help='rebuild cached alignment features')
    args = parser.parse_args()

    main(args)

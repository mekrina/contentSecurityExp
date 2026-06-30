import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from phoneme_utils import find_phoneme_alignment_path


METHOD_SUFFIX_RE = re.compile(r"_(infoswap|roop|simswap|fake)$")


def normalized_group_key(relative_path):
    path = Path(relative_path)
    parts = path.parts
    stem = METHOD_SUFFIX_RE.sub("", path.stem)
    if stem.endswith(".mp3"):
        stem = stem[:-4]
    return "/".join(parts[1:-1] + (stem,)) if len(parts) > 1 else stem


def collect_samples(mouth_root, phoneme_dir):
    mouth_root = Path(mouth_root)
    samples = []
    missing_wav = 0
    missing_phoneme = 0

    for mouth_mp4 in sorted(mouth_root.rglob("*.mp4")):
        relative_path = mouth_mp4.relative_to(mouth_root).as_posix()
        wav_path = mouth_mp4.with_suffix(".wav")
        if not wav_path.exists():
            missing_wav += 1
            continue

        phoneme_path = find_phoneme_alignment_path(phoneme_dir, relative_path)
        if phoneme_path is None or not phoneme_path.exists():
            missing_phoneme += 1
            continue

        label = 1 if relative_path.split("/", 1)[0] == "pristine" else 0
        samples.append((relative_path, label, normalized_group_key(relative_path)))

    return samples, missing_wav, missing_phoneme


def split_groups(samples, train_ratio, val_ratio, seed):
    grouped = defaultdict(list)
    for sample in samples:
        grouped[sample[2]].append(sample)

    groups = list(grouped.items())
    rng = random.Random(seed)
    rng.shuffle(groups)

    total = sum(len(items) for _, items in groups)
    train_target = int(total * train_ratio)
    val_target = int(total * val_ratio)

    splits = {"train": [], "val": [], "test": []}
    for _, items in groups:
        if len(splits["train"]) < train_target:
            splits["train"].extend(items)
        elif len(splits["val"]) < val_target:
            splits["val"].extend(items)
        else:
            splits["test"].extend(items)
    return splits


def write_split(path, samples):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for relative_path, label, _ in sorted(samples):
            f.write(f"{relative_path} {label}\n")


def print_stats(name, samples):
    labels = Counter(label for _, label, _ in samples)
    categories = Counter(path.split("/", 1)[0] for path, _, _ in samples)
    speakers = Counter(
        part for path, _, _ in samples for part in Path(path).parts if re.fullmatch(r"id\d+", part)
    )
    print(f"{name}: total={len(samples)} labels={dict(labels)}")
    print(f"  speakers={dict(sorted(speakers.items()))}")
    print(f"  categories={dict(sorted(categories.items()))}")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare labeled train/val/test splits from processed mouth and phoneme data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--processed_root", default="data/processed")
    parser.add_argument("--mouth_root", default=None)
    parser.add_argument("--phoneme_dir", default=None)
    parser.add_argument("--output_dir", default="data/splits/processed")
    parser.add_argument("--split_name", default="all_speakers")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    processed_root = Path(args.processed_root)
    mouth_root = Path(args.mouth_root) if args.mouth_root else processed_root / "mouth"
    phoneme_dir = Path(args.phoneme_dir) if args.phoneme_dir else processed_root / "alignment_results"
    output_dir = Path(args.output_dir)

    samples, missing_wav, missing_phoneme = collect_samples(mouth_root, phoneme_dir)
    if not samples:
        raise RuntimeError("no usable samples found")

    splits = split_groups(samples, args.train_ratio, args.val_ratio, args.seed)
    write_split(output_dir / f"{args.split_name}_train.txt", splits["train"])
    write_split(output_dir / f"{args.split_name}_val.txt", splits["val"])
    write_split(output_dir / f"{args.split_name}_test.txt", splits["test"])

    print(f"mouth_root={mouth_root}")
    print(f"phoneme_dir={phoneme_dir}")
    print(f"missing_wav={missing_wav} missing_phoneme={missing_phoneme}")
    print_stats("train", splits["train"])
    print_stats("val", splits["val"])
    print_stats("test", splits["test"])
    print(f"wrote splits to {output_dir}")


if __name__ == "__main__":
    main()

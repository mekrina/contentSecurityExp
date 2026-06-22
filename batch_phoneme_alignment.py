"""
批量音素对齐脚本 - 保持文件夹结构

用法:
python batch_phoneme_alignment.py --input_dir /data1/undergrad/project/idforgev1/pristine/id00 --output_dir ./alignment_results
"""

import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

try:
    import whisperx
except ImportError:
    print("Error: whisperx not installed. Please install it with: pip install whisperx")
    sys.exit(1)

# 为了复用原项目中更稳定的 WhisperX 封装
PROJECT_ROOT = Path(__file__).resolve().parent
SPEECH_ROOT = PROJECT_ROOT / "SpeechForensics-main"
if SPEECH_ROOT.exists():
    sys.path.insert(0, str(SPEECH_ROOT))

try:
    from personalized_detector.whisperx_phoneme_aligner import (
        WhisperXAlignConfig,
        whisperx_phoneme_alignment_from_wav,
    )
except Exception as e:
    print(f"Error: cannot import personalized_detector.whisperx_phoneme_aligner: {e}")
    sys.exit(1)


IGNORED_UNITS = {"<sil>", "<SIL>", "sp", "<sp>", "", " "}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".flv", ".webm"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".aac"}


def extract_audio_from_video(video_path: str, output_wav: str, sample_rate: int = 16000):
    """从视频中提取音频为 WAV 格式"""
    cmd = [
        "ffmpeg",
        "-i", video_path,
        "-f", "wav",
        "-vn",
        "-ar", str(sample_rate),
        "-ac", "1",
        "-y",
        output_wav,
        "-loglevel", "quiet"
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def split_ipa_units(ipa_str: str) -> List[str]:
    return list((ipa_str or "").strip())


def phonemize_segments(segments: List[Dict], keep_single_units_only: bool = True) -> List[Dict]:
    phone_transcript: List[Dict] = []
    for seg in segments:
        seg_text = (seg.get("text") or "").strip()
        if not seg_text:
            continue
        try:
            ipa_str = phonemize(seg_text)
        except Exception:
            continue
        
        units = split_ipa_units(ipa_str)
        if not units:
            continue
        
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        
        # 防止除零错误
        if end <= start:
            continue
        num_units = len(units)
        if num_units == 0:
            continue
        dur = (end - start) / num_units
        
        for i, u in enumerate(units):
            u = (u or "").strip()
            if u in {"<", ">"}:
                continue
            if keep_single_units_only and len(u) != 1:
                continue
            if u in IGNORED_UNITS:
                continue
            phone_transcript.append({
                "text": u,
                "start": start + i * dur,
                "end": start + (i + 1) * dur
            })
    
    return phone_transcript


def align_units(audio, align_model, metadata, device: str, phone_transcript: List[Dict]) -> Tuple[List[Tuple[float, float]], List[str]]:
    result = whisperx.align(
        phone_transcript,
        align_model,
        metadata,
        audio,
        device,
        return_char_alignments=True,
    )
    
    segments = result.get("segments") or []
    if not segments:
        return [], []
    
    alignments: List[Tuple[float, float]] = []
    phoneme_ids: List[str] = []
    
    for seg in segments:
        for w in seg.get("words", []) or []:
            if not all(k in w for k in ("word", "start", "end")):
                continue
            unit = str(w["word"]).strip()
            if unit in IGNORED_UNITS:
                continue
            if len(unit) != 1:
                continue
            s = float(w["start"])
            e = float(w["end"])
            if e <= s:
                continue
            alignments.append((s, e))
            phoneme_ids.append(unit)
    
    return alignments, phoneme_ids


def find_pia_models(pia_root: Optional[str] = None) -> Tuple[Optional[Path], Optional[Path]]:
    if pia_root is None:
        current_dir = Path.cwd()
        possible_paths = [
            current_dir / "PIA-main",
            current_dir.parent / "PIA-main",
            Path(__file__).parent / "PIA-main",
            Path(__file__).parent.parent / "PIA-main",
        ]
        
        if os.name != 'nt':
            possible_paths.append(Path("/data1/undergrad/project/PIA-main"))
        
        for path in possible_paths:
            if path.exists() and (path / "model" / "config.json").exists():
                pia_root = str(path)
                break
    else:
        pia_root = str(pia_root)
    
    if pia_root:
        pia_path = Path(pia_root)
        asr_dir = pia_path / "model"
        align_dir = pia_path / "align_model"
        
        if asr_dir.exists() and (asr_dir / "config.json").exists():
            if align_dir.exists() and (align_dir / "config.json").exists():
                return asr_dir, align_dir
            return asr_dir, None
    
    return None, None


def perform_alignment(
    audio_path: str,
    asr_model: str,
    language: str,
    device: str,
    compute_type: str,
    pia_root: Optional[str],
) -> Optional[Dict]:
    """
    使用原项目中的 whisperx_phoneme_aligner 进行对齐，保证与个性化检测管线一致。
    返回对齐结果字典；若对齐失败，返回 None。
    """
    audio_path = str(audio_path)
    if not os.path.exists(audio_path):
        return None

    # 非常短的音频直接跳过，避免无意义的失败
    try:
        audio = whisperx.load_audio(audio_path)
    except Exception:
        return None
    if audio is None or len(audio) < 16000 * 0.3:  # <0.3 秒
        return None

    cfg = WhisperXAlignConfig(
        asr_model=asr_model,
        language=language,
        compute_type=compute_type,
        device=device,
        cache_path=None,  # 批处理不使用单独缓存文件
    )

    try:
        alignments, phoneme_ids = whisperx_phoneme_alignment_from_wav(audio_path, cfg)
    except Exception as e:
        # 将异常信息向上抛出，由调用者记录失败样本
        raise ValueError(f"WhisperX alignment failed: {e}")

    if not (alignments and phoneme_ids):
        return None

    result = {
        "audio_path": audio_path,
        "asr_model": cfg.asr_model,
        "language": cfg.language,
        "device": cfg.device,
        "segments": [],  # 这里只关心音素级对齐，段信息留空
        "alignments": alignments,
        "phoneme_ids": phoneme_ids,
        "num_phonemes": len(alignments),
    }

    return result


def find_all_videos(input_dir: Path) -> List[Path]:
    """递归查找所有视频和音频文件"""
    files = []
    for ext in VIDEO_EXTENSIONS | AUDIO_EXTENSIONS:
        files.extend(input_dir.rglob(f"*{ext}"))
    return sorted(files)


def process_single_file(
    input_file: Path,
    input_root: Path,
    output_root: Path,
    asr_model: str,
    language: str,
    device: str,
    compute_type: str,
    pia_root: Optional[str],
    skip_existing: bool,
    keep_failed_wav: bool,
    fail_log_path: Optional[Path],
) -> bool:
    """处理单个文件，返回是否成功"""
    
    # 计算相对路径
    rel_path = input_file.relative_to(input_root)
    
    # 构建输出路径，保持目录结构
    output_file = output_root / rel_path.parent / f"{input_file.stem}_phoneme_alignment.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 跳过已存在的文件
    if skip_existing and output_file.exists():
        return True
    
    # 判断文件类型
    input_ext = input_file.suffix.lower()
    is_video = input_ext in VIDEO_EXTENSIONS
    
    def _log_fail(stage: str, msg: str):
        if not fail_log_path:
            return
        try:
            fail_log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(fail_log_path, "a", encoding="utf-8") as lf:
                lf.write(f"[{stage}] {input_file}\n{msg}\n\n")
        except Exception:
            pass

    # 处理音频提取
    audio_path = str(input_file)
    temp_audio = None
    success = False
    
    if is_video:
        temp_audio = output_file.parent / f"{input_file.stem}_temp.wav"
        try:
            extract_audio_from_video(str(input_file), str(temp_audio))
            audio_path = str(temp_audio)
        except Exception as e:
            msg = f"{repr(e)}\n{traceback.format_exc()}"
            tqdm.write(f"抽取音频失败 {input_file.name}: {e}")
            _log_fail("extract_audio", msg)
            return False
    
    # 执行对齐
    try:
        result = perform_alignment(
            audio_path=audio_path,
            asr_model=asr_model,
            language=language,
            device=device,
            compute_type=compute_type,
            pia_root=pia_root,
        )

        if not result:
            tqdm.write(f"跳过 {input_file.name}: 无有效对齐结果")
            _log_fail("align", "no valid alignment returned (None/empty)")
            return False

        # 保存结果
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        success = True
        return True

    except Exception as e:
        msg = f"{repr(e)}\n{traceback.format_exc()}"
        tqdm.write(f"对齐失败 {input_file.name}: {e}")
        _log_fail("align_exception", msg)
        return False
    
    finally:
        # 清理临时文件：失败时可选择保留，方便排查
        if temp_audio and temp_audio.exists():
            if success or (not keep_failed_wav):
                try:
                    temp_audio.unlink()
                except Exception:
                    pass


def main():
    parser = argparse.ArgumentParser(description="批量音素对齐 - 保持文件夹结构")
    parser.add_argument("--input_dir", required=True, help="输入根目录")
    parser.add_argument("--output_dir", required=True, help="输出根目录")
    parser.add_argument("--asr_model", default="large-v2", help="ASR模型")
    parser.add_argument("--language", default="en", help="语言代码")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--compute_type", default="float32", choices=["float32", "float16", "int8"])
    parser.add_argument("--pia_root", default=None, help="PIA-main根目录")
    parser.add_argument("--skip_existing", action="store_true", help="跳过已存在的文件")
    parser.add_argument("--keep_failed_wav", action="store_true", help="失败样本保留临时 wav（便于排查）")
    parser.add_argument("--fail_log", default=None, help="失败日志路径（默认: 输出目录下 failures.log）")
    
    args = parser.parse_args()
    
    # 设备选择
    if args.device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    else:
        device = args.device
    
    print(f"使用设备: {device}")
    
    input_root = Path(args.input_dir)
    output_root = Path(args.output_dir)
    
    if not input_root.exists():
        print(f"错误: 输入目录不存在: {input_root}")
        sys.exit(1)
    
    output_root.mkdir(parents=True, exist_ok=True)
    fail_log_path = Path(args.fail_log) if args.fail_log else (output_root / "failures.log")
    
    # 查找所有视频文件
    print("扫描视频文件...")
    video_files = find_all_videos(input_root)
    
    if not video_files:
        print("未找到视频文件")
        sys.exit(1)
    
    print(f"找到 {len(video_files)} 个文件")
    
    # 查找PIA模型
    local_asr_dir, local_align_dir = find_pia_models(args.pia_root)
    if local_asr_dir:
        print(f"找到PIA模型: {local_asr_dir}")
    else:
        print("使用HuggingFace模型")
    
    # 批量处理
    success_count = 0
    fail_count = 0
    
    for video_file in tqdm(video_files, desc="处理中"):
        success = process_single_file(
            input_file=video_file,
            input_root=input_root,
            output_root=output_root,
            asr_model=args.asr_model,
            language=args.language,
            device=device,
            compute_type=args.compute_type,
            pia_root=args.pia_root,
            skip_existing=args.skip_existing,
            keep_failed_wav=args.keep_failed_wav,
            fail_log_path=fail_log_path,
        )
        
        if success:
            success_count += 1
        else:
            fail_count += 1
    
    print(f"\n完成!")
    print(f"成功: {success_count}")
    print(f"失败: {fail_count}")
    print(f"输出目录: {output_root}")
    if fail_count > 0:
        print(f"失败日志: {fail_log_path}")


if __name__ == "__main__":
    main()


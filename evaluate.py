import cv2
import numpy as np
import skvideo
skvideo.setFFmpegPath('/usr/bin')
import skvideo.io
from tqdm import tqdm
import os
import os.path as osp
import sys
import types
from base64 import b64encode
import tempfile
from argparse import Namespace
import importlib.util


def _install_tensorboard_stub():
    if "torch.utils.tensorboard" in sys.modules:
        return

    tensorboard_stub = types.ModuleType("torch.utils.tensorboard")

    class SummaryWriter:
        def __init__(self, *args, **kwargs):
            pass

        def __getattr__(self, name):
            def no_op(*args, **kwargs):
                return None
            return no_op

        def close(self):
            return None

    tensorboard_stub.SummaryWriter = SummaryWriter
    sys.modules["torch.utils.tensorboard"] = tensorboard_stub


_install_tensorboard_stub()
_original_argv = sys.argv[:]
if len(sys.argv) == 1:
    sys.argv.append("__avhubert_import__")
import av_hubert.avhubert  # noqa: F401
sys.argv = _original_argv
from av_hubert.fairseq.fairseq import checkpoint_utils, options, tasks
import av_hubert.fairseq.fairseq.utils as fairseq_utils
from av_hubert.fairseq.fairseq.dataclass.configs import GenerationConfig
from glob import glob
from scipy.io import wavfile
import shutil
#from av_hubert.avhubert import utils as avhubert_utils
import soundfile as sf
import json
import torch
import torch.nn.functional as F
from sklearn import metrics
from python_speech_features import logfbank
import argparse
from phoneme_utils import get_audio_duration, load_phoneme_boundaries_for_sample
from video_classifier import build_alignment_features, load_alignment_classifier


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = None
task = None


_avhubert_utils_spec = importlib.util.spec_from_file_location(
    "avhubert_utils_local",
    osp.join(osp.dirname(__file__), "av_hubert", "avhubert", "utils.py"),
)
avhubert_utils = importlib.util.module_from_spec(_avhubert_utils_spec)
_avhubert_utils_spec.loader.exec_module(avhubert_utils)


def calc_cos_dist(feat1,feat2,vshift=15):
    feat1=torch.nn.functional.normalize(feat1,p=2,dim=1)
    feat2 = torch.nn.functional.normalize(feat2, p = 2, dim = 1)
    if len(feat1)!=len(feat2):
        sample=np.linspace(0,len(feat1)-1,len(feat2),dtype = int)
        feat1=feat1[sample.tolist()]
    win_size = vshift*2+1
    feat2p = torch.nn.functional.pad(feat2,(0,0,vshift,vshift))
    dists = []
    for i in range(0,len(feat1)):
        dists.append(torch.nn.functional.cosine_similarity(feat1[[i],:].repeat(win_size, 1), feat2p[i:i+win_size,:]).cpu().numpy())
    dists=np.asarray(dists)
    return dists

def align_frame_features(visual_feature, audio_feature):
    """Align visual and audio frame sequences to the same length and keep one-to-one correspondence."""
    if visual_feature.shape[0] == audio_feature.shape[0]:
        return visual_feature, audio_feature
    target_len = min(visual_feature.shape[0], audio_feature.shape[0])
    if target_len == 0:
        return visual_feature[:0], audio_feature[:0]
    if visual_feature.shape[0] != target_len:
        indices = np.linspace(0, visual_feature.shape[0] - 1, target_len, dtype=int).tolist()
        visual_feature = visual_feature[indices]
    if audio_feature.shape[0] != target_len:
        indices = np.linspace(0, audio_feature.shape[0] - 1, target_len, dtype=int).tolist()
        audio_feature = audio_feature[indices]
    return visual_feature, audio_feature

def extract_visual_feature(video_path,max_length):
    transform = avhubert_utils.Compose([
      avhubert_utils.Normalize(0.0, 255.0),
      avhubert_utils.CenterCrop((task.cfg.image_crop_size, task.cfg.image_crop_size)),
      avhubert_utils.Normalize(task.cfg.image_mean, task.cfg.image_std)])

    frames = avhubert_utils.load_video(video_path)
    video = cv2.VideoCapture(video_path)
    fps=video.get(cv2.CAP_PROP_FPS)
    video.release()
    if len(frames)>fps*max_length:
        frames=frames[:int(fps*max_length)]

    frames = transform(frames)
    frames = torch.FloatTensor(frames).unsqueeze(dim=0).unsqueeze(dim=0).to(device)
    with torch.no_grad():
        feature, _, = model.extract_finetune(source={'video': frames, 'audio': None}, padding_mask=None, output_layer=None)
        feature = feature.squeeze(dim=0)
    return feature

def stacker(feats, stack_order):
    """
    Concatenating consecutive audio frames
    Args:
    feats - numpy.ndarray of shape [T, F]
    stack_order - int (number of neighboring frames to concatenate
    Returns:
    feats - numpy.ndarray of shape [T', F']
    """
    feat_dim = feats.shape[1]
    if len(feats) % stack_order != 0:
        res = stack_order - len(feats) % stack_order
        res = np.zeros([res, feat_dim]).astype(feats.dtype)
        feats = np.concatenate([feats, res], axis = 0)
    feats = feats.reshape((-1, stack_order, feat_dim)).reshape(-1, stack_order * feat_dim)
    return feats

def extract_audio_feature(audio_path):
    sample_rate, wav_data = wavfile.read(audio_path)
    assert sample_rate == 16_000 and len(wav_data.shape) == 1
    audio_feats = logfbank(wav_data, samplerate = sample_rate).astype(np.float32)  # [T, F]
    audio_feats = stacker(audio_feats, 4)
    audio_feats=torch.FloatTensor(audio_feats).to(device)
    with torch.no_grad():
        audio_feats = F.layer_norm(audio_feats, audio_feats.shape[1:])
    audio_feats=audio_feats.transpose(0,1).unsqueeze(dim=0)

    with torch.no_grad():
        # Specify output_layer if you want to extract feature of an intermediate layer
        feature, _,= model.extract_finetune(source = {'video': None, 'audio': audio_feats}, padding_mask = None,
                                            output_layer = None)
        feature = feature.squeeze(dim = 0)
    return feature

tmp_dir = tempfile.mkdtemp()
def extract_audio_visual_features(mouth_roi_path, wav_path, max_length=50):
    #trim audio
    wav,sr=sf.read(wav_path)
    if len(wav)>sr*max_length:
        wav_path=osp.join(tmp_dir,'audio.wav')
        if osp.exists(wav_path):
            os.remove(wav_path)
        sf.write(wav_path,wav[:sr*max_length],sr)

    visual_feature=extract_visual_feature(mouth_roi_path,max_length)
    audio_feature=extract_audio_feature(wav_path)
    return visual_feature, audio_feature


def score_audio_visual_features(visual_feature, audio_feature, vshift=15):
    dist=calc_cos_dist(visual_feature.cpu(),audio_feature.cpu(),vshift=vshift) #cosine
    dist=dist.mean(axis = 0)
    dist=dist.max()

    return float(dist)


def extract_alignment_features(mouth_roi_path, wav_path, max_length=50, vshift=15):
    visual_feature, audio_feature = extract_audio_visual_features(
        mouth_roi_path, wav_path, max_length=max_length
    )
    visual_feature, audio_feature = align_frame_features(visual_feature, audio_feature)
    similarity_matrix = calc_cos_dist(
        visual_feature.cpu(), audio_feature.cpu(), vshift=vshift
    )
    return build_alignment_features(
        visual_feature.cpu().numpy(),
        audio_feature.cpu().numpy(),
        similarity_matrix,
    )


def score_alignment_classifier(
    alignment_features, classifier, classifier_device=None, phoneme_boundaries=None
):
    if classifier_device is None:
        classifier_device = device
    features = torch.from_numpy(alignment_features).float().unsqueeze(0).to(classifier_device)
    valid_mask = torch.ones(
        features.shape[:2], dtype=torch.bool, device=classifier_device
    )
    segment_boundaries = None
    if phoneme_boundaries is not None:
        segment_boundaries = [
            torch.as_tensor(phoneme_boundaries, dtype=torch.long, device=classifier_device)
        ]
    with torch.no_grad():
        logit = classifier(features, valid_mask, segment_boundaries=segment_boundaries)
        real_prob = torch.sigmoid(logit).item()
    return float(real_prob)


def evaluate_audio_visual_feature(mouth_roi_path,wav_path,max_length=50,vshift=15):
    visual_feature, audio_feature = extract_audio_visual_features(
        mouth_roi_path, wav_path, max_length=max_length
    )
    return score_audio_visual_features(visual_feature, audio_feature, vshift=vshift)


def evaluate_audio_visual_classifier(
    mouth_roi_path,
    wav_path,
    classifier,
    max_length=50,
    vshift=15,
    phoneme_boundaries=None,
):
    alignment_features = extract_alignment_features(
        mouth_roi_path, wav_path, max_length=max_length, vshift=vshift
    )
    return score_alignment_classifier(
        alignment_features,
        classifier,
        classifier_device=device,
        phoneme_boundaries=phoneme_boundaries,
    )


def read_video_list(file_list):
    samples = []
    with open(file_list, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            samples.append((parts[0], int(parts[1])))
    return samples


def load_speech_model(checkpoint_path):
    global model, task
    user_dir = os.getcwd()
    fairseq_utils.import_user_module(Namespace(user_dir=user_dir))
    models, saved_cfg, task = checkpoint_utils.load_model_ensemble_and_task([checkpoint_path])
    model = models[0]
    if hasattr(models[0], 'decoder'):
        print(f"Checkpoint: fine-tuned")
        model = models[0].encoder.w2v_model
    else:
        print(f"Checkpoint: pre-trained w/o fine-tuning")
    model.to(device)
    model.eval()
    return model, task


def print_metrics(labels, outputs):
    fpr,tpr,_ = metrics.roc_curve(labels,outputs)
    auc=metrics.auc(fpr, tpr)
    ap=metrics.average_precision_score(labels, outputs)
    preds=(outputs >= 0.5).astype(np.int64)
    acc=metrics.accuracy_score(labels, preds)
    f1=metrics.f1_score(labels, preds, zero_division=0)
    tn, fp, fn, tp = metrics.confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    print(len(outputs))
    print('AUC:{}'.format(auc))
    print('ACC:{}'.format(acc))
    print('F1:{}'.format(f1))
    print('AP:{}'.format(ap))
    print('FPR:{}'.format(false_positive_rate))
    print('FNR:{}'.format(false_negative_rate))

def evaluate_auc(args):
    video_root=args.video_root
    file_list=args.file_list
    cropped_mouth_dir=args.mouth_dir
    max_length=args.max_length
    vshift=args.vshift

    video_list=read_video_list(file_list)
    classifier=None
    classifier_type=None
    phoneme_dir=args.phoneme_dir
    if args.classifier_checkpoint:
        classifier, classifier_checkpoint = load_alignment_classifier(args.classifier_checkpoint, device=device)
        classifier_type = classifier_checkpoint.get("model_type", "alignment")
        if phoneme_dir is None:
            phoneme_dir = classifier_checkpoint.get("phoneme_dir")
        checkpoint_vshift = classifier_checkpoint.get("vshift")
        if checkpoint_vshift is not None and int(checkpoint_vshift) != vshift:
            print(
                f"Using vshift={checkpoint_vshift} from classifier checkpoint "
                f"instead of requested vshift={vshift}."
            )
            vshift = int(checkpoint_vshift)
        print(f"Classifier checkpoint: {args.classifier_checkpoint}")
        print(f"Classifier type: {classifier_type}")
        if classifier_type in ("phoneme_graph", "phoneme_graph_no_gat") and phoneme_dir:
            print(f"Phoneme alignment dir: {phoneme_dir}")

    outputs=[]
    labels=[]
    for video_rel_path, video_label in tqdm(video_list):
        video_path=osp.join(video_root,video_rel_path)
        mouth_roi_path=video_path.replace(video_root,cropped_mouth_dir)
        wav_path=mouth_roi_path.replace('.mp4','.wav')
        if not  ((osp.exists(mouth_roi_path) and osp.exists(wav_path))):
            continue
        #Extract visual and audio speech representations respectively and compute their cosine similarity
        if classifier is None:
            sim=evaluate_audio_visual_feature(mouth_roi_path,wav_path,max_length,vshift=vshift)
        else:
            phoneme_boundaries = None
            if classifier_type in ("phoneme_graph", "phoneme_graph_no_gat") and phoneme_dir:
                alignment_features = extract_alignment_features(
                    mouth_roi_path, wav_path, max_length=max_length, vshift=vshift
                )
                duration = min(get_audio_duration(wav_path), float(max_length))
                phoneme_boundaries = load_phoneme_boundaries_for_sample(
                    phoneme_dir,
                    video_rel_path,
                    feature_count=alignment_features.shape[0],
                    duration=duration,
                )
                if phoneme_boundaries is None:
                    continue
                sim=score_alignment_classifier(
                    alignment_features,
                    classifier,
                    classifier_device=device,
                    phoneme_boundaries=phoneme_boundaries,
                )
                outputs.append(sim)
                labels.append(int(video_label))
                continue
            sim=evaluate_audio_visual_classifier(
                mouth_roi_path,wav_path,classifier,max_length=max_length,vshift=vshift
            )

        outputs.append(sim)
        labels.append(int(video_label))

    outputs=np.asarray(outputs)
    labels=np.asarray(labels)
    print_metrics(labels, outputs)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Extracting facial landmarks', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--checkpoint_path',type=str,default='checkpoints/large_vox_iter5.pt',help='checkpoint path')
    parser.add_argument('--video_root', type=str,required=True,help='video root dir')
    parser.add_argument('--file_list',type=str,required=True,help='file list')
    parser.add_argument('--mouth_dir',type=str,required=True,help='cropped mouth dir')
    parser.add_argument('--max_length',type=int, default=50, help='maximum video length consumed by model')
    parser.add_argument('--vshift',type=int, default=15, help='maximum offset frames for cosine window')
    parser.add_argument('--classifier_checkpoint',type=str,default=None,
                        help='optional video-level classifier checkpoint')
    parser.add_argument('--phoneme_dir',type=str,default=None,
                        help='phoneme alignment JSON root for phoneme_graph classifier')
    parser.add_argument('--ffmpeg', type=str, default='/usr/bin/ffmpeg',
                        help='ffmpeg path')
    args = parser.parse_args()
    load_speech_model(args.checkpoint_path)

    evaluate_auc(args)

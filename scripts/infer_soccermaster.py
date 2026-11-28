"""Load SoccerMaster's released spatial and semantic heads."""
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torchvision.ops import nms
from transformers import SiglipVisionConfig, SiglipVisionModel
from yaml import safe_load

from artifacts import download

UPSTREAM = "2e5619712d93f634b841aaf37231cd9fceb6b262"
WEIGHTS = "0d94573662dbd678df22aa5c61ae77f474b939c9"
SIGLIP = "49488218e80259885f3be61d7a9455faf833b7a8"
MODEL_URL = "https://github.com/haolinyang-hlyang/SoccerMaster"
HEADS = ["SoccerNetGSR_Detection", "KeypointsDetection", "LinesDetection", "CaptionClassification"]


def setup(cache):
    repo = cache / "SoccerMaster"
    if not repo.exists():
        subprocess.run(["git", "clone", MODEL_URL, str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "--detach", UPSTREAM], check=True)
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM:
        raise ValueError(f"Expected SoccerMaster revision {UPSTREAM}, got {revision}")
    weight = cache / "weights"
    for file in ["backbone.pt", *(name + ".pt" for name in HEADS)]:
        download(f"https://huggingface.co/xleprime/SoccerMaster/resolve/{WEIGHTS}/{file}", weight / file)
    config = download(
        f"https://huggingface.co/google/siglip2-large-patch16-512/resolve/{SIGLIP}/config.json",
        weight / "siglip-config.json",
    )
    return repo / "codes" / "SoccerMaster", weight, config


def load_model(upstream, weight, config_path, device):
    sys.path[:0] = [str(upstream), str(upstream / "sn_calibration" / "src")]
    try:
        import MultiScaleDeformableAttention  # noqa: F401
    except ImportError:
        # The upstream module imports its CUDA extension unconditionally.
        # Its own torch reference implementation supplies the same forward operation.
        sys.modules["MultiScaleDeformableAttention"] = SimpleNamespace()
    from models.deformable_detr.ops.functions.ms_deform_attn_func import (
        MSDeformAttnFunction, ms_deform_attn_core_pytorch,
    )

    def deformable_attention(value, shapes, starts, locations, attention, step):
        return ms_deform_attn_core_pytorch(value, shapes, locations, attention)

    MSDeformAttnFunction.apply = staticmethod(deformable_attention)
    from models.soccer_master import VisionBackbone
    from models.deformable_detr.deformable_detr import build_deformable_detr_head
    from models.keypoints_detection import build_keypoints_detection_head
    from models.lines_detection import build_lines_detection_head
    from models.caption_classification import build_caption_classification_head, keywords_list
    from data.soccernet_gsr_detection import role_mapping
    from data.pnlcalib_utils.utils_calib import keypoint_world_coords_2D

    config = safe_load((upstream / "configs/default.yaml").read_text())
    config.update(safe_load((upstream / "configs/pretrain.yaml").read_text()))
    architecture = SiglipVisionConfig.from_pretrained(str(config_path))
    with patch.object(SiglipVisionModel, "from_pretrained", return_value=SiglipVisionModel(architecture)):
        backbone = VisionBackbone(str(config_path), config["NUM_FRAMES"], config["TEMPORAL_START_LAYER"])
    backbone.load_state_dict(torch.load(weight / "backbone.pt", mmap=True, weights_only=True, map_location="cpu"),
                             strict=True, assign=True)
    heads = [builder(config) for builder in (build_deformable_detr_head, build_keypoints_detection_head,
                                              build_lines_detection_head, build_caption_classification_head)]
    for model, name in zip(heads, HEADS):
        model.load_state_dict(torch.load(weight / f"{name}.pt", mmap=True, weights_only=True, map_location="cpu"),
                              strict=True, assign=True)
    return (backbone.eval().to(device), [head.eval().to(device) for head in heads],
            np.asarray(keypoint_world_coords_2D, dtype=np.float32), keywords_list,
            {v: k for k, v in role_mapping.items()})


def homography(heatmap, world):
    heatmap = heatmap[:len(world)]
    scores, indices = heatmap.flatten(1).max(-1)
    size = heatmap.shape[-1]
    uvs = torch.stack((indices % size, indices // size), -1).cpu().numpy() / size
    mask = scores.float().cpu().numpy() >= 0.13
    # Crossbar corners are 2.44 metres off the plane. Border peaks are often padding.
    mask[[11, 14, 15, 18]] = False
    mask &= ((uvs > 0.025) & (uvs < 0.975)).all(axis=1)
    if mask.sum() < 6:
        return None, int(mask.sum()), 0
    pitch_to_pixel, inliers = cv2.findHomography(world[mask], uvs[mask] * 512, cv2.RANSAC, 5.0)
    if pitch_to_pixel is None or inliers.sum() < 5 or np.linalg.cond(pitch_to_pixel) > 1e8:
        return None, int(mask.sum()), 0
    return np.linalg.inv(pitch_to_pixel), int(mask.sum()), int(inliers.sum())


def athletes(predictions, transform, image, roles):
    if transform is None:
        return []
    scores = predictions["pred_logits"].reshape(-1).float().sigmoid()
    boxes = predictions["pred_boxes"].reshape(-1, 4).float()
    role_scores = predictions["pred_roles"].reshape(len(boxes), -1)
    boxes = torch.cat((boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2), 1)
    selected = nms(boxes, scores, 0.45)
    selected = selected[scores[selected] >= 0.35][:45]
    rows = []
    height, width = image.shape[:2]
    for idx in selected.tolist():
        left, top, right, bottom = boxes[idx].cpu().tolist()
        xy = np.array([[[512 * (left + right) / 2, 512 * bottom]]], dtype=np.float32)
        x, y = cv2.perspectiveTransform(xy, transform)[0, 0]
        if not (-55 <= x <= 55 and -36 <= y <= 36):
            continue
        role = roles.get(int(role_scores[idx].argmax()))
        if role not in ("player", "goalkeeper", "referee"):
            continue
        cx = (left + right) / 2
        cy = top + (bottom - top) * 0.27
        patch = image[max(0, int(cy * height) - 2):int(cy * height) + 3,
                      max(0, int(cx * width) - 2):int(cx * width) + 3]
        color = np.median(patch.reshape(-1, 3), axis=0) if patch.size else np.zeros(3)
        bounds = [max(0, round(left * width)), max(0, round(top * height)),
                  min(width, round(right * width)), min(height, round(bottom * height))]
        rows.append({"xy": np.array([x, y]), "role": role, "bounds": bounds, "color": color,
                     "score": float(scores[idx])})
    return rows


def temporal_block(block, features):
    # Temporal attention needs all 30 frames. The spatial layer is frame-local;
    # process just a few frames at once to keep CPU/GPU memory bounded.
    local = features.transpose(0, 1)
    mixed = block.temporal_fc(block.temporal_attention(block.temporal_norm1(local)))
    mixed = features + block.temporal_alpha_attn.tanh() * mixed.transpose(0, 1)
    for subset in mixed.split(3):
        yield block.encoder(subset, block.attn_mask)[0]

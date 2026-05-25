"""Face recognition engine — direct ONNX inference of InsightFace buffalo_l models.

We deliberately do NOT depend on the `insightface` PyPI package: it ships a Cython
3D-mesh extension that needs MSVC to compile on Windows and we don't use it at all.

Models used (auto-downloaded on first run from the official InsightFace release):
  - det_10g.onnx       SCRFD-10GF detector — state of the art for small / distant faces
  - w600k_r50.onnx     ArcFace ResNet50 recognizer — 512-D embedding, ~99.83% LFW
"""
from __future__ import annotations

import threading
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from .config import (
    DETECTION_THRESHOLD,
    DETECTOR_INPUT_SIZE,
    EMBEDDING_DIM,
    RECOGNITION_THRESHOLD,
)

MODELS_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
MODELS_DIR = Path.home() / ".insightface" / "models" / "buffalo_l"


# ───────────────────────────────────────────────────────────────────────────────
# Model download
# ───────────────────────────────────────────────────────────────────────────────

def _download_with_progress(url: str, dest: Path) -> None:
    last_pct = [-1]

    def hook(blocks, block_size, total):
        downloaded = blocks * block_size
        pct = min(100, downloaded * 100 // max(1, total))
        if pct == last_pct[0]:
            return
        last_pct[0] = pct
        bar = "#" * (pct // 4) + "-" * (25 - pct // 4)
        msg = f"[face-engine] [{bar}] {pct:3d}%  ({downloaded // 1024 // 1024} / {total // 1024 // 1024} MB)"
        try:
            print(msg, flush=True)
        except UnicodeEncodeError:
            print(msg.encode("ascii", "replace").decode("ascii"), flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=hook)


def _ensure_models() -> Tuple[Path, Path]:
    det = MODELS_DIR / "det_10g.onnx"
    rec = MODELS_DIR / "w600k_r50.onnx"
    if det.exists() and rec.exists():
        return det, rec

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = MODELS_DIR.parent / "buffalo_l.zip"
    print(f"[face-engine] downloading models from {MODELS_URL} (~326 MB)...")
    _download_with_progress(MODELS_URL, zip_path)
    print("[face-engine] extracting...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(MODELS_DIR)
    zip_path.unlink(missing_ok=True)
    if not det.exists() or not rec.exists():
        raise RuntimeError(f"Expected models not found after extract in {MODELS_DIR}")
    return det, rec


# ───────────────────────────────────────────────────────────────────────────────
# SCRFD detector
# ───────────────────────────────────────────────────────────────────────────────

class SCRFD:
    """Minimal SCRFD inference. Matches insightface's scrfd.py decoding."""

    def __init__(self, model_path: Path, input_size=(640, 640), threshold=0.5, nms_threshold=0.4):
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.threshold = threshold
        self.nms_threshold = nms_threshold
        self.center_cache: dict = {}

        outs = self.session.get_outputs()
        # buffalo_l det_10g.onnx has 9 outputs: 3 strides × (scores, bbox, kps)
        n = len(outs)
        if n in (6, 9):
            self.fmc = 3
            self.feat_stride_fpn = [8, 16, 32]
        elif n in (10, 15):
            self.fmc = 5
            self.feat_stride_fpn = [8, 16, 32, 64, 128]
        else:
            raise RuntimeError(f"Unsupported SCRFD output count: {n}")
        self.use_kps = n in (9, 15)
        self.num_anchors = 2

    def detect(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        h0, w0 = img.shape[:2]
        in_w, in_h = self.input_size
        im_ratio = h0 / w0
        model_ratio = in_h / in_w
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = int(in_h / im_ratio)
        else:
            new_w = in_w
            new_h = int(in_w * im_ratio)
        scale = new_h / h0
        resized = cv2.resize(img, (new_w, new_h))
        det_img = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        blob = cv2.dnn.blobFromImage(
            det_img, 1.0 / 128.0, self.input_size, (127.5, 127.5, 127.5), swapRB=True
        )
        net_outs = self.session.run(None, {self.input_name: blob})

        scores_list, bboxes_list, kpss_list = [], [], []
        for idx, stride in enumerate(self.feat_stride_fpn):
            scores = net_outs[idx]
            bbox_preds = net_outs[idx + self.fmc] * stride
            kps_preds = net_outs[idx + self.fmc * 2] * stride if self.use_kps else None

            height = in_h // stride
            width = in_w // stride
            key = (height, width, stride)
            anchor_centers = self.center_cache.get(key)
            if anchor_centers is None:
                ax = np.arange(width, dtype=np.float32)
                ay = np.arange(height, dtype=np.float32)
                xv, yv = np.meshgrid(ax, ay)
                anchor_centers = np.stack([xv, yv], axis=-1).reshape(-1, 2) * stride
                if self.num_anchors > 1:
                    anchor_centers = np.stack([anchor_centers] * self.num_anchors, axis=1).reshape(-1, 2)
                self.center_cache[key] = anchor_centers

            scores = scores.reshape(-1)
            pos = np.where(scores >= self.threshold)[0]
            if pos.size == 0:
                continue
            bboxes = self._dist2bbox(anchor_centers, bbox_preds.reshape(-1, 4))
            scores_list.append(scores[pos])
            bboxes_list.append(bboxes[pos])
            if self.use_kps:
                kpss = self._dist2kps(anchor_centers, kps_preds.reshape(-1, 10)).reshape(-1, 5, 2)
                kpss_list.append(kpss[pos])

        if not scores_list:
            return np.zeros((0, 4)), np.zeros((0,)), (np.zeros((0, 5, 2)) if self.use_kps else None)

        scores_all = np.hstack(scores_list)
        bboxes_all = np.vstack(bboxes_list) / scale
        order = scores_all.argsort()[::-1]
        bboxes_all = bboxes_all[order]
        scores_all = scores_all[order]
        kpss_all = None
        if self.use_kps:
            kpss_all = (np.vstack(kpss_list) / scale)[order]

        keep = self._nms(bboxes_all, scores_all)
        bboxes_all = bboxes_all[keep]
        scores_all = scores_all[keep]
        if self.use_kps:
            kpss_all = kpss_all[keep]
        # Clip to image bounds
        bboxes_all[:, 0::2] = np.clip(bboxes_all[:, 0::2], 0, w0 - 1)
        bboxes_all[:, 1::2] = np.clip(bboxes_all[:, 1::2], 0, h0 - 1)
        return bboxes_all, scores_all, kpss_all

    @staticmethod
    def _dist2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
        x1 = points[:, 0] - distance[:, 0]
        y1 = points[:, 1] - distance[:, 1]
        x2 = points[:, 0] + distance[:, 2]
        y2 = points[:, 1] + distance[:, 3]
        return np.stack([x1, y1, x2, y2], axis=-1)

    @staticmethod
    def _dist2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, distance.shape[1], 2):
            out.append(points[:, 0] + distance[:, i])
            out.append(points[:, 1] + distance[:, i + 1])
        return np.stack(out, axis=-1)

    def _nms(self, boxes: np.ndarray, scores: np.ndarray) -> List[int]:
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        keep: List[int] = []
        while order.size > 0:
            i = order[0]
            keep.append(int(i))
            if order.size == 1:
                break
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            order = order[1:][iou <= self.nms_threshold]
        return keep


# ───────────────────────────────────────────────────────────────────────────────
# ArcFace recognizer
# ───────────────────────────────────────────────────────────────────────────────

# Canonical 5-keypoint layout used by ArcFace at 112x112
_ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Umeyama similarity transform (uniform scale + rotation + translation).
    Returns a 2x3 affine matrix suitable for cv2.warpAffine."""
    assert src.shape == dst.shape and src.shape[1] == 2
    src = src.astype(np.float64)
    dst = dst.astype(np.float64)
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    H = src_c.T @ dst_c / src.shape[0]
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, d])
    R = (U @ D @ Vt).T
    var_src = (src_c ** 2).sum() / src.shape[0]
    scale = (S * np.array([1.0, d])).sum() / var_src
    t = dst_mean - scale * (R @ src_mean)
    M = np.zeros((2, 3), dtype=np.float32)
    M[:2, :2] = scale * R
    M[:, 2] = t
    return M


class ArcFaceONNX:
    def __init__(self, model_path: Path):
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, img: np.ndarray, kps: np.ndarray) -> np.ndarray:
        M = _similarity_transform(kps, _ARCFACE_DST)
        aligned = cv2.warpAffine(img, M, (112, 112), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(
            aligned, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
        )
        emb = self.session.run(None, {self.input_name: blob})[0][0]
        n = np.linalg.norm(emb)
        if n < 1e-9:
            return emb.astype(np.float32)
        return (emb / n).astype(np.float32)


# ───────────────────────────────────────────────────────────────────────────────
# Public engine API (preserved from original — drop-in)
# ───────────────────────────────────────────────────────────────────────────────

class DetectedFace:
    __slots__ = ("box", "score", "embedding")

    def __init__(self, box: Tuple[int, int, int, int], score: float, embedding: np.ndarray):
        self.box = box
        self.score = score
        self.embedding = embedding


class FaceEngine:
    _instance: Optional["FaceEngine"] = None
    _lock = threading.Lock()

    def __init__(self):
        det_path, rec_path = _ensure_models()
        self.detector = SCRFD(det_path, input_size=DETECTOR_INPUT_SIZE, threshold=DETECTION_THRESHOLD)
        self.recognizer = ArcFaceONNX(rec_path)

    @classmethod
    def instance(cls) -> "FaceEngine":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def analyze(self, bgr_image: np.ndarray) -> List[DetectedFace]:
        if bgr_image is None or bgr_image.size == 0:
            return []
        bboxes, scores, kpss = self.detector.detect(bgr_image)
        out: List[DetectedFace] = []
        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = [int(v) for v in bbox]
            w, h = max(1, x2 - x1), max(1, y2 - y1)
            if kpss is None:
                continue  # ArcFace alignment requires keypoints
            emb = self.recognizer.embed(bgr_image, kpss[i])
            if emb.shape[0] != EMBEDDING_DIM:
                continue
            out.append(DetectedFace((max(0, x1), max(0, y1), w, h), float(scores[i]), emb))
        return out

    @staticmethod
    def best_match(query: np.ndarray, gallery: List[Tuple[int, np.ndarray]]) -> Tuple[Optional[int], float]:
        if not gallery or query is None:
            return None, 0.0
        mat = np.stack([g[1] for g in gallery], axis=0)
        sims = mat @ query
        idx = int(np.argmax(sims))
        score = float(sims[idx])
        if score >= RECOGNITION_THRESHOLD:
            return gallery[idx][0], score
        return None, score

    @staticmethod
    def vector_to_bytes(v: np.ndarray) -> bytes:
        return v.astype(np.float32).tobytes()

    @staticmethod
    def bytes_to_vector(b: bytes) -> np.ndarray:
        return np.frombuffer(b, dtype=np.float32)

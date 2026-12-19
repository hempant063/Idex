"""
Locate a query image (e.g. a photo of Mt. Everest) inside a large map image.

Two complementary methods:

1. SIFT  (classical, OpenCV)
   ASIFT-style: the query is warped to several simulated viewing angles
   (tilt + rotation), SIFT features from every view are pooled, matched against
   the map with Lowe's ratio test and verified with a RANSAC homography.
   Very precise when the query and map really share local appearance.

2. Deep  (PyTorch, ResNet-50 features)
   Dense, multi-scale template search. Map features are computed once per
   scale and average-pooled over a window the size of the query; the query is
   embedded from many rotated / perspective-warped copies so a different viewing
   angle still lands near one of them. The result is a similarity heat-map.
   Works when SIFT has no matching local corners (different season, style,
   viewing angle), but is less precise.

Coordinates returned are in ORIGINAL map pixels: x = column, y = row.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def limit_size(img: np.ndarray, max_side: int):
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img, s


def to_gray(img_rgb: np.ndarray, clahe: bool = True) -> np.ndarray:
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    if clahe:
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    return g


def homography_from_4(src, dst):
    """Exact 3x3 homography from 4 point pairs (pure numpy, no OpenCV)."""
    A, b = [], []
    for (x, y), (u, v) in zip(np.asarray(src, float), np.asarray(dst, float)):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h = np.linalg.solve(np.array(A), np.array(b))
    return np.append(h, 1.0).reshape(3, 3)


# --------------------------------------------------------------------------- #
# 1. SIFT (ASIFT-style) + RANSAC homography
# --------------------------------------------------------------------------- #
def _make_view(img: np.ndarray, tilt: float, phi: float):
    """Simulate a camera tilt: rotate by phi, squeeze x by 1/tilt. Returns (view, 3x3 matrix)."""
    h, w = img.shape[:2]
    M = np.eye(3)
    if phi:
        R = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), phi, 1.0), [0, 0, 1]])
        M = R @ M
    if tilt > 1:
        M = np.diag([1.0 / tilt, 1.0, 1.0]) @ M
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float).T
    tc = (M @ corners)[:2]
    mn, mx = tc.min(1), tc.max(1)
    T = np.eye(3)
    T[:2, 2] = -mn
    M = T @ M
    size = (int(math.ceil(mx[0] - mn[0])), int(math.ceil(mx[1] - mn[1])))
    src = img
    if tilt > 1:  # anti-alias before squeezing
        src = cv2.GaussianBlur(img, (0, 0), 0.6 * math.sqrt(tilt**2 - 1))
    view = cv2.warpAffine(src, M[:2], size, flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    return view, M


def _rootsift(d: np.ndarray) -> np.ndarray:
    d = d / (np.abs(d).sum(1, keepdims=True) + 1e-7)
    return np.sqrt(d).astype(np.float32)


def sift_locate(query_rgb, map_rgb, ratio=0.78, min_inliers=10, ransac_px=6.0,
                map_max_side=3000, use_tilts=True, clahe=True, point_xy=None) -> dict:
    m_img, s = limit_size(map_rgb, map_max_side)
    q_img, qs = limit_size(query_rgb, 700)
    mg, qg = to_gray(m_img, clahe), to_gray(q_img, clahe)

    # map features (single, un-warped view)
    kp, md = cv2.SIFT_create(nfeatures=40000, contrastThreshold=0.02).detectAndCompute(mg, None)
    if md is None or len(kp) < 4:
        return dict(method="SIFT", found=False, message="No features found in map.")
    mpts = np.float32([k.pt for k in kp])
    md = _rootsift(md)

    # query features pooled over simulated viewpoints
    views = [(1.0, 0)]
    if use_tilts:
        views += [(t, phi) for t in (1.5, 2.5) for phi in range(0, 180, int(round(72 / t)))]
    sift_q = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.02)
    pts, descs = [], []
    for tilt, phi in views:
        v, M = _make_view(qg, tilt, phi)
        k, d = sift_q.detectAndCompute(v, None)
        if d is None or len(k) == 0:
            continue
        p = np.float32([x.pt for x in k])
        Mi = np.linalg.inv(M)
        pts.append((Mi[:2, :2] @ p.T).T + Mi[:2, 2])  # back to original query coords
        descs.append(_rootsift(d))
    if not pts:
        return dict(method="SIFT", found=False, message="No features found in query.")
    qpts, qd = np.vstack(pts).astype(np.float32), np.vstack(descs)

    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
    knn = flann.knnMatch(qd, md, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < 4:
        return dict(method="SIFT", found=False, n_good=len(good),
                    message=f"Only {len(good)} ratio-test matches.")

    src = qpts[[m.queryIdx for m in good]].reshape(-1, 1, 2)
    dst = mpts[[m.trainIdx for m in good]].reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px, maxIters=5000, confidence=0.999)
    if H is None:
        return dict(method="SIFT", found=False, n_good=len(good), message="RANSAC failed.")
    inl = int(mask.sum())
    keep = mask.ravel() > 0
    inl_pts = dst[keep].reshape(-1, 2)                  # matched points on the map (inliers only)
    if len(inl_pts) == 0:
        return dict(method="SIFT", found=False, n_good=len(good), message="No inliers.")

    warn = ""
    if point_xy is not None:
        # project the user's chosen point (query pixels) through the homography
        pq = np.float32([[[point_xy[0] * qs, point_xy[1] * qs]]])
        cx, cy = cv2.perspectiveTransform(pq, H)[0, 0]
        src_in = src[keep].reshape(-1, 2)
        near = float(np.min(np.hypot(src_in[:, 0] - pq[0, 0, 0], src_in[:, 1] - pq[0, 0, 1])))
        if near > 0.35 * max(q_img.shape[:2]):
            warn = " (chosen point is far from any matched feature, so less reliable)"
    else:
        # no point chosen: median of the inlier points (robust, sits on real evidence)
        cx, cy = np.median(inl_pts, axis=0)
    inside = 0 <= cx < mg.shape[1] and 0 <= cy < mg.shape[0]

    # sanity check on the homography footprint (used only for validation, not drawn)
    h, w = q_img.shape[:2]
    poly = cv2.perspectiveTransform(
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H)
    frac = cv2.contourArea(poly) / float(mg.shape[0] * mg.shape[1])
    valid = cv2.isContourConvex(poly.astype(np.float32)) and 1e-5 < frac < 0.5

    found = bool(inl >= min_inliers and valid and inside)
    return dict(method="SIFT", found=found, x=float(cx / s), y=float(cy / s),
                inliers=inl, n_good=len(good),
                message=("OK" + warn) if found else
                f"Rejected: {inl} inliers (need {min_inliers}), "
                f"geometry {'valid' if valid else 'invalid'}, "
                f"point {'inside' if inside else 'outside'} map.")


# --------------------------------------------------------------------------- #
# 2. Deep multi-scale template search (PyTorch)
# --------------------------------------------------------------------------- #
@dataclass
class MapIndex:
    s0: float
    base_shape: tuple
    levels: list = field(default_factory=list)


class DeepLocator:
    WIN = 14      # window = 14 cells * stride 16 = 224 px
    STRIDE = 16

    def __init__(self, pretrained: bool = True):
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        m = torchvision.models.resnet50(weights=w).eval()
        self.body = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool,
                                  m.layer1, m.layer2, m.layer3).to(self.dev).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def _feat(self, batch_rgb: np.ndarray) -> torch.Tensor:
        """batch_rgb: (N,H,W,3) uint8 -> (N,1024,h,w)"""
        x = torch.from_numpy(np.ascontiguousarray(batch_rgb)).to(self.dev)
        x = x.permute(0, 3, 1, 2).float().div(255)
        return self.body((x - self.mean) / self.std)

    # ---- query side ------------------------------------------------------- #
    @staticmethod
    def _rand_persp(img, rng, strength):
        h, w = img.shape[:2]
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        dst = src + (rng.uniform(-strength, strength, (4, 2)) * np.array([w, h])).astype(np.float32)
        M = homography_from_4(src, dst)
        return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    @torch.no_grad()
    def query_descriptors(self, imgs_rgb, rot_step=30, flips=False, n_persp=8, seed=0):
        rng = np.random.default_rng(seed)
        out = []
        for im in imgs_rgb:
            base = cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA)
            variants = []
            for b in ([base, base[:, ::-1]] if flips else [base]):
                b = np.ascontiguousarray(b)
                for a in range(0, 360, rot_step):
                    M = cv2.getRotationMatrix2D((112, 112), a, 1.0)
                    variants.append(cv2.warpAffine(b, M, (224, 224), borderMode=cv2.BORDER_REFLECT))
            for _ in range(n_persp):
                v = self._rand_persp(base, rng, 0.15)
                a = int(rng.integers(0, 360))
                M = cv2.getRotationMatrix2D((112, 112), a, 1.0)
                variants.append(cv2.warpAffine(v, M, (224, 224), borderMode=cv2.BORDER_REFLECT))
            arr = np.stack(variants)
            for i in range(0, len(arr), 16):
                out.append(self._feat(arr[i:i + 16]).mean((2, 3)).cpu())
        return torch.cat(out)  # (N, 1024)

    # ---- map side --------------------------------------------------------- #
    @torch.no_grad()
    def build_index(self, map_rgb, min_frac=0.10, max_frac=0.35, n_scales=5,
                    max_side=1600, max_upscale=2.0, progress=None) -> MapIndex:
        s0 = min(1.0, max_side / max(map_rgb.shape[:2]))
        base = cv2.resize(map_rgb, None, fx=s0, fy=s0, interpolation=cv2.INTER_AREA) if s0 < 1 else map_rgb
        short = min(base.shape[:2])
        idx = MapIndex(s0=s0, base_shape=base.shape[:2])
        for i, obj in enumerate(np.geomspace(min_frac * short, max_frac * short, n_scales)):
            f = min(224.0 / obj, max_upscale)
            scaled = cv2.resize(base, None, fx=f, fy=f,
                                interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
            if min(scaled.shape[:2]) < 224 + 16:
                continue
            feat = self._feat(scaled[None])
            D = F.avg_pool2d(feat, self.WIN, 1)[0]
            idx.levels.append(dict(f=f, obj=224.0 / f, D=D.half().cpu(), mu=D.mean((1, 2)).cpu()))
            del feat, D
            if progress:
                progress((i + 1) / n_scales)
        return idx

    @torch.no_grad()
    def locate(self, index: MapIndex, qraw: torch.Tensor, topk=1, z_thresh=5.0) -> dict:
        Hb, Wb = index.base_shape
        short = min(Hb, Wb)
        heat = np.full((Hb, Wb), -1e9, np.float32)
        size_map = np.zeros((Hb, Wb), np.float32)
        for lv in index.levels:
            D = lv["D"].to(self.dev).float()
            mu = lv["mu"].to(self.dev)
            Dn = F.normalize(D - mu[:, None, None], dim=0)
            q = F.normalize(qraw.to(self.dev) - mu[None], dim=1)
            sim = torch.einsum("nc,chw->nhw", q, Dn).max(0).values.cpu().numpy()
            z = (sim - sim.mean()) / (sim.std() + 1e-6)
            f = lv["f"]
            cell = self.STRIDE / f
            w_, h_ = max(1, round(z.shape[1] * cell)), max(1, round(z.shape[0] * cell))
            zr = cv2.resize(z, (w_, h_), interpolation=cv2.INTER_LINEAR)
            # window j spans 16j..16j+224 px (scaled) -> centre 16j+112 -> cell covers [104, 120] + 16j
            x0 = y0 = int(round((self.WIN * self.STRIDE / 2 - self.STRIDE / 2) / f))
            x1, y1 = min(x0 + w_, Wb), min(y0 + h_, Hb)
            if x1 <= x0 or y1 <= y0:
                continue
            reg = heat[y0:y1, x0:x1]
            zz = zr[: y1 - y0, : x1 - x0]
            m = zz > reg
            reg[m] = zz[m]
            size_map[y0:y1, x0:x1][m] = lv["obj"]

        valid = heat > -1e8
        if not valid.any():
            return dict(method="Deep", found=False, message="Map too small for the chosen scales.")
        heat[~valid] = heat[valid].min()
        sm = cv2.GaussianBlur(heat, (0, 0), max(1.0, 0.01 * short))
        work, peaks = sm.copy(), []
        for _ in range(topk):
            y, x = np.unravel_index(np.argmax(work), work.shape)
            peaks.append(dict(x=float(x / index.s0), y=float(y / index.s0),
                              z=float(sm[y, x]), size=float(size_map[y, x] / index.s0)))
            cv2.circle(work, (int(x), int(y)), int(0.08 * short), float(work.min()), -1)
        hn = (sm - sm.min()) / (sm.max() - sm.min() + 1e-9)
        top = peaks[0]
        return dict(method="Deep", found=top["z"] >= z_thresh, x=top["x"], y=top["y"],
                    z=top["z"], size=top["size"], peaks=peaks, heat=hn,
                    message="OK" if top["z"] >= z_thresh else
                    f"Best z-score {top['z']:.1f} is below threshold {z_thresh}.")


# --------------------------------------------------------------------------- #
# self-test: make a distorted query from a known place in the map
# --------------------------------------------------------------------------- #
def make_synthetic_query(map_rgb, rng, size_px, angle_deg, persp, blur, bright):
    H, W = map_rgb.shape[:2]
    big = int(size_px * 1.7)
    cx = int(rng.integers(big // 2, W - big // 2))
    cy = int(rng.integers(big // 2, H - big // 2))
    crop = map_rgb[cy - big // 2: cy - big // 2 + big, cx - big // 2: cx - big // 2 + big]
    c = big / 2
    R = np.vstack([cv2.getRotationMatrix2D((c, c), angle_deg, 1.0), [0, 0, 1]])
    src = np.array([[0, 0], [big, 0], [big, big], [0, big]], dtype=np.float32)
    dst = src + (rng.uniform(-persp, persp, (4, 2)) * big).astype(np.float32)
    P = homography_from_4(src, dst) @ R
    q = cv2.warpPerspective(crop, P, (big, big), borderMode=cv2.BORDER_REFLECT)
    o = (big - size_px) // 2
    q = q[o:o + size_px, o:o + size_px].astype(np.float32)
    q = q * rng.uniform(1 - bright, 1 + bright) + rng.uniform(-40 * bright, 40 * bright)
    q = np.clip(q, 0, 255).astype(np.uint8)
    if blur > 0:
        q = cv2.GaussianBlur(q, (0, 0), blur)
    return q, (cx, cy)
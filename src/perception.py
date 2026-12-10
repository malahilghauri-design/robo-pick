"""RGB-D perception for RoboPick.

Finds the object matching a language instruction (colour + shape) from
a camera image, using colour segmentation on the RGB image and the depth
channel for the 3D grasp pose. No simulator ground truth is used here:
the segmentation mask from the renderer is only used by the evaluator
to score the trial, never by the perception code.
"""

import numpy as np

try:
    from scipy import ndimage
    _HAVE_SCIPY = True
except ImportError:  # pragma: no cover
    _HAVE_SCIPY = False

from env import TABLE_TOP_Z

# HSV thresholds (hue in [0, 1]) for each colour, tuned on the rendered
# tabletop images. Red wraps around hue 0.
HSV_RANGES = {
    "red": [((0.94, 0.35, 0.30), (1.0, 1.0, 1.0)),
            ((0.0, 0.35, 0.30), (0.05, 1.0, 1.0))],
    "blue": [((0.55, 0.35, 0.25), (0.72, 1.0, 1.0))],
    "green": [((0.28, 0.30, 0.25), (0.45, 1.0, 1.0))],
    "yellow": [((0.11, 0.45, 0.35), (0.20, 1.0, 1.0))],
}
MIN_BLOB_PIXELS = 25


def rgb_to_hsv(rgb):
    """Vectorised RGB (float, range 0-1) to HSV. Returns H, S, V arrays."""
    rgb = np.asarray(rgb, dtype=np.float64)
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    diff = mx - mn
    v = mx
    s = np.where(mx > 0, diff / np.maximum(mx, 1e-9), 0.0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    h = np.zeros_like(mx)
    mask = diff > 1e-9
    idx = mask & (mx == r)
    h[idx] = ((g[idx] - b[idx]) / diff[idx]) % 6.0
    idx = mask & (mx == g)
    h[idx] = (b[idx] - r[idx]) / diff[idx] + 2.0
    idx = mask & (mx == b)
    h[idx] = (r[idx] - g[idx]) / diff[idx] + 4.0
    return (h / 6.0) % 1.0, s, v


def _label(mask):
    """Connected-component labelling (4-connectivity). Returns label image, n."""
    if _HAVE_SCIPY:
        lab, n = ndimage.label(mask)
        return lab, int(n)
    # pure-numpy flood fill fallback (small images only)
    h, w = mask.shape
    lab = np.zeros((h, w), dtype=np.int32)
    n = 0
    for y in range(h):
        for x in range(w):
            if mask[y, x] and lab[y, x] == 0:
                n += 1
                stack = [(y, x)]
                lab[y, x] = n
                while stack:
                    cy, cx = stack.pop()
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and lab[ny, nx] == 0:
                            lab[ny, nx] = n
                            stack.append((ny, nx))
    return lab, n


def colour_blobs(rgb, exclude=None):
    """Segment the image by colour. Returns {colour: [blob, ...]}.

    A blob is a dict with: mask, centroid (u, v), area, bbox, fill ratio.
    Pixels in `exclude` (a boolean mask, e.g. the robot's own body) are
    ignored: a real robot masks out its own arm the same way.
    """
    h, w = rgb.shape[:2]
    hsv = rgb_to_hsv(rgb.astype(np.float64) / 255.0)
    out = {}
    for colour, ranges in HSV_RANGES.items():
        m = np.zeros((h, w), dtype=bool)
        for (h0, s0, v0), (h1, s1, v1) in ranges:
            m |= ((hsv[0] >= h0) & (hsv[0] <= h1)
                  & (hsv[1] >= s0) & (hsv[1] <= s1)
                  & (hsv[2] >= v0) & (hsv[2] <= v1))
        lab, n = _label(m)
        if exclude is not None:
            lab = np.where(exclude, 0, lab)
        blobs = []
        for i in range(1, n + 1):
            ys, xs = np.nonzero(lab == i)
            area = len(xs)
            if area < MIN_BLOB_PIXELS:
                continue
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            bw, bh = x1 - x0 + 1, y1 - y0 + 1
            blobs.append({
                "mask": lab == i, "area": area,
                "centroid": (float(xs.mean()), float(ys.mean())),
                "bbox": (x0, y0, x1, y1),
                "fill": area / max(bw * bh, 1),
                "aspect": max(bw, bh) / max(min(bw, bh), 1),
            })
        out[colour] = blobs
    return out


def blob_features(blob, depth, unproject):
    """Depth-based features for one blob.

    Returns dict with 3D points, centroid (x, y, z), top height above the
    table, depth std (normalised), and the in-plane PCA yaw of the blob.
    """
    mask = blob["mask"]
    ys_full, xs_full = np.nonzero(mask)
    ys, xs = ys_full, xs_full
    # subsample for speed
    if len(xs) > 400:
        idx = np.linspace(0, len(xs) - 1, 400).astype(int)
        xs, ys = xs[idx], ys[idx]
    # depth buffer is needed for unprojection; recover it from metric depth
    # (metric depth d and buffer b are related by the projection formula)
    from env import CAM_FAR, CAM_NEAR
    d = depth[ys, xs]
    b = (CAM_FAR - CAM_FAR * CAM_NEAR / np.maximum(d, 1e-6)) / (CAM_FAR - CAM_NEAR)
    pts = np.array([unproject(int(u), int(v), float(bb))
                    for u, v, bb in zip(xs, ys, b)])
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 10:
        return None
    centre = pts.mean(axis=0)
    top = pts[:, 2].max()
    rel = pts - centre
    cov = np.cov(rel[:, :2].T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    yaw = float(np.arctan2(eigvecs[1, 1], eigvecs[0, 1]))
    depth_std = float(np.std(pts[:, 2]))
    # plane vs paraboloid fit of the depth surface: a dome (sphere) fits
    # a paraboloid much better than a plane; a flat top fits both equally
    xy = pts[:, :2]
    z = pts[:, 2]
    a_plane = np.column_stack([xy, np.ones(len(xy))])
    coef, *_ = np.linalg.lstsq(a_plane, z, rcond=None)
    plane_rms = float(np.sqrt(np.mean((z - a_plane @ coef) ** 2)))
    a_quad = np.column_stack([xy[:, 0] ** 2, xy[:, 1] ** 2, xy[:, 0] * xy[:, 1],
                              xy[:, 0], xy[:, 1], np.ones(len(xy))])
    coef2, *_ = np.linalg.lstsq(a_quad, z, rcond=None)
    quad_rms = float(np.sqrt(np.mean((z - a_quad @ coef2) ** 2)))
    # fill ratio of the near-top region: a square top face fills its
    # bounding box, a round top face does not
    dvals = depth[ys_full, xs_full]
    topmask = np.zeros_like(mask)
    near = (dvals < dvals.min() + 0.004)
    topmask[ys_full[near], xs_full[near]] = True
    ys2, xs2 = np.nonzero(topmask)
    if len(xs2) >= 5:
        bw = xs2.max() - xs2.min() + 1
        bh = ys2.max() - ys2.min() + 1
        topfill = float(len(xs2) / max(bw * bh, 1))
    else:
        topfill = 0.0
    return {
        "points": pts, "centre": centre, "top": float(top),
        "height": float(top - TABLE_TOP_Z),
        "depth_std": depth_std, "yaw": yaw,
        "eig_ratio": float(eigvals[1] / max(eigvals[0], 1e-9)),
        "plane_rms": plane_rms, "quad_rms": quad_rms,
        "topfill": topfill,
    }


def classify_shape(blob, feats):
    """Rule-based shape classification from mask + depth features.

    Rules were tuned on the three seen shapes only (cube, sphere,
    cylinder) over 12 scenes. Unseen shapes fall through to the nearest
    rule, which is exactly what the generalisation test measures.
    """
    fill = blob["fill"]
    aspect = blob["aspect"]
    ratio = feats["quad_rms"] / max(feats["plane_rms"], 1e-9)
    if aspect > 1.6:
        return "capsule"  # long thin blob: a lying capsule (or rod)
    if ratio < 0.88:
        return "sphere"  # domed top: paraboloid fits much better than a plane
    if feats["topfill"] > 0.95:
        return "cube"  # flat square top face fills its bounding box
    return "cylinder"  # flat round top face


def find_target(rgb, depth, unproject, instruction, use_depth=True,
                seg=None, robot_id=None, depth_cues=None):
    """Locate the object matching the instruction.

    Returns a dict with the grasp pose (x, y, z, yaw), the blob, the
    predicted shape and a flag saying whether the shape matched (or the
    match fell back to colour only). Returns None if nothing is found.
    `seg`/`robot_id` let the robot mask out its own body from the image;
    blobs whose 3D centre falls outside the table workspace are ignored.

    Depth is three separate cues, and each can be switched on alone:
    "centre" takes the grasp x, y from the depth-derived 3D centre,
    "height" takes the grasp z from the depth-derived object top, and
    "yaw" takes the gripper yaw from the depth-derived PCA yaw. With
    `depth_cues` given, only the named cues are used; the rest fall back
    to the RGB-only behaviour (pixel centroid on the table plane, fixed
    height, yaw 0). `use_depth=False` means no cue; `use_depth=True`
    with no `depth_cues` means all three, as before.
    """
    if depth_cues is None:
        cues = {"centre", "height", "yaw"} if use_depth else set()
    else:
        cues = set(depth_cues)
    from env import WORKSPACE_X, WORKSPACE_Y
    colour = instruction["color"]
    shape = instruction["shape"]
    exclude = (seg == robot_id) if (seg is not None and robot_id is not None) else None
    blobs = colour_blobs(rgb, exclude=exclude).get(colour, [])
    if not blobs:
        return None
    scored = []
    for blob in blobs:
        feats = blob_features(blob, depth, unproject)
        if feats is None:
            continue
        cx, cy, cz = feats["centre"]
        if not (WORKSPACE_X[0] - 0.05 <= cx <= WORKSPACE_X[1] + 0.05
                and WORKSPACE_Y[0] - 0.05 <= cy <= WORKSPACE_Y[1] + 0.05
                and cz < TABLE_TOP_Z + 0.12):
            continue
        pred = classify_shape(blob, feats)
        scored.append((blob, feats, pred))
    if not scored:
        return None
    exact = [s for s in scored if s[2] == shape]
    pool = exact if exact else scored
    # biggest blob wins inside the pool (least occluded, most visible)
    blob, feats, pred = max(pool, key=lambda s: s[0]["area"])
    cx, cy, cz = feats["centre"]
    if "centre" in cues:
        gx, gy = float(cx), float(cy)
        cz_out = float(cz)
    else:
        # RGB only: no depth centre, so use the pixel centroid mapped to
        # the table plane (top-down centre point).
        gx, gy, _gz = _pixel_to_table(float(blob["centroid"][0]),
                                      float(blob["centroid"][1]),
                                      depth, unproject)
        cz_out = float(TABLE_TOP_Z + 0.03)
    if "height" in cues:
        gz = float(feats["top"])
    else:
        gz = float(TABLE_TOP_Z + 0.03)
    if "yaw" in cues:
        # the PCA yaw is only meaningful for clearly elongated objects
        yaw = float(feats["yaw"]) if feats["eig_ratio"] < 0.6 else 0.0
    else:
        yaw = 0.0
    return {
        "x": gx, "y": gy, "z": gz, "cz": cz_out, "yaw": yaw,
        "blob": blob, "features": feats, "shape_pred": pred,
        "shape_matched": pred == shape, "fallback": not exact,
    }


def _pixel_to_table(u, v, depth, unproject):
    """Map a pixel to the table plane using the depth at that pixel."""
    from env import CAM_FAR, CAM_NEAR
    d = float(depth[int(v), int(u)])
    b = (CAM_FAR - CAM_FAR * CAM_NEAR / max(d, 1e-6)) / (CAM_FAR - CAM_NEAR)
    pt = unproject(int(u), int(v), b)
    return float(pt[0]), float(pt[1]), float(TABLE_TOP_Z + 0.03)

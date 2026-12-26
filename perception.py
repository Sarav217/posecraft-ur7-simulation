"""
perception.py - RGB-D -> list of detected parts with a full 6D pose.

Pipeline (classic, no training data needed):
  1. depth image (metres) -> 3D points in the camera frame (pinhole model)
  2. camera frame -> world frame (known overhead camera pose)
  3. drop the table: keep points higher than TABLE_TOP_Z + MIN_OBJECT_HEIGHT
  4. split the remaining pixels into blobs (connected components on the
     height map, with a height-jump cut so touching/overlapping parts separate)
  5. per blob: PCA on the 3D points -> orientation; a plane fit on the top
     surface -> tilt (roll/pitch); extents along the axes -> size
  6. match the size against the part library -> class + confidence

The 6D pose returned is position (x, y, z of the part centre) + rotation
matrix R whose columns are the part's long, mid and short axes.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

import config


@dataclass
class Part:
    centre: np.ndarray                  # world xyz of the part centre (m)
    R: np.ndarray                       # 3x3, columns = long, mid, short axis
    dims: tuple                         # (long, mid, short) extents (m)
    top_z: float                        # highest point (m)
    tilt: float                         # angle of top surface vs horizontal (rad)
    normal: np.ndarray                  # top-surface normal (points up)
    n_points: int
    label: str = "unknown"
    confidence: float = 0.0
    colour_hue: float | None = None
    pixels: np.ndarray = field(default=None, repr=False)

    @property
    def yaw(self):
        """Heading of the long axis in the table plane (rad)."""
        return math.atan2(self.R[1, 0], self.R[0, 0])

    def summary(self):
        x, y, z = self.centre
        return (f"{self.label:15s} conf={self.confidence:.2f} at ({x:.3f},{y:.3f},{z:.3f}) "
                f"yaw={math.degrees(self.yaw):+6.1f} tilt={math.degrees(self.tilt):4.1f} deg "
                f"dims={tuple(round(d * 1000) for d in self.dims)} mm")


# ------------------------------------------------------------------ geometry
def intrinsics(width, height, vfov_deg):
    """Pinhole fx, fy, cx, cy from the vertical field of view (square pixels)."""
    fy = (height / 2) / math.tan(math.radians(vfov_deg) / 2)
    return fy, fy, (width - 1) / 2, (height - 1) / 2


def depth_to_world(depth, vfov_deg, cam_pos, cam_R):
    """HxW depth (m) -> HxWx3 world points (NaN where depth is invalid)."""
    h, w = depth.shape
    fx, fy, cx, cy = intrinsics(w, h, vfov_deg)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    d = np.where((depth > 0.05) & (depth < config.MAX_DEPTH_M), depth, np.nan)
    pts_cam = np.stack([(u - cx) * d / fx, (v - cy) * d / fy, d], axis=-1)
    return pts_cam @ np.asarray(cam_R).T + np.asarray(cam_pos)


# ------------------------------------------------------------------ segmentation
def segment(world_pts, zone=None, min_z=None, max_z=None):
    """Label image of object blobs above the table inside the pick zone."""
    x, y, z = world_pts[..., 0], world_pts[..., 1], world_pts[..., 2]
    x0, x1, y0, y1 = zone or config.PICK_ZONE
    min_z = config.TABLE_TOP_Z + config.MIN_OBJECT_HEIGHT if min_z is None else min_z
    # max_z ignores things in the air: the arm, and a part held in the gripper
    max_z = config.TABLE_TOP_Z + config.MAX_PART_HEIGHT if max_z is None else max_z
    mask = ((z > min_z) & (z < max_z) & (x > x0) & (x < x1)
            & (y > y0) & (y < y1))
    mask = ndimage.binary_opening(mask, iterations=1)

    # Cut along height jumps so two touching parts of different heights split.
    # A real edge between two parts is a sudden height step (> 8 mm between
    # neighbouring pixels); a steep but continuous slope (leaning plate) is
    # only ~3 mm per pixel, so it stays in one piece.
    zf = np.nan_to_num(z, nan=0.0)
    dx = np.abs(np.diff(zf, axis=1, append=zf[:, -1:]))
    dy = np.abs(np.diff(zf, axis=0, append=zf[-1:, :]))
    jump = (dx > 0.008) | (dy > 0.008)
    labels, n = ndimage.label(mask & ~jump)
    # Give the cut-line pixels back to the nearest blob.
    if n:
        _, (iy, ix) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
        labels = np.where(mask, labels[iy, ix], 0)
    return labels, n


# ------------------------------------------------------------------ pose
def fit_pose(pts, base_z=None):
    """6D pose of one blob from its 3D points (N x 3).

    base_z = the surface the part rests on (table, or the part underneath).
    """
    base_z = config.TABLE_TOP_Z if base_z is None else base_z
    centre_xy = pts[:, :2].mean(axis=0)
    top_z = np.percentile(pts[:, 2], 98)

    # Plate test: if ALL visible points lie on one plane, that plane is the
    # part's face, however steep (a leaning cover plate shows its face).
    c_all = pts.mean(axis=0)
    _, s_all, vt_all = np.linalg.svd(pts - c_all, full_matrices=False)
    planar = s_all[2] < 0.2 * s_all[1]
    if planar:
        c, n = c_all, vt_all[2]
    else:
        # Boxy part: fit the top face = points within 6 mm of the highest.
        top = pts[pts[:, 2] > top_z - 0.006]
        if len(top) < 10:
            top = pts
        c = top.mean(axis=0)
        _, _, vt = np.linalg.svd(top - c, full_matrices=False)
        n = vt[2]
    normal = n if n[2] > 0 else -n
    tilt = math.acos(min(1.0, abs(normal[2])))

    # In-plane axes: PCA of the points projected on the top plane. For a
    # boxy part use only its top face: a side wall seen at an angle pulls
    # the long axis off (yaw wrong by 30 deg on an off-centre housing).
    axis_pts = pts
    if not planar:
        top_only = pts[pts[:, 2] > top_z - 0.006]
        if len(top_only) >= 10:
            axis_pts = top_only
    proj = axis_pts - np.outer((axis_pts - c) @ normal, normal)
    _, _, vt2 = np.linalg.svd(proj - proj.mean(axis=0))
    a_long = vt2[0] - normal * vt2[0].dot(normal)
    a_long /= np.linalg.norm(a_long)
    a_mid = np.cross(normal, a_long)
    R = np.column_stack([a_long, a_mid, normal])

    local = (pts - pts.mean(axis=0)) @ R
    ext = np.percentile(local, 99, axis=0) - np.percentile(local, 1, axis=0)
    if not planar:
        # Footprint from the top face only: side walls and mixed edge pixels
        # (seen at an angle) would otherwise make the part look wider.
        top_pts = pts[pts[:, 2] > top_z - 0.006]
        if len(top_pts) >= 10:
            lt = (top_pts - top_pts.mean(axis=0)) @ R
            ext[:2] = np.percentile(lt[:, :2], 99, axis=0) - np.percentile(lt[:, :2], 1, axis=0) + 0.002
    # Seen from above we only see the top, so the thickness is height above
    # the table measured along the normal.
    if planar and tilt > math.radians(25):
        thickness = ext[2]
    else:
        # A tilted part rises L*sin(tilt) just from its slope; remove that
        # rise so a leaning 8 mm plate is not measured as a 30 mm block.
        downhill = normal[:2] / (np.linalg.norm(normal[:2]) + 1e-9)
        k = 0 if abs(R[:2, 0] @ downhill) >= abs(R[:2, 1] @ downhill) else 1
        rise = ext[k] * math.sin(tilt)
        thickness = max(ext[2], ((top_z - base_z) - rise) / math.cos(tilt))
    dims = sorted([ext[0], ext[1], thickness], reverse=True)
    centre = np.array([centre_xy[0], centre_xy[1], top_z - thickness / 2])
    return centre, R, tuple(dims), top_z, tilt, normal


# ------------------------------------------------------------------ overlaps
LAYER_GAP = 0.010          # a step this tall inside a blob = one part on another


def split_layers(world, pix):
    """Split a blob whose top layer and lower layer are different parts.

    Returns a list of pixel masks (never drops pixels): the top part first,
    then each remaining piece. A single part, or a leaning plate (continuous
    slope, no flat lower layer), comes back as one mask.
    """
    z = world[..., 2]
    zb = z[pix]
    zb = zb[~np.isnan(zb)]
    if len(zb) < 2 * config.MIN_BLOB_PIXELS:
        return [pix]
    top_z = np.percentile(zb, 98)
    lower = pix & (z <= top_z - LAYER_GAP)
    if (pix & (z > top_z - 0.006)).sum() < config.MIN_BLOB_PIXELS or lower.sum() < 0.25 * pix.sum():
        return [pix]
    low_z = z[lower]
    level = np.percentile(low_z, 75)
    if np.mean(np.abs(low_z - level) < 0.004) < 0.6:        # a slope, not a flat layer
        return [pix]
    upper = pix & (z > level + 0.004)                       # top part incl. its side walls
    lab, n = ndimage.label(upper)
    if n == 0:
        return [pix]
    biggest = 1 + int(np.argmax(ndimage.sum(upper, lab, range(1, n + 1))))
    top_part = lab == biggest
    rest, m = ndimage.label(pix & ~top_part)
    pieces = [rest == i for i in range(1, m + 1) if (rest == i).sum() >= config.MIN_BLOB_PIXELS]
    return [top_part] + pieces


def support_height(world, pix):
    """What does this part rest on?  Look at a ring of pixels just outside it.

    Lying ACROSS another part shows that lower part on two OPPOSITE sides of
    the outline -> return its height. Standing NEXT to a lower part shows it
    on one side only -> the part stands on the table.
    """
    z = world[..., 2]
    top_z = np.nanpercentile(z[pix], 98)
    ring = ndimage.binary_dilation(pix, iterations=3) & ~pix
    zr = np.nan_to_num(z, nan=0.0)
    under = ring & (zr > config.TABLE_TOP_Z + 0.005) & (zr < top_z - 0.008)
    if under.sum() < 0.10 * ring.sum():
        return config.TABLE_TOP_Z
    vy, vx = np.nonzero(pix)
    ry, rx = np.nonzero(ring)
    uy, ux = np.nonzero(under)
    sector = lambda yy, xx: (((np.arctan2(yy - vy.mean(), xx - vx.mean()) + np.pi) / (np.pi / 4)).astype(int) % 8)
    ring_count = np.bincount(sector(ry, rx), minlength=8)
    under_count = np.bincount(sector(uy, ux), minlength=8)
    covered = under_count > 0.5 * np.maximum(ring_count, 1)  # sector mostly "part below"
    if any(covered[s] and covered[(s + 4) % 8] for s in range(8)):
        return float(np.median(zr[under]))
    return config.TABLE_TOP_Z


def make_part(world, piece, rgb=None):
    """Fit pose + classify one pixel mask; None if too few valid points."""
    base_z = support_height(world, piece)
    pts = world[piece]
    pts = pts[~np.isnan(pts).any(axis=1)]
    if len(pts) < config.MIN_BLOB_PIXELS:
        return None
    centre, R, dims, top_z, tilt, normal = fit_pose(pts, base_z)
    label, conf = classify(dims)
    hue = hue_of(rgb, piece) if rgb is not None and rgb.shape[:2] == piece.shape else None
    return Part(centre, R, dims, top_z, tilt, normal, len(pts), label, conf, hue, piece)


def split_by_height(world, pix):
    """Otsu threshold on height -> high and low pieces (connected components)."""
    z = world[..., 2]
    zb = z[pix]
    zb = zb[~np.isnan(zb)]
    hist, edges = np.histogram(zb, bins=32)
    mids = (edges[:-1] + edges[1:]) / 2
    best_t, best_var = None, -1.0
    for i in range(1, 32):                      # Otsu: maximise between-class variance
        w0, w1 = hist[:i].sum(), hist[i:].sum()
        if w0 == 0 or w1 == 0:
            continue
        m0 = (hist[:i] * mids[:i]).sum() / w0
        m1 = (hist[i:] * mids[i:]).sum() / w1
        var = w0 * w1 * (m0 - m1) ** 2
        if var > best_var:
            best_t, best_var = edges[i], var
    if best_t is None:
        return []
    zf = np.nan_to_num(z, nan=0.0)
    pieces = []
    for side in (pix & (zf > best_t), pix & (zf <= best_t)):
        lab, n = ndimage.label(side)
        for i in range(1, n + 1):
            if (lab == i).sum() >= config.MIN_BLOB_PIXELS:
                pieces.append(lab == i)
    return pieces


# ------------------------------------------------------------------ classification
def classify(dims):
    """Nearest part in the library by size; confidence falls off with error."""
    best, best_err = "unknown", 1e9
    for name, spec in config.PART_LIBRARY.items():
        err = float(np.max(np.abs(np.array(dims) - np.array(spec["dims"]))))
        if err < best_err:
            best, best_err = name, err
    conf = max(0.0, 1.0 - best_err / (2 * config.DIM_TOLERANCE))
    if conf < config.MIN_CLASS_CONFIDENCE:
        return "unknown", conf
    return best, conf


def hue_of(rgb, pixels):
    """Median hue (0-180, OpenCV convention) of a blob, or None."""
    if rgb is None:
        return None
    import cv2
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return float(np.median(hsv[pixels][:, 0]))


# ------------------------------------------------------------------ entry point
def detect_parts(depth, rgb=None, vfov_deg=None, cam_pos=None, cam_R=None, zone=None, min_z=None, max_z=None):
    """Depth (HxW metres) [+ aligned RGB] -> list[Part], topmost first.

    Topmost-first matters for overlapping parts: we always pick the one on
    top, so we never pull a part out from under another one.
    """
    vfov_deg = vfov_deg or config.DEPTH_VFOV_DEG
    cam_pos = config.OVERHEAD_CAM_POS if cam_pos is None else cam_pos
    cam_R = config.OVERHEAD_CAM_R if cam_R is None else cam_R
    world = depth_to_world(np.asarray(depth, float), vfov_deg, cam_pos, cam_R)
    labels, n = segment(world, zone, min_z, max_z)
    parts = []
    for k in range(1, n + 1):
        pix = labels == k
        if pix.sum() < config.MIN_BLOB_PIXELS:
            continue
        for piece in split_layers(world, pix):
            part = make_part(world, piece, rgb)
            if part is None:
                continue
            if part.label == "unknown":
                # Maybe two touching parts with no sharp edge between them
                # (e.g. a plate leaning on a block): try splitting by height.
                sub = [make_part(world, m, rgb) for m in split_by_height(world, piece)]
                sub = [q for q in sub if q is not None]
                if any(q.label != "unknown" for q in sub):
                    parts.extend(sub)
                    continue
            parts.append(part)
    parts.sort(key=lambda p: -p.top_z)
    return parts


def zone_volume(depth, zone, base_z, max_z=None, vfov_deg=None):
    """Approximate volume (m^3) of material above base_z inside an xy zone.

    Used to verify a place: the bin's volume must grow after a drop. Unlike
    counting blobs, this still works when parts touch each other in the bin.
    """
    depth = np.asarray(depth, float)
    h, w = depth.shape
    world = depth_to_world(depth, vfov_deg or config.DEPTH_VFOV_DEG,
                           config.OVERHEAD_CAM_POS, config.OVERHEAD_CAM_R)
    x0, x1, y0, y1 = zone
    max_z = base_z + config.MAX_PART_HEIGHT if max_z is None else max_z
    x, y, z = world[..., 0], world[..., 1], world[..., 2]
    sel = (x > x0) & (x < x1) & (y > y0) & (y < y1) & (z > base_z + 0.003) & (z < max_z)
    fx = intrinsics(w, h, vfov_deg or config.DEPTH_VFOV_DEG)[0]
    pixel_area = (depth[sel] / fx) ** 2                 # footprint of one pixel on the scene
    return float(np.sum((z[sel] - base_z) * pixel_area))

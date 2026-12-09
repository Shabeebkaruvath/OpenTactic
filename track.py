"""
Football tracker PRO v3 (Single Annotated Video + Two-Stage Segmentation + Team Graphs)
- Two-stage Jersey Segmentation:
    1) YOLO-seg isolates the primary player's silhouette (removes overlapping players).
    2) SegFormer-B2 parses exact upper-clothes pixels inside that silhouette.
- Team Classification: SigLIP embedding of tightly cropped shirt + Lab colour -> PCA -> KMeans(2),
    decided per ReID track via margin-weighted voting.
- Referees: 1 sticky main referee on the pitch (REF) + assistant referees outside (AR).
- Goalkeepers: detected by class OR odd kit colour, assigned to the team defending that goal.
- Team Graph: each team's players form a graph (nodes = players, edges = neighbor gaps,
    edge weights = approximate distance in meters).
- Ground border is used internally for filtering only (never drawn on video).

Setup:  pip install transformers huggingface_hub ultralytics boxmot scikit-learn opencv-python torch
Run:    python track_pro.py --video "sample.mp4" --out "output_annotated.mp4" --show
"""
import argparse
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from ultralytics import YOLO

CODE = {"player": 0, "goalkeeper": 1, "referee": 2}
KIND = {v: k for k, v in CODE.items()}

COL = {
    1: (255, 120, 0),            # Team 1 - blue-ish
    2: (0, 0, 255),              # Team 2 - red
    "referee": (0, 255, 255),    # Main referee - yellow
    "assistant": (0, 165, 255),  # Assistant referees - orange
    "unknown": (160, 160, 160),  # Unassigned player - grey
    "ball": (255, 0, 255),       # Ball - magenta
}
EDGE_COL = {
    1: (255, 190, 90),           # Team 1 graph edge - light blue
    2: (110, 110, 255),          # Team 2 graph edge - light red
}
FONT = cv2.FONT_HERSHEY_SIMPLEX
MIN_GREEN = 0.25
PARSER = None


# ----------------------------------------------------------------- field (internal only)
def find_green_hue(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 1] > 50) & (hsv[..., 2] > 40)
    h = hsv[..., 0][m]
    h = h[(h > 25) & (h < 95)]
    if h.size == 0:
        return 60
    return int(np.argmax(np.bincount(h.astype(np.int64), minlength=180)))


def green_mask(img, h0, tol):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lo = np.array([max(h0 - tol, 0), 40, 30])
    hi = np.array([min(h0 + tol, 179), 255, 255])
    return cv2.inRange(hsv, lo, hi)


def field_polygon(frame, h0, tol):
    s = 0.5
    small = cv2.resize(frame, None, fx=s, fy=s)
    m = green_mask(small, h0, tol)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    poly = cv2.approxPolyDP(hull, 0.01 * cv2.arcLength(hull, True), True)
    return (poly.reshape(-1, 2) / s).astype(np.int32)


def point_in_field(poly, x, y, margin=0):
    if poly is None:
        return True
    d = cv2.pointPolygonTest(poly.astype(np.float32), (float(x), float(y)), True)
    return d >= -margin


def on_pitch(frame, poly, box, h0, tol, margin=0):
    """Feet inside the field area AND grass around the feet (filters crowd/gallery)."""
    if not point_in_field(poly, (box[0] + box[2]) / 2, box[3], margin):
        return False
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    w, h = x2 - x1, y2 - y1
    xa, xb = max(x1 - int(0.3 * w), 0), min(x2 + int(0.3 * w), W)
    ya, yb = max(y2 - int(0.08 * h), 0), min(y2 + int(0.12 * h), H)
    if yb <= ya or xb <= xa:
        return False
    roi = frame[ya:yb, xa:xb]
    return float((green_mask(roi, h0, tol) > 0).mean()) >= MIN_GREEN


# ----------------------------------------------------------------- models
def load_football_model(spec):
    if spec.startswith("hf:"):
        from huggingface_hub import snapshot_download
        d = Path(snapshot_download(spec[3:]))
        pts = sorted(d.rglob("*.pt"),
                     key=lambda p: (p.name != "best.pt", len(str(p))))
        if not pts:
            sys.exit(f"No .pt weights found in {spec}. Download a .pt manually "
                     f"and pass --football-model path/to/file.pt")
        print("Using weights:", pts[0])
        spec = str(pts[0])
    return YOLO(spec)


def resolve_classes(model):
    ids = {}
    for i, n in model.names.items():
        k = str(n).lower()
        if "ball" in k:
            ids["ball"] = int(i)
        elif "keeper" in k or "goalie" in k:
            ids["goalkeeper"] = int(i)
        elif "ref" in k or "linesm" in k:
            ids["referee"] = int(i)
        elif "player" in k:
            ids["player"] = int(i)
    return ids


class SigLIP:
    def __init__(self, model_name="google/siglip-base-patch16-224"):
        from transformers import AutoImageProcessor, SiglipVisionModel
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading SigLIP ({model_name}) on {self.dev}")
        self.proc = AutoImageProcessor.from_pretrained(model_name)
        self.model = SiglipVisionModel.from_pretrained(model_name).to(self.dev).eval()

    @torch.no_grad()
    def embed(self, imgs_bgr, bs=32):
        out = []
        for i in range(0, len(imgs_bgr), bs):
            rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in imgs_bgr[i:i + bs]]
            inp = self.proc(images=rgb, return_tensors="pt").to(self.dev)
            res = self.model(**inp)
            emb = res.pooler_output if getattr(res, "pooler_output", None) is not None else res.last_hidden_state.mean(dim=1)
            emb = torch.nn.functional.normalize(emb, dim=-1)
            out.append(emb.cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, 768))


def detect_all(model, ids, frame, conf, imgsz):
    r = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
    kind_of = {v: k for k, v in ids.items()}
    people, balls = [], []
    for b, c, cf in zip(r.boxes.xyxy.cpu().numpy(),
                        r.boxes.cls.cpu().numpy().astype(int),
                        r.boxes.conf.cpu().numpy()):
        k = kind_of.get(int(c))
        if k is None:
            continue
        if k == "ball":
            balls.append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, float(cf),
                          float(b[2] - b[0]), float(b[3] - b[1])))
        else:
            people.append((b, float(cf), k))
    return people, balls


# ----------------------------------------------------------------- 2-stage jersey segmentation
class HumanParser:
    """SegFormer-B2 clothes segmentation: extracts exact shirt pixels (label 4 / 7)."""

    def __init__(self, size_h=384):
        from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor
        name = "mattmdjaga/segformer_b2_clothes"
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading human-parsing model ({name}) on {self.dev}")
        self.proc = SegformerImageProcessor.from_pretrained(name)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(name).to(self.dev).eval()
        self.h = size_h

    @torch.no_grad()
    def shirt_masks(self, crops, bs=16):
        out = []
        for i in range(0, len(crops), bs):
            batch = crops[i:i + bs]
            rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in batch]
            inp = self.proc(images=rgb, size={"height": self.h, "width": self.h // 2},
                            return_tensors="pt").to(self.dev)
            logits = self.model(**inp).logits
            for c, lg in zip(batch, logits):
                up = torch.nn.functional.interpolate(
                    lg[None], size=c.shape[:2], mode="bilinear", align_corners=False)
                pred = up.argmax(dim=1)[0].cpu().numpy()
                m = ((pred == 4) | (pred == 7)).astype(np.uint8) * 255
                out.append(cv2.erode(m, np.ones((3, 3), np.uint8)))
        return out


def player_crop(frame, box, pad=0.04):
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    w = x2 - x1
    xa, xb = max(int(x1 - pad * w), 0), min(int(x2 + pad * w), W)
    ya, yb = max(int(y1), 0), min(int(y2), H)
    c = frame[ya:yb, xa:xb]
    return c if c.size and c.shape[0] >= 24 and c.shape[1] >= 12 else None


def person_masks(seg_model, crops, imgsz):
    """Isolate the primary person silhouette in each crop (filters neighboring players)."""
    if seg_model is None or not crops:
        return [None] * len(crops)
    res = seg_model.predict(crops, classes=[0], imgsz=imgsz, conf=0.25, verbose=False)
    out = []
    for c, r in zip(crops, res):
        h, w = c.shape[:2]
        best, best_score = None, 0.25
        if r.masks is not None:
            for poly in r.masks.xy:
                if len(poly) < 3:
                    continue
                M = np.zeros((h, w), np.uint8)
                cv2.fillPoly(M, [poly.astype(np.int32)], 255)
                # Score by torso-center coverage minus border bleed from adjacent players
                center_ov = float((M[int(.15 * h):int(.65 * h),
                                     int(.25 * w):int(.75 * w)] > 0).mean())
                edge_bleed = float((M[:, :max(1, int(.08 * w))] > 0).mean() +
                                   (M[:, min(w - 1, int(.92 * w)):] > 0).mean()) * 0.25
                score = center_ov - edge_bleed
                if score > best_score:
                    best, best_score = M, score
        out.append(best)
    return out


def _clean_shirt_features(c, region, h0, tol):
    """Remove pitch green and skin, compute robust Lab stats + tightly cropped shirt patch."""
    region[green_mask(c, h0, tol) > 0] = 0
    skin = cv2.inRange(cv2.cvtColor(c, cv2.COLOR_BGR2YCrCb),
                       (0, 133, 77), (255, 173, 127))
    r_noskin = region.copy()
    r_noskin[skin > 0] = 0
    if int((r_noskin > 0).sum()) >= 45:
        region = r_noskin

    npx = int((region > 0).sum())
    if npx < 45:
        return None

    lab_pixels = cv2.cvtColor(c, cv2.COLOR_BGR2LAB)[region > 0].astype(np.float32)
    # Use 25th, 50th, 75th percentiles in Lab to capture striped/two-tone kits accurately
    q25, q50, q75 = np.percentile(lab_pixels, [25, 50, 75], axis=0)
    lab_feat = np.concatenate([q50, (q75 - q25) * 0.5])

    # Tightly crop to segmented shirt pixels on a neutral grey canvas
    img = np.full_like(c, 128)
    img[region > 0] = c[region > 0]
    ys, xs = np.where(region > 0)
    patch = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if patch.size == 0:
        return None
    return patch, lab_feat, npx


def jersey_from_crop(c, person_mask, h0, tol, shirt_mask=None):
    """Combine instance silhouette + human-parsing cloth mask for pure shirt pixels."""
    if shirt_mask is not None:
        region = shirt_mask.copy()
        if person_mask is not None:
            inter = cv2.bitwise_and(region, person_mask)
            if int((inter > 0).sum()) >= 45:
                region = inter
        res = _clean_shirt_features(c, region, h0, tol)
        if res is not None:
            return res

    # Fallback heuristic restricted by person silhouette
    h, w = c.shape[:2]
    y0, y1, x0, x1 = int(.15 * h), int(.55 * h), int(.12 * w), int(.88 * w)
    region = np.zeros((h, w), np.uint8)
    region[y0:y1, x0:x1] = 255
    if person_mask is not None:
        region = cv2.bitwise_and(region, person_mask)
    return _clean_shirt_features(c, region, h0, tol)


def jersey_samples(frame, boxes, seg_model, seg_imgsz, h0, tol):
    crops, idxs = [], []
    for i, b in enumerate(boxes):
        c = player_crop(frame, b)
        if c is not None:
            crops.append(c)
            idxs.append(i)
    if not crops:
        return [None] * len(boxes)

    # Stage 1: isolate each player's silhouette so overlapping players don't bleed into cloth parsing
    masks = person_masks(seg_model, crops, seg_imgsz)

    # Stage 2: run human cloth parser on silhouette-masked crops
    if PARSER is not None:
        masked_crops = []
        for c, m in zip(crops, masks):
            if m is not None:
                mc = np.full_like(c, 128)
                mc[m > 0] = c[m > 0]
                masked_crops.append(mc)
            else:
                masked_crops.append(c)
        shirts = PARSER.shirt_masks(masked_crops)
    else:
        shirts = [None] * len(crops)

    out = [None] * len(boxes)
    for i, c, m, sm in zip(idxs, crops, masks, shirts):
        out[i] = jersey_from_crop(c, m, h0, tol, sm)
    return out


class TeamSpace:
    """SigLIP(segmented shirt) + Lab colour distribution -> 2 teams + goalkeeper outlier detector."""

    def __init__(self, siglip, color_w, gk_outlier):
        self.siglip, self.w, self.gk_out = siglip, color_w, gk_outlier

    def _feat(self, embs, labs):
        z = self.pca.transform(embs) / self.zs
        l = (labs - self.lm) / self.ls * self.w
        return np.hstack([z, l])

    def fit(self, imgs, labs):
        embs = self.siglip.embed(imgs)
        labs = np.array(labs, dtype=np.float32)
        n_comp = min(5, embs.shape[0] - 1, embs.shape[1])
        self.pca = PCA(n_components=n_comp, random_state=0).fit(embs)
        z = self.pca.transform(embs)
        self.zs = z.std(0) + 1e-6
        self.lm, self.ls = labs.mean(0), labs.std(0) + 1e-6
        X = self._feat(embs, labs)

        km = KMeans(n_clusters=2, n_init=20, random_state=0).fit(X)
        d = km.transform(X).min(axis=1)
        # Drop odd kits (goalkeepers / occluded crops) before finalizing cluster centroids
        keep = d <= np.percentile(d, 88)
        self.km = KMeans(n_clusters=2, init=km.cluster_centers_, n_init=1).fit(X[keep])
        d2 = self.km.transform(X[keep]).min(axis=1)
        self.thr = float(np.percentile(d2, 95)) * self.gk_out
        print("Team sizes in warm-up:", np.bincount(self.km.labels_).tolist(),
              f"| keeper-outlier distance > {self.thr:.2f}")

    def classify(self, imgs, labs):
        X = self._feat(self.siglip.embed(imgs), np.array(labs, dtype=np.float32))
        D = self.km.transform(X)
        s = np.sort(D, axis=1)
        margin = (s[:, 1] - s[:, 0]) / (s[:, 1] + s[:, 0] + 1e-6)
        return D.argmin(axis=1), D.min(axis=1), margin


def fit_team_space(cap, model, ids, seg, siglip, h0, tol, args):
    imgs, labs = [], []
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    i = 0
    while i < args.warmup and len(imgs) < args.warmup_crops:
        ok, frame = cap.read()
        if not ok:
            break
        if i % args.warmup_stride == 0:
            poly = field_polygon(frame, h0, tol)
            people, _ = detect_all(model, ids, frame, args.det_conf, args.imgsz)
            boxes = [b for b, cf, k in people
                     if k == "player" and on_pitch(frame, poly, b, h0, tol)]
            for s in jersey_samples(frame, boxes, seg, args.seg_imgsz, h0, tol):
                if s is not None and s[2] >= 75:  # require clean, unoccluded shirts for warm-up
                    imgs.append(s[0])
                    labs.append(s[1])
        i += 1
    if len(imgs) < 20:
        sys.exit("Too few players found to learn the two teams "
                 "(try --det-conf 0.2 or --warmup 800).")
    print(f"Learning teams from {len(imgs)} two-stage segmented shirts ...")
    ts = TeamSpace(siglip, args.color_weight, args.gk_outlier)
    ts.fit(imgs, labs)
    return ts


# ----------------------------------------------------------------- tracker
def make_tracker(name, reid, half):
    import boxmot
    cls = next((getattr(boxmot, n) for n in dir(boxmot)
                if n.lower() == name.lower().replace("-", "").replace("_", "")), None)
    if cls is None:
        avail = [n for n in dir(boxmot) if n[0].isupper()]
        sys.exit(f"Tracker '{name}' not found in boxmot. Available: {avail}")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    reid_path = Path(reid)
    if name.lower() in ("bytetrack", "ocsort"):
        return cls()
    last_err = None
    for kw in ({"reid_weights": reid_path, "device": device, "half": half},
               {"model_weights": reid_path, "device": device, "fp16": half}):
        try:
            return cls(**kw)
        except TypeError as e:
            last_err = e
    sys.exit(f"Could not create tracker: {last_err}\n"
             f"Try:  pip install \"boxmot==17.0.0\"")


# ----------------------------------------------------------------- perspective distance & team graph
def estimate_px_per_meter(items, frame_w, frame_h):
    """Estimate perspective-aware horizontal pixels-per-meter along image Y
    using detected player heights (avg footballer height ~1.78m)."""
    samples = []
    for p in items:
        if p["kind"] in ("player", "goalkeeper", "referee"):
            x1, y1, x2, y2 = p["box"]
            bh = float(y2 - y1)
            bw = float(x2 - x1)
            # Filter out crouching/occluded boxes via plausible aspect ratio
            if 28 <= bh <= frame_h * 0.45 and 1.4 <= (bh / max(bw, 1.0)) <= 4.5:
                samples.append((float(y2), bh / 1.78))

    if len(samples) >= 4:
        ys = np.array([s[0] for s in samples], dtype=np.float32)
        ppm = np.array([s[1] for s in samples], dtype=np.float32)
        if ys.max() - ys.min() > 40:
            # Linear perspective fit: ppm(y) = m * y + c
            m, c = np.polyfit(ys, ppm, 1)
            m = float(np.clip(m, 0.0, 0.25))
            c = float(max(c, 4.0))
            return lambda y: max(m * y + c, 6.0)
        med = float(np.median(ppm))
        return lambda y: max(med, 6.0)

    # Fallback from standard 105m pitch width across frame
    base = max(frame_w / 105.0, 8.0)
    return lambda y: base * (0.65 + 0.7 * (y / max(frame_h, 1)))


def approx_pitch_distance_m(pt1, pt2, ppm_fn, depth_foreshorten=2.2):
    """Approximate ground-plane distance in meters between two foot coordinates."""
    mid_y = 0.5 * (pt1[1] + pt2[1])
    ppm_x = ppm_fn(mid_y)
    ppm_y = ppm_x / depth_foreshorten  # broadcast camera tilt foreshortens vertical y
    dx_m = (pt2[0] - pt1[0]) / ppm_x
    dy_m = (pt2[1] - pt1[1]) / ppm_y
    return float(np.hypot(dx_m, dy_m))


def _delaunay_edges(pts):
    """Return index pairs (i, j) for non-overlapping neighbor gaps using OpenCV Subdiv2D."""
    n = len(pts)
    if n < 2:
        return []
    if n == 2:
        return [(0, 1)]

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    pad = 50.0
    rect = (
        int(min(xs) - pad),
        int(min(ys) - pad),
        int(max(xs) - min(xs) + 2 * pad) + 10,
        int(max(ys) - min(ys) + 2 * pad) + 10,
    )
    subdiv = cv2.Subdiv2D(rect)
    for x, y in pts:
        subdiv.insert((float(x), float(y)))

    try:
        tri_list = subdiv.getTriangleList()
    except cv2.error:
        tri_list = []

    pts_arr = np.array(pts, dtype=np.float32)
    edges = set()
    for t in tri_list:
        verts = [(t[0], t[1]), (t[2], t[3]), (t[4], t[5])]
        idxs = []
        for vx, vy in verts:
            d = np.hypot(pts_arr[:, 0] - vx, pts_arr[:, 1] - vy)
            mi = int(np.argmin(d))
            if d[mi] < 2.0:
                idxs.append(mi)
        if len(idxs) == 3 and len(set(idxs)) == 3:
            for a, b in ((idxs[0], idxs[1]), (idxs[1], idxs[2]), (idxs[0], idxs[2])):
                edges.add((min(a, b), max(a, b)))

    # Fallback if players are nearly collinear and Subdiv2D returns no triangles
    if not edges:
        order = np.argsort(pts_arr[:, 0])
        edges = {(int(min(a, b)), int(max(a, b))) for a, b in zip(order, order[1:])}
    return sorted(edges)


def draw_team_graph(img, members, team_id, ppm_fn, max_edge_m=42.0):
    """Draw a team graph: players as nodes, neighbor gaps as edges, distance (m) as weight."""
    if len(members) < 2:
        return

    node_col = COL[team_id]
    edge_col = EDGE_COL[team_id]
    pts = [((p["box"][0] + p["box"][2]) * 0.5, float(p["box"][3])) for p in members]
    edges = _delaunay_edges(pts)

    # 1) Draw edges + distance weight badges
    for i, j in edges:
        p1, p2 = pts[i], pts[j]
        dist_m = approx_pitch_distance_m(p1, p2, ppm_fn)
        if dist_m > max_edge_m:
            continue
        pt1_i = (int(round(p1[0])), int(round(p1[1])))
        pt2_i = (int(round(p2[0])), int(round(p2[1])))
        cv2.line(img, pt1_i, pt2_i, edge_col, 2, lineType=cv2.LINE_AA)

        # Edge weight label at midpoint
        mx = int(round(0.5 * (p1[0] + p2[0])))
        my = int(round(0.5 * (p1[1] + p2[1])))
        w_txt = f"{dist_m:.1f}m"
        (tw, th), _ = cv2.getTextSize(w_txt, FONT, 0.42, 1)
        cv2.rectangle(img, (mx - tw // 2 - 3, my - th - 2),
                      (mx + tw // 2 + 3, my + 3), (20, 20, 20), -1)
        cv2.putText(img, w_txt, (mx - tw // 2, my),
                    FONT, 0.42, edge_col, 1, lineType=cv2.LINE_AA)

    # 2) Draw graph nodes on top of edges
    for (fx, fy) in pts:
        center = (int(round(fx)), int(round(fy)))
        cv2.circle(img, center, 7, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(img, center, 5, node_col, -1, lineType=cv2.LINE_AA)


# ----------------------------------------------------------------- player / ball drawing
def draw_annotation(img, p):
    x1, y1, x2, y2 = [int(v) for v in p["box"]]
    fx, fy = int((x1 + x2) / 2), y2
    if p["kind"] == "referee":
        color = COL["assistant"] if p.get("ar") else COL["referee"]
        tag = "AR" if p.get("ar") else "REF"
    else:
        color = COL.get(p["team"], COL["unknown"])
        tag = f"T{p['team']}" if p["team"] else "?"
        if p["kind"] == "goalkeeper":
            tag += "-GK"

    thickness = 3 if p["kind"] == "goalkeeper" else 2
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    cv2.circle(img, (fx, fy), 4, color, -1)
    cv2.putText(img, f"{tag} #{p['tid']} ({fx},{fy})", (x1, max(15, y1 - 6)),
                FONT, 0.5, color, 2, lineType=cv2.LINE_AA)


def best_ball(extra, poly, margin, max_size):
    good = [c for c in extra
            if max(c[3], c[4]) <= max_size and point_in_field(poly, c[0], c[1], margin)]
    return max(good, key=lambda c: c[2]) if good else None


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="output_annotated.mp4")
    ap.add_argument("--football-model", default="hf:Adit-jain/soccana")
    ap.add_argument("--seg-model", default="yolov8s-seg.pt",
                    help="person instance segmentation model to isolate overlapping players")
    ap.add_argument("--no-seg", action="store_true")
    ap.add_argument("--seg-imgsz", type=int, default=256)
    ap.add_argument("--siglip-model", default="google/siglip-base-patch16-224")
    ap.add_argument("--det-conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=1280)
    # tracker + ReID
    ap.add_argument("--tracker", default="botsort")
    ap.add_argument("--reid", default="osnet_x0_25_msmt17.pt")
    ap.add_argument("--half", action="store_true")
    # field (internal filtering only; never drawn)
    ap.add_argument("--hue", type=int, default=None)
    ap.add_argument("--hue-tol", type=int, default=18)
    ap.add_argument("--min-green", type=float, default=0.25)
    # teams
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--warmup-stride", type=int, default=8)
    ap.add_argument("--warmup-crops", type=int, default=450)
    ap.add_argument("--team-samples", type=int, default=30)
    ap.add_argument("--team-every", type=int, default=3)
    ap.add_argument("--color-weight", type=float, default=1.15)
    ap.add_argument("--gk-outlier", type=float, default=1.9)
    ap.add_argument("--gk-min-samples", type=int, default=5)
    ap.add_argument("--max-gk", type=int, default=2)
    ap.add_argument("--ref-timeout", type=int, default=45)
    # graph
    ap.add_argument("--max-edge-m", type=float, default=42.0,
                    help="prune formation edges longer than this distance (meters)")
    # ball
    ap.add_argument("--no-ball", action="store_true")
    ap.add_argument("--ball-conf", type=float, default=0.2)
    ap.add_argument("--ball-max-size", type=int, default=60)
    ap.add_argument("--ball-margin", type=int, default=60)
    # human parser
    ap.add_argument("--no-parser", action="store_true")
    ap.add_argument("--parse-h", type=int, default=384)
    # referees
    ap.add_argument("--ref-conf", type=float, default=0.2)
    ap.add_argument("--n-assist", type=int, default=2)
    ap.add_argument("--assistant-band", type=int, default=200)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    global MIN_GREEN, PARSER
    MIN_GREEN = args.min_green

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, first = cap.read()
    if not ok:
        sys.exit("Could not read first frame.")

    h0 = args.hue if args.hue is not None else find_green_hue(first)
    tol = args.hue_tol
    print(f"Pitch hue = {h0} (+/- {tol})")

    model = load_football_model(args.football_model)
    ids = resolve_classes(model)
    print("Model classes:", dict(model.names), "-> mapped:", ids)
    if "player" not in ids:
        sys.exit("The model has no 'player' class. Use a football-trained model.")
    if "ball" not in ids and not args.no_ball:
        args.no_ball = True

    # Load BOTH YOLO-seg (instance isolation) and SegFormer-B2 (cloth parsing) for 2-stage segmentation
    seg = None if args.no_seg else YOLO(args.seg_model)
    PARSER = None if args.no_parser else HumanParser(args.parse_h)
    siglip = SigLIP(args.siglip_model)
    ts = fit_team_space(cap, model, ids, seg, siglip, h0, tol, args)
    tracker = make_tracker(args.tracker, args.reid, args.half)
    print(f"Tracker: {type(tracker).__name__}  ReID: {args.reid}")

    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    kind_votes = defaultdict(Counter)
    team_weights = defaultdict(lambda: {0: 0.0, 1: 0.0})
    team_sample_count = defaultdict(int)
    dists = defaultdict(lambda: deque(maxlen=20))
    last_sample = {}
    gk_votes = defaultdict(Counter)
    main_id, main_last = None, -999
    assist_seen = {}
    poly = None

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # 1) Compute pitch polygon internally ONLY (do NOT draw ground border on video)
        new_poly = field_polygon(frame, h0, tol)
        if new_poly is not None:
            poly = new_poly

        # 2) Detect + filter gallery + ReID track
        people, ball_dets = detect_all(
            model, ids, frame, min(args.det_conf, args.ref_conf, 0.25), args.imgsz)
        dets = []
        for b, cf, k in people:
            if k == "referee":
                if cf >= args.ref_conf and point_in_field(
                        poly, (b[0] + b[2]) / 2, b[3], args.assistant_band):
                    dets.append([*b, cf, CODE[k]])
            elif cf >= args.det_conf and on_pitch(frame, poly, b, h0, tol):
                dets.append([*b, cf, CODE[k]])
        dets = (np.array(dets, dtype=np.float32) if dets
                else np.empty((0, 6), dtype=np.float32))
        tracks = tracker.update(dets, frame)

        items = []
        for t in (tracks if tracks is not None else []):
            tid, code = int(t[4]), int(round(t[6]))
            kind_votes[tid][KIND.get(code, "player")] += 1
            items.append({
                "tid": tid,
                "box": t[:4],
                "conf": float(t[5]),
                "kind": kind_votes[tid].most_common(1)[0][0],
                "from_ref": False,
            })

        # 3) Referees: 1 sticky main REF on pitch + up to 2 ARs outside
        cands = [p for p in items if p["kind"] == "referee"]
        for p in cands:
            p["onp"] = on_pitch(frame, poly, p["box"], h0, tol)
        votes_r = lambda p: kind_votes[p["tid"]]["referee"]

        main = next((p for p in cands if p["tid"] == main_id), None)
        if main is not None:
            main_last = idx
        elif main_id is None or idx - main_last > args.ref_timeout:
            on_ground = [p for p in cands if p["onp"] and p["tid"] not in assist_seen]
            if on_ground:
                main = max(on_ground, key=votes_r)
                main_id, main_last = main["tid"], idx

        for t in [t for t, last in assist_seen.items() if idx - last > args.ref_timeout]:
            del assist_seen[t]
        rest = [p for p in cands if p is not main]
        for p in rest:
            if p["tid"] in assist_seen:
                assist_seen[p["tid"]] = idx
        outside_new = sorted([p for p in rest if p["tid"] not in assist_seen
                              and not p["onp"]], key=lambda p: -votes_r(p))
        for p in outside_new:
            if len(assist_seen) < args.n_assist:
                assist_seen[p["tid"]] = idx

        for p in cands:
            if p is main:
                p["ar"] = False
            elif p["tid"] in assist_seen:
                p["ar"] = True
            elif p["onp"]:
                p["kind"], p["from_ref"] = "player", True
            else:
                p["kind"] = "drop"
        items = [p for p in items if p["kind"] != "drop"]

        # 4) Two-stage segmented jersey classification with margin-weighted voting
        need = []
        for p in items:
            if p["kind"] not in ("player", "goalkeeper"):
                continue
            tid = p["tid"]
            w0, w1 = team_weights[tid][0], team_weights[tid][1]
            tot_w = w0 + w1
            confidence_ratio = abs(w0 - w1) / (tot_w + 1e-6)
            # Keep sampling if below quota OR if the track's team vote is still close
            if (team_sample_count[tid] < args.team_samples or confidence_ratio < 0.45) \
               and (idx - last_sample.get(tid, -999) >= args.team_every):
                need.append(p)

        if need:
            samples = jersey_samples(frame, [p["box"] for p in need], seg,
                                     args.seg_imgsz, h0, tol)
            ok_idx = [i for i, s in enumerate(samples) if s is not None]
            if ok_idx:
                lab, dist, margin = ts.classify(
                    [samples[i][0] for i in ok_idx],
                    [samples[i][1] for i in ok_idx],
                )
                for i, l, d, m in zip(ok_idx, lab, dist, margin):
                    tid = need[i]["tid"]
                    npx = samples[i][2]
                    last_sample[tid] = idx
                    dists[tid].append(float(d))
                    # Ignore highly ambiguous/occluded shirt reads unless track has no votes yet
                    if m >= 0.08 or team_sample_count[tid] == 0:
                        weight = float(m + 0.05) * min(npx / 120.0, 2.0)
                        team_weights[tid][int(l)] += weight
                        team_sample_count[tid] += 1

        # 5) Goalkeepers (class OR odd kit outlier) + defending team assignment
        odd = []
        for p in items:
            if (p["kind"] == "player" and not p["from_ref"]
                    and len(dists[p["tid"]]) >= args.gk_min_samples):
                md = float(np.median(dists[p["tid"]]))
                if md > ts.thr:
                    odd.append((md, p))
        n_det_gk = sum(1 for p in items if p["kind"] == "goalkeeper")
        for md, p in sorted(odd, key=lambda x: -x[0])[:max(args.max_gk - n_det_gk, 0)]:
            p["kind"] = "goalkeeper"

        for p in items:
            tw = team_weights[p["tid"]]
            if tw[0] > 0 or tw[1] > 0:
                p["team"] = 1 if tw[0] >= tw[1] else 2
            else:
                p["team"] = None

        cent = {}
        for team in (1, 2):
            pts = [((p["box"][0] + p["box"][2]) / 2, p["box"][3]) for p in items
                   if p["kind"] == "player" and p["team"] == team]
            if pts:
                cent[team] = np.mean(pts, axis=0)
        for p in items:
            if p["kind"] != "goalkeeper":
                continue
            g = np.array([(p["box"][0] + p["box"][2]) / 2, p["box"][3]])
            if len(cent) == 2:
                gk_votes[p["tid"]][min(cent, key=lambda t: np.linalg.norm(g - cent[t]))] += 2
            elif len(cent) == 1:
                gk_votes[p["tid"]][next(iter(cent))] += 1
            if gk_votes[p["tid"]]:
                p["team"] = gk_votes[p["tid"]].most_common(1)[0][0]
            elif p["team"] is None:
                others = [q for q in items if q["kind"] == "player" and q["team"]]
                if others:
                    q = min(others, key=lambda q: np.linalg.norm(
                        g - np.array([(q["box"][0] + q["box"][2]) / 2, q["box"][3]])))
                    p["team"] = q["team"]

        # 6) Draw Team Formation Graphs (Nodes = players, Edges = neighbor gaps, Weights = approx distance)
        ppm_fn = estimate_px_per_meter(items, W, H)
        for team_id in (1, 2):
            team_members = [p for p in items if p["kind"] in ("player", "goalkeeper") and p["team"] == team_id]
            draw_team_graph(frame, team_members, team_id, ppm_fn, max_edge_m=args.max_edge_m)

        # 7) Draw all player, goalkeeper, referee, and assistant bounding-box notations
        counts = Counter()
        for p in items:
            draw_annotation(frame, p)
            if p["kind"] == "referee":
                counts["ar" if p.get("ar") else "ref"] += 1
            else:
                counts[p["team"]] += 1

        # 8) Draw ball marker
        if not args.no_ball:
            b = best_ball([c for c in ball_dets if c[2] >= args.ball_conf], poly,
                          args.ball_margin, args.ball_max_size)
            if b is not None:
                bx, by = int(b[0]), int(b[1])
                cv2.circle(frame, (bx, by), 12, COL["ball"], 2)
                cv2.putText(frame, f"BALL ({bx},{by})", (bx + 14, by - 10),
                            FONT, 0.5, COL["ball"], 2, lineType=cv2.LINE_AA)

        # 9) Draw HUD counters
        y = 28
        for label, key, color in (
            ("T1", 1, COL[1]),
            ("T2", 2, COL[2]),
            ("REF", "ref", COL["referee"]),
            ("AR", "ar", COL["assistant"]),
        ):
            cv2.putText(frame, f"{label}: {counts[key]}", (15, y),
                        FONT, 0.7, color, 2, lineType=cv2.LINE_AA)
            y += 28

        writer.write(frame)

        if args.show:
            cv2.imshow("Football Tracker PRO (q to quit)", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
        idx += 1

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"Done. {idx} frames saved to {args.out}")


if __name__ == "__main__":
    main()
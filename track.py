"""
Football tracker PRO v2
  * Football-trained YOLO: player / goalkeeper / referee / ball
  * Jersey SEGMENTATION: a person-segmentation model cuts out each player's
    silhouette; grass, skin and background are removed, so only the shirt
    pixels are used.
  * Team model: SigLIP embedding of the segmented shirt + shirt colour (Lab)
    -> PCA -> KMeans(2). Decided per ReID track by majority vote.
  * Exactly ONE referee on the pitch (sticky, doesn't swap).
  * Goalkeepers: detected by class OR by an odd kit colour; they are given to
    the team defending that goal (the team whose players are nearest), so
    every keeper is marked with a team.
  * BoxMOT ReID tracker for stable IDs. Gallery people are filtered out.
  * Ball: simple marker only (no trajectory). Use --no-ball to skip it.

Setup:  pip install transformers huggingface_hub
Run:    python track_pro.py --video "sample.mp4" --show
"""
import argparse
import csv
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
    1: (255, 120, 0),      # team 1 - blue-ish
    2: (0, 0, 255),        # team 2 - red
    "referee": (0, 255, 255),
    "unknown": (160, 160, 160),
    "ball": (255, 0, 255),
    "field": (255, 255, 255),
}
MIN_GREEN = 0.25


# ----------------------------------------------------------------- field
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
    """Feet inside the field area AND grass around the feet (no gallery people)."""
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
                     f"and pass --football-model path\\to\\file.pt")
        print("Weight files found:")
        for p in pts:
            print("  ", p)
        print("Using:", pts[0], "(pass --football-model <path> to pick another)")
        spec = str(pts[0])
    return YOLO(spec)


def resolve_classes(model):
    """Map class NAMES (not fixed ids) -> our kinds."""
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
    def __init__(self):
        from transformers import AutoImageProcessor, SiglipVisionModel
        name = "google/siglip-base-patch16-224"
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading SigLIP ({name}) on {self.dev} - first run downloads ~400 MB")
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.model = SiglipVisionModel.from_pretrained(name).to(self.dev).eval()

    @torch.no_grad()
    def embed(self, imgs_bgr, bs=32):
        out = []
        for i in range(0, len(imgs_bgr), bs):
            rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in imgs_bgr[i:i + bs]]
            inp = self.proc(images=rgb, return_tensors="pt").to(self.dev)
            hs = self.model(**inp).last_hidden_state.mean(dim=1)
            out.append(hs.cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, 768))


def detect_all(model, ids, frame, conf, imgsz):
    """people [(box, conf, kind)] and ball boxes [(cx, cy, conf, w, h)]."""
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


# ----------------------------------------------------------------- jersey segmentation
def player_crop(frame, box, pad=0.05):
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    w = x2 - x1
    xa, xb = max(int(x1 - pad * w), 0), min(int(x2 + pad * w), W)
    ya, yb = max(int(y1), 0), min(int(y2), H)
    c = frame[ya:yb, xa:xb]
    return c if c.size and c.shape[0] >= 24 and c.shape[1] >= 12 else None


def person_masks(seg_model, crops, imgsz):
    """Silhouette of the main person in each crop (None if no seg model)."""
    if seg_model is None or not crops:
        return [None] * len(crops)
    res = seg_model.predict(crops, classes=[0], imgsz=imgsz, conf=0.25,
                            verbose=False)
    out = []
    for c, r in zip(crops, res):
        h, w = c.shape[:2]
        best, best_ov = None, 0.3
        if r.masks is not None:
            for poly in r.masks.xy:
                if len(poly) < 3:
                    continue
                M = np.zeros((h, w), np.uint8)
                cv2.fillPoly(M, [poly.astype(np.int32)], 255)
                ov = float((M[int(.2 * h):int(.5 * h),
                              int(.3 * w):int(.7 * w)] > 0).mean())
                if ov > best_ov:
                    best, best_ov = M, ov
        out.append(best)
    return out


def jersey_from_crop(c, person_mask, h0, tol):
    """Keep ONLY shirt pixels: torso region ∩ person silhouette, minus grass/skin."""
    h, w = c.shape[:2]
    y0, y1, x0, x1 = int(.15 * h), int(.55 * h), int(.1 * w), int(.9 * w)
    region = np.zeros((h, w), np.uint8)
    region[y0:y1, x0:x1] = 255
    if person_mask is not None:
        region = cv2.bitwise_and(region, person_mask)
    region[green_mask(c, h0, tol) > 0] = 0
    skin = cv2.inRange(cv2.cvtColor(c, cv2.COLOR_BGR2YCrCb),
                       (0, 133, 77), (255, 173, 127))
    r2 = region.copy()
    r2[skin > 0] = 0
    if int((r2 > 0).sum()) >= 40:
        region = r2
    if int((region > 0).sum()) < 40:
        return None
    lab = np.median(cv2.cvtColor(c, cv2.COLOR_BGR2LAB)[region > 0], axis=0)
    img = np.full_like(c, 128)             # neutral grey background
    img[region > 0] = c[region > 0]
    return img[y0:y1, x0:x1], lab


def jersey_samples(frame, boxes, seg_model, seg_imgsz, h0, tol):
    crops, idxs = [], []
    for i, b in enumerate(boxes):
        c = player_crop(frame, b)
        if c is not None:
            crops.append(c)
            idxs.append(i)
    masks = person_masks(seg_model, crops, seg_imgsz)
    out = [None] * len(boxes)
    for i, c, m in zip(idxs, crops, masks):
        out[i] = jersey_from_crop(c, m, h0, tol)
    return out


class TeamSpace:
    """SigLIP(segmented shirt) + shirt colour -> 2 teams, with outlier threshold."""

    def __init__(self, siglip, color_w, gk_outlier):
        self.siglip, self.w, self.gk_out = siglip, color_w, gk_outlier

    def _feat(self, embs, labs):
        z = self.pca.transform(embs) / self.zs
        l = (labs - self.lm) / self.ls * self.w
        return np.hstack([z, l])

    def fit(self, imgs, labs):
        embs = self.siglip.embed(imgs)
        labs = np.array(labs)
        self.pca = PCA(n_components=3).fit(embs)
        z = self.pca.transform(embs)
        self.zs = z.std(0) + 1e-6
        self.lm, self.ls = labs.mean(0), labs.std(0) + 1e-6
        X = self._feat(embs, labs)
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
        d = km.transform(X).min(axis=1)
        keep = d <= np.percentile(d, 90)       # drop odd kits (keepers) and refit
        self.km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X[keep])
        d2 = self.km.transform(X[keep]).min(axis=1)
        self.thr = float(np.percentile(d2, 95)) * self.gk_out
        print("Team sizes in warm-up:", np.bincount(self.km.labels_).tolist(),
              f"| keeper-outlier distance > {self.thr:.2f}")

    def classify(self, imgs, labs):
        """-> (team label 0/1 per sample, distance to nearest team centre)."""
        X = self._feat(self.siglip.embed(imgs), np.array(labs))
        D = self.km.transform(X)
        return D.argmin(axis=1), D.min(axis=1)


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
                if s is not None:
                    imgs.append(s[0])
                    labs.append(s[1])
        i += 1
    if len(imgs) < 20:
        sys.exit("Too few players found to learn the two teams "
                 "(try --det-conf 0.2 or --warmup 800).")
    print(f"Learning teams from {len(imgs)} segmented shirts ...")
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


# ----------------------------------------------------------------- group views
FONT = cv2.FONT_HERSHEY_SIMPLEX
GROUP_COL = {"team1": COL[1], "team2": COL[2], "referee": COL["referee"]}


def group_of(p):
    """team1 / team2 (players + their goalkeeper) / referee / None (not yet known)."""
    if p["kind"] == "referee":
        return "referee"
    if p["team"] in (1, 2):
        return f"team{p['team']}"
    return None


def draw_player(img, p):
    x1, y1, x2, y2 = [int(v) for v in p["box"]]
    fx, fy = int((x1 + x2) / 2), y2
    if p["kind"] == "referee":
        color, tag = COL["referee"], "REF"
    else:
        color = COL.get(p["team"], COL["unknown"])
        tag = f"T{p['team']}" if p["team"] else "?"
        if p["kind"] == "goalkeeper":
            tag += "-GK"
    cv2.rectangle(img, (x1, y1), (x2, y2), color,
                  3 if p["kind"] == "goalkeeper" else 2)
    cv2.circle(img, (fx, fy), 4, color, -1)
    cv2.putText(img, f"{tag} #{p['tid']} ({fx},{fy})", (x1, max(15, y1 - 6)),
                FONT, 0.5, color, 2)


# ----------------------------------------------------------------- pick a player
def pick_player(frame, items):
    """Show the frame, let the user click a player box. Esc = skip."""
    win = "Click the player to follow (Esc = skip)"
    click = [None]

    def cb(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            click[0] = (x, y)

    disp = frame.copy()
    cv2.putText(disp, "Click the player to follow | Esc = skip", (15, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 3)
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, cb)
    while True:
        cv2.imshow(win, disp)
        k = cv2.waitKey(30) & 0xFF
        if k == 27:
            cv2.destroyWindow(win)
            return None
        if click[0] is not None:
            x, y = click[0]
            click[0] = None
            hit = [p for p in items if p["box"][0] <= x <= p["box"][2]
                   and p["box"][1] <= y <= p["box"][3]]
            if hit:   # smallest box under the click = the nearest/front player
                p = min(hit, key=lambda p: (p["box"][2] - p["box"][0]) *
                        (p["box"][3] - p["box"][1]))
                cv2.destroyWindow(win)
                return p


# ----------------------------------------------------------------- ball (marker only)
def best_ball(extra, poly, margin, max_size):
    good = [c for c in extra
            if max(c[3], c[4]) <= max_size and point_in_field(poly, c[0], c[1], margin)]
    return max(good, key=lambda c: c[2]) if good else None


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--football-model", default="hf:Adit-jain/soccana")
    ap.add_argument("--seg-model", default="yolov8s-seg.pt",
                    help="person segmentation model for jersey cut-out")
    ap.add_argument("--no-seg", action="store_true",
                    help="skip segmentation (faster, less accurate shirts)")
    ap.add_argument("--seg-imgsz", type=int, default=256)
    ap.add_argument("--det-conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=1280)
    # tracker + ReID
    ap.add_argument("--tracker", default="botsort")
    ap.add_argument("--reid", default="osnet_x0_25_msmt17.pt")
    ap.add_argument("--half", action="store_true")
    # field
    ap.add_argument("--hue", type=int, default=None)
    ap.add_argument("--hue-tol", type=int, default=18)
    ap.add_argument("--min-green", type=float, default=0.25)
    # teams
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--warmup-stride", type=int, default=8)
    ap.add_argument("--warmup-crops", type=int, default=400)
    ap.add_argument("--team-samples", type=int, default=8)
    ap.add_argument("--team-every", type=int, default=4)
    ap.add_argument("--color-weight", type=float, default=1.0,
                    help="weight of shirt colour vs SigLIP embedding")
    ap.add_argument("--gk-outlier", type=float, default=1.8,
                    help="odd-kit distance factor to flag a goalkeeper (lower = more keepers)")
    ap.add_argument("--gk-min-samples", type=int, default=4)
    ap.add_argument("--max-gk", type=int, default=2)
    ap.add_argument("--ref-timeout", type=int, default=45)
    # ball
    ap.add_argument("--no-ball", action="store_true")
    ap.add_argument("--ball-conf", type=float, default=0.2)
    ap.add_argument("--ball-max-size", type=int, default=60)
    ap.add_argument("--ball-margin", type=int, default=60)
    # whole-team / referee views
    ap.add_argument("--split", action="store_true",
                    help="also write team1.mp4/.csv, team2.mp4/.csv, referee.mp4/.csv")
    ap.add_argument("--focus", default="all",
                    choices=["all", "team1", "team2", "referee"],
                    help="what the live window shows first (keys: 1 / 2 / r / a)")
    # follow ONE selected player
    ap.add_argument("--select", action="store_true",
                    help="pause at --select-frame and click a player to follow")
    ap.add_argument("--select-frame", type=int, default=30)
    ap.add_argument("--target-id", type=int, default=None,
                    help="follow this track ID directly (IDs are drawn on the video)")
    ap.add_argument("--hide-others", action="store_true",
                    help="draw only the selected player")
    ap.add_argument("--trail-len", type=int, default=80)
    ap.add_argument("--relink-frames", type=int, default=90,
                    help="how long to search for the player after the ID is lost")
    ap.add_argument("--relink-dist", type=int, default=150)
    ap.add_argument("--target-csv", default="target.csv")
    ap.add_argument("--draw-field", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--out", default="output_annotated.mp4")
    ap.add_argument("--csv", default="tracks.csv")
    args = ap.parse_args()

    global MIN_GREEN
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
    if "referee" not in ids:
        print("WARNING: model has no referee class -> referee cannot be detected.")
    if "goalkeeper" not in ids:
        print("Model has no goalkeeper class -> keepers found by odd kit colour.")
    if "ball" not in ids and not args.no_ball:
        print("Model has no ball class -> ball marker disabled.")
        args.no_ball = True

    seg = None if args.no_seg else YOLO(args.seg_model)
    siglip = SigLIP()
    ts = fit_team_space(cap, model, ids, seg, siglip, h0, tol, args)
    tracker = make_tracker(args.tracker, args.reid, args.half)
    print(f"Tracker: {type(tracker).__name__}  ReID: {args.reid}")

    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    focus = args.focus
    gwriters, gcsv = {}, {}
    if args.split:
        for g in ("team1", "team2", "referee"):
            gwriters[g] = cv2.VideoWriter(f"{g}.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                                          fps, (W, H))
            gf = open(f"{g}.csv", "w", newline="")
            gw = csv.writer(gf)
            gw.writerow(["frame", "time_s", "track_id", "kind", "team",
                         "x1", "y1", "x2", "y2", "foot_x", "foot_y"])
            gcsv[g] = (gf, gw)
    fcsv = open(args.csv, "w", newline="")
    cw = csv.writer(fcsv)
    cw.writerow(["frame", "time_s", "track_id", "kind", "team", "conf",
                 "x1", "y1", "x2", "y2", "foot_x", "foot_y"])

    kind_votes = defaultdict(Counter)   # tid -> detector class votes
    team_votes = defaultdict(Counter)   # tid -> 0/1 (shirt classifier)
    dists = defaultdict(lambda: deque(maxlen=15))   # tid -> distance to team centres
    last_sample = {}
    gk_votes = defaultdict(Counter)     # tid -> team 1/2
    ref_id, ref_last = None, -999
    poly = None

    # selected-player state
    target_ids = {args.target_id} if args.target_id is not None else set()
    target_kind = target_team = target_last = None
    target_set, select_done = False, False
    tpts = deque(maxlen=args.trail_len)
    dist_px = 0.0
    first_seen = {}
    tcw = tfile = None
    if args.select or args.target_id is not None:
        tfile = open(args.target_csv, "w", newline="")
        tcw = csv.writer(tfile)
        tcw.writerow(["frame", "time_s", "track_id", "kind", "team",
                      "foot_x", "foot_y", "path_px_total"])

    def foot(p):
        return np.array([(p["box"][0] + p["box"][2]) / 2, p["box"][3]])

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        raw = frame.copy()          # clean copy for the per-group views
        new_poly = field_polygon(frame, h0, tol)
        if new_poly is not None:
            poly = new_poly
        if poly is not None and args.draw_field:
            cv2.polylines(frame, [poly], True, COL["field"], 2)

        # 1) detect  2) gallery filter  3) ReID tracker
        people, ball_dets = detect_all(model, ids, frame, min(args.det_conf, 0.25),
                                       args.imgsz)
        dets = []
        for b, cf, k in people:
            if cf >= args.det_conf and on_pitch(frame, poly, b, h0, tol):
                dets.append([*b, cf, CODE[k]])
        dets = (np.array(dets, dtype=np.float32) if dets
                else np.empty((0, 6), dtype=np.float32))
        tracks = tracker.update(dets, frame)   # x1 y1 x2 y2 id conf cls ind

        items = []
        for t in (tracks if tracks is not None else []):
            tid, code = int(t[4]), int(round(t[6]))
            kind_votes[tid][KIND.get(code, "player")] += 1
            items.append({"tid": tid, "box": t[:4], "conf": float(t[5]),
                          "kind": kind_votes[tid].most_common(1)[0][0],
                          "from_ref": False})

        # ---- exactly ONE referee (sticky: doesn't swap while visible) ----
        cands = [p for p in items if p["kind"] == "referee"]
        cur = None
        if ref_id is not None and any(p["tid"] == ref_id for p in cands):
            cur, ref_last = ref_id, idx
        elif (ref_id is None or idx - ref_last > args.ref_timeout) and cands:
            best = max(cands, key=lambda p: kind_votes[p["tid"]]["referee"])
            ref_id, ref_last, cur = best["tid"], idx, best["tid"]
        for p in cands:
            if p["tid"] != cur:               # extra "referee-like" person -> a player
                p["kind"], p["from_ref"] = "player", True

        # ---- shirt samples (segmented) for tracks that still need them ----
        need = [p for p in items if p["kind"] in ("player", "goalkeeper")
                and sum(team_votes[p["tid"]].values()) < args.team_samples
                and idx - last_sample.get(p["tid"], -999) >= args.team_every]
        if need:
            samples = jersey_samples(frame, [p["box"] for p in need], seg,
                                     args.seg_imgsz, h0, tol)
            ok_idx = [i for i, s in enumerate(samples) if s is not None]
            if ok_idx:
                lab, dist = ts.classify([samples[i][0] for i in ok_idx],
                                        [samples[i][1] for i in ok_idx])
                for i, l, d in zip(ok_idx, lab, dist):
                    tid = need[i]["tid"]
                    team_votes[tid][int(l)] += 1
                    dists[tid].append(float(d))
                    last_sample[tid] = idx

        # ---- goalkeepers: detector class OR odd kit colour ----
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
            tv = team_votes[p["tid"]]
            p["team"] = (tv.most_common(1)[0][0] + 1) if tv else None

        # keeper team = team defending that goal = team whose players are nearest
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
                if others:    # nearest teamed player's team as last resort
                    q = min(others, key=lambda q: np.linalg.norm(
                        g - np.array([(q["box"][0] + q["box"][2]) / 2, q["box"][3]])))
                    p["team"] = q["team"]

        # ---- selected player: follow it; re-link if the tracker gives a new ID ----
        for p in items:
            first_seen.setdefault(p["tid"], idx)
        tgt = None
        if target_ids:
            tgt = next((p for p in items if p["tid"] in target_ids), None)
            if (tgt is None and target_set and target_last is not None
                    and idx - target_last[2] <= args.relink_frames):
                gap = idx - target_last[2]
                maxd = min(args.relink_dist + 40 * gap, 700)
                last_xy = np.array(target_last[:2])
                near = [p for p in items
                        if first_seen[p["tid"]] > target_last[2]   # brand-new ID
                        and p["kind"] == target_kind and p["team"] == target_team
                        and np.linalg.norm(foot(p) - last_xy) <= maxd]
                if near:
                    tgt = min(near, key=lambda p: np.linalg.norm(foot(p) - last_xy))
                    target_ids.add(tgt["tid"])
                    print(f"[frame {idx}] target re-linked to track #{tgt['tid']}")
            if tgt is not None:
                if not target_set:
                    target_kind, target_team, target_set = tgt["kind"], tgt["team"], True
                f_t = foot(tgt)
                if tpts:
                    dist_px += float(np.hypot(f_t[0] - tpts[-1][0], f_t[1] - tpts[-1][1]))
                tpts.append((float(f_t[0]), float(f_t[1])))
                target_last = (float(f_t[0]), float(f_t[1]), idx)
                if tcw:
                    tcw.writerow([idx, round(idx / fps, 3), tgt["tid"], tgt["kind"],
                                  tgt["team"] or "", int(f_t[0]), int(f_t[1]),
                                  round(dist_px, 1)])

        # ---- draw + log ----
        counts = Counter()
        for p in items:
            x1, y1, x2, y2 = [int(v) for v in p["box"]]
            fx, fy = int((x1 + x2) / 2), y2
            if p["kind"] == "referee":
                color, tag = COL["referee"], "REF"
                counts["ref"] += 1
            else:
                color = COL.get(p["team"], COL["unknown"])
                tag = f"T{p['team']}" if p["team"] else "?"
                if p["kind"] == "goalkeeper":
                    tag += "-GK"
                counts[p["team"]] += 1
            is_t = tgt is not None and p["tid"] == tgt["tid"]
            if is_t:                                   # the selected player
                cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3),
                              (0, 255, 0), 4)
                cv2.circle(frame, (fx, fy), 7, (0, 255, 0), -1)
                cv2.putText(frame, f"TARGET {tag} #{p['tid']} ({fx},{fy})",
                            (x1, max(15, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)
            elif not (target_ids and args.hide_others):
                cv2.rectangle(frame, (x1, y1), (x2, y2), color,
                              3 if p["kind"] == "goalkeeper" else 2)
                cv2.circle(frame, (fx, fy), 4, color, -1)
                cv2.putText(frame, f"{tag} #{p['tid']} ({fx},{fy})",
                            (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            color, 2)
            cw.writerow([idx, round(idx / fps, 3), p["tid"], p["kind"],
                         p["team"] or "", round(p["conf"], 3), x1, y1, x2, y2,
                         fx, fy])

        # ---- ask which player to follow (once) ----
        if args.select and not target_ids and not select_done and idx >= args.select_frame and items:
            select_done = True
            p = pick_player(frame, items)
            if p is not None:
                f_t = foot(p)
                target_ids.add(p["tid"])
                target_kind, target_team, target_set = p["kind"], p["team"], True
                target_last = (float(f_t[0]), float(f_t[1]), idx)
                tpts.append((float(f_t[0]), float(f_t[1])))
                print(f"Following player: track #{p['tid']} "
                      f"({p['kind']}, team {p['team']})")

        # ---- selected player's path + status ----
        if target_ids:
            pts_t = [(int(x), int(y)) for x, y in tpts]
            for a, b2 in zip(pts_t, pts_t[1:]):
                cv2.line(frame, a, b2, (0, 255, 0), 2)
            status = "TRACKING" if tgt is not None else "LOST - searching"
            cv2.putText(frame, f"TARGET {status} | path {dist_px:.0f}px", (15, 112),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # ---- ball: simple marker only (no trajectory) ----
        if not args.no_ball:
            b = best_ball([c for c in ball_dets if c[2] >= args.ball_conf], poly,
                          args.ball_margin, args.ball_max_size)
            if b is not None:
                bx, by = int(b[0]), int(b[1])
                cv2.circle(frame, (bx, by), 12, COL["ball"], 2)
                cv2.putText(frame, f"BALL ({bx},{by})", (bx + 14, by - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL["ball"], 2)
                cw.writerow([idx, round(idx / fps, 3), -1, "ball", "",
                             round(b[2], 3), int(bx - b[3] / 2), int(by - b[4] / 2),
                             int(bx + b[3] / 2), int(by + b[4] / 2), bx, by])

        y = 28
        for label, key, color in (("T1", 1, COL[1]), ("T2", 2, COL[2]),
                                  ("REF", "ref", COL["referee"])):
            cv2.putText(frame, f"{label}: {counts[key]}", (15, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            y += 28

        writer.write(frame)

        # ---- one team / the referee at a time ----
        groups = defaultdict(list)
        for p in items:
            g = group_of(p)
            if g:
                groups[g].append(p)
        for g, gw_ in gwriters.items():
            img = raw.copy()
            for p in groups[g]:
                draw_player(img, p)
            cv2.putText(img, f"{g.upper()}: {len(groups[g])}", (15, 30), FONT, 0.9,
                        GROUP_COL[g], 2)
            gw_.write(img)
            for p in groups[g]:
                bx1, by1, bx2, by2 = [int(v) for v in p["box"]]
                gcsv[g][1].writerow([idx, round(idx / fps, 3), p["tid"], p["kind"],
                                     p["team"] or "", bx1, by1, bx2, by2,
                                     int((bx1 + bx2) / 2), by2])

        view = frame
        if focus != "all":
            view = raw.copy()
            for p in groups[focus]:
                draw_player(view, p)
            cv2.putText(view, f"{focus.upper()}: {len(groups[focus])}  "
                        f"(keys: 1 team1, 2 team2, r referee, a all)", (15, 30),
                        FONT, 0.8, GROUP_COL[focus], 2)
        if args.show:
            cv2.imshow("tracking (q quit | 1 team1 | 2 team2 | r referee | a all)", view)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            focus = {ord("1"): "team1", ord("2"): "team2", ord("r"): "referee",
                     ord("a"): "all"}.get(k, focus)
        idx += 1

    cap.release()
    writer.release()
    fcsv.close()
    for g in gwriters:
        gwriters[g].release()
        gcsv[g][0].close()
    if gwriters:
        print("Wrote team1.mp4/.csv, team2.mp4/.csv, referee.mp4/.csv")
    if tfile:
        tfile.close()
        print(f"Selected-player path saved to {args.target_csv}")
    cv2.destroyAllWindows()
    print(f"Done. {idx} frames -> {args.out}, {args.csv}")


if __name__ == "__main__":
    main()
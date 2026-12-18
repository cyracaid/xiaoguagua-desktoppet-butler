#!/usr/bin/env python3
"""Guagua desktop pet — pixel cat, pose-aware state machine, event triggers.

Run:   python3 guagua_pet.py
Quit:  right-click the cat -> 退出  (or Ctrl-C in the terminal)

Design (borrowed ideas):
  * vscode-pets: explicit "possible next states" graph + user-triggered events.
  * Shimeji: behaviours fire on conditions (cursor, dragged, dropped, idle user).
  * Pose distance (assets/transition_costs.json, tools/transition_costs.py):
    candidate next actions are weighted by how close their first frame is to the
    last frame of the current one; bridges show a single pose at a time
    so paws, ears and faces never overlap during transitions.

Options: --simulate N | --action NAME | --log | --scale K | --quit-after S
"""
import argparse
import json
import math
import os
import random
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")


def walk_position(origin, target, speed, elapsed):
    """Cruise, then brake smoothly to the exact destination."""
    distance = abs(target - origin)
    brake_time = min(0.35, 2 * distance / speed)
    cruise_time = (distance - speed * brake_time / 2) / speed
    if elapsed >= cruise_time + brake_time:
        return target, True
    if elapsed <= cruise_time:
        traveled = speed * elapsed
    else:
        t = elapsed - cruise_time
        traveled = speed * (cruise_time + t - t * t / (2 * brake_time))
    return origin + math.copysign(traveled, target - origin), False


# In the current 16-frame walk sheet, the two lowest, matching contact
# poses are frames 0 and 8. Each half-cycle spans about 16 source pixels.
WALK_PLANT_INTERVAL = 8
WALK_HALF_STRIDE_PX = 16
WALK_SETTLE_MS = 120
WALK_MIN_HALF_CYCLE_MS = 440


def walk_pose(distance, traveled, scale, frame_count):
    """Fit whole half-strides to the route, so braking ends on a plant."""
    half_steps = max(1, round(distance / (WALK_HALF_STRIDE_PX * scale)))
    frames = half_steps * WALK_PLANT_INTERVAL
    phase = min(1.0, traveled / distance) if distance else 1.0
    return int(phase * frames) % frame_count


SHEETS = {
    "smooth": ("round-pixel-cat/smooth-actions/round-cat-sprites-10.png",
               "round-pixel-cat/smooth-actions/sprite-layout.json"),
    "extra": ("round-pixel-cat/extra-actions/round-cat-sprites-extra.png",
              "round-pixel-cat/extra-actions/sprite-layout.json"),
    "quirky": ("round-pixel-cat/quirky-actions/round-cat-sprites-quirky.png",
               "round-pixel-cat/quirky-actions/sprite-layout.json"),
    "guagua": ("guagua-sprites.png", "guagua-layout.json"),   # from the real-cat video
    "turn": ("turn-sprites.png", "turn-layout.json"),         # drawn sit<->side turn in-betweens
}


# Playback-only cut for the current extra/yawn row. Keep the squint and
# mouth closing, but omit frames 23–40 with the exaggerated open mouth.
SOFT_YAWN = (
    (0, 120), (7, 60), (13, 55), (17, 50), (18, 45), (19, 45), (20, 45),
    (21, 45), (22, 55), (41, 45), (42, 45), (43, 45), (44, 45), (45, 50),
    (47, 60), (51, 60), (57, 70), (64, 70), (72, 140),
)


def load_layouts():
    reg = {}
    cuts = {}
    for sheet, (_, lay) in SHEETS.items():
        with open(os.path.join(ASSETS, lay)) as f:
            for name, a in json.load(f)["animations"].items():
                if name == "yawn" and (sheet, a["row"], a["frameCount"]) == ("extra", 8, 73):
                    cuts[name], durations = zip(*SOFT_YAWN)
                    reg[name] = (sheet, a["row"], len(durations), durations)
                else:
                    cuts.pop(name, None)
                    reg[name] = (sheet, a["row"], a["frameCount"], a["frameDurationsMs"])
    return reg, cuts


LAYOUT, FRAME_CUTS = load_layouts()
try:
    with open(os.path.join(ASSETS, "transition_costs.json")) as f:
        COST = json.load(f)
except OSError:
    COST = {}

PEEKS = {"peek-in", "peek-meow", "look-up", "tongue-meow", "look-down", "rise-up", "stargaze"}
FX = {"_duck", "_hide", "_unduck", "_emerge"}
SLEEP_POSES = ["sleep", "sleep-loaf", "sleep-on-side", "sleep-chin-on-paws",
               "sleep-sploot", "sleep-tail-hug", "sleep-paw-over-eyes", "sleep-belly-up"]
SLEEPERS = set(SLEEP_POSES)

# The transparent tiles are the same size, but the cat was drawn at
# different scales. Correct the optical size of each pose as a whole,
# not each frame, so steps and breathing retain their natural motion.
# (magnification, source center x, source contact y, target contact y)
POSE_FIT = {
    "walk": (1.055, 33, 58, 58),
    "trot": (1.04, 33, 58, 58),
    "sniff": (1.08, 33, 57, 57),
    "sleep-loaf": (1.24, 37, 55, 58),
    "sleep-on-side": (1.08, 33, 58, 58),
    "sleep-sploot": (1.14, 33.5, 58, 58),
    "sleep-paw-over-eyes": (1.06, 33, 57, 58),
    "sleep-belly-up": (1.07, 33, 57, 58),
}


def fit_pose(im, name, smooth):
    fit = POSE_FIT.get(name)
    if fit is None:
        return im
    from PIL import Image
    scale, x, old_floor, new_floor = fit
    inv = 1 / scale
    unit = im.width / 66
    # Pillow maps output coordinates back into the unscaled tile.
    return im.transform(im.size, Image.Transform.AFFINE,
                        (inv, 0, (x - 33 * inv) * unit,
                         0, inv, (old_floor - new_floor * inv) * unit),
                        resample=Image.Resampling.BICUBIC if smooth else Image.Resampling.NEAREST)

# ── state graph: state -> [(next, weight)]; weights are multiplied by pose closeness
TABLE = {
    "idle": [("walk", .23), ("yawn", .04), ("tail-swish", .12),
             ("head-tilt", .10), ("ear-perk", .10), ("sniff", .09), ("knead", .14),
             ("stretch", .12), ("meow", .04), ("crossed-paws", .08), ("penguin-sit", .06),
             ("paw-wave", .10), ("tap-yarn-ball", .12), ("groom", .08),
             ("butt-up-peek", .05), ("melting-in-a-box", .04), ("upside-down-peek", .04)],
    "yawn": [("doze-sitting", .45), ("idle", .40), ("stretch", .15)],   # after waking → stretch
    "doze-sitting": [("SLEEP", .85), ("idle", .15)],
    "stretch": [("walk", .35), ("sniff", .10), ("idle", .55)],
    "walk": [("sniff", .25), ("stretch", .15), ("tap-yarn-ball", .10), ("walk", .03), ("idle", .47)],
    "trot": [("walk", .30), ("sniff", .20), ("idle", .50)],
    "sniff": [("walk", .30), ("tap-yarn-ball", .20), ("stretch", .10), ("idle", .40)],
    "tap-yarn-ball": [("pounce", .30), ("walk", .15), ("sniff", .10), ("idle", .45)],
    "pounce": [("belly-roll", .30), ("stretch", .30), ("idle", .40)],
    "belly-roll": [("stretch", .50), ("walk", .20), ("idle", .30)],
    "knead": [("doze-sitting", .35), ("idle", .65)],
    "tail-swish": [("idle", .65), ("walk", .35)],
    "head-tilt": [("idle", .55), ("ear-perk", .20), ("meow", .25)],
    "ear-perk": [("idle", .50), ("head-tilt", .25), ("sniff", .25)],
    "meow": [("idle", .85), ("ear-perk", .15)],
    "paw-wave": [("idle", 1.0)],
    "groom": [("idle", .80), ("ear-perk", .20)],
    "crossed-paws": [("idle", .6), ("doze-sitting", .4)],
    "penguin-sit": [("idle", 1.0)],
    "butt-up-peek": [("idle", 1.0)],
    "melting-in-a-box": [("idle", .6), ("doze-sitting", .4)],
    "upside-down-peek": [("idle", 1.0)],
    # real-cat peek chain: "waiting for the human" (entered only by the user-away event)
    "peek-in": [("peek-meow", .70), ("look-up", .30)],
    "peek-meow": [("look-up", 1.0)],
    "look-up": [("tongue-meow", .45), ("stargaze", .35), ("look-down", .20)],
    "tongue-meow": [("look-down", .50), ("stargaze", .50)],
    "look-down": [("rise-up", 1.0)],
    "rise-up": [("stargaze", .60), ("look-up", .40)],
    "stargaze": [("_unduck", .70), ("look-up", .30)],
}
DWELL = {  # ("loops"|"secs", lo, hi); default 1 loop
    "idle": ("secs", 4, 8), "knead": ("loops", 1, 2),
    "tail-swish": ("loops", 2, 3), "sniff": ("loops", 1, 2),
    "sleep": ("secs", 40, 120),
}

# What fires which action (implemented in Pet.sense / react / fall)
EVENTS = {
    "cursor lingers near (2.5 s)": "ear-perk → head-tilt → paw-wave | tap-yarn-ball",
    "cursor sweeps past fast": "face cursor → pounce (cooldown 90 s)",
    "user idle 90 s (awake)": "sink below the floor → rise back up → head-tilt / ear-perk (looking for you)",
    "user idle 5 min": "walk back to the right-side nook, then sleep until you are back",
    "user returns": "asleep: yawn → stretch; peeking: tongue-meow → leave; away > 3 min: meow",
    "click": "asleep: wake; peeking: tongue-meow; else ear-perk/head-tilt/meow/paw-wave",
    "3 clicks in 3 s (petting)": "knead",
    "dragged and dropped": "fall → ear-perk",
    "on the hour": "meow",
    "23:00–06:00": "sleepier baseline (more doze-sitting, fewer walks)",
}


# Pose groups. The middle two old turn tiles visibly detach the head.
# The forward bridge uses only the two intact silhouettes, never a blend.
FRONT_TURN_MS = 210


def front_turn_frame(elapsed):
    if .027 <= elapsed < .095:
        return 0              # begin leaning in the direction of travel
    if .095 <= elapsed < .170:
        return 3              # settle into almost-full profile
    return None

GROUP = {}
for _n in ("idle meow tail-swish yawn ear-perk head-tilt paw-wave groom doze-sitting "
           "penguin-sit").split():
    GROUP[_n] = "sit"
for _n in ("knead crossed-paws sleep sleep-chin-on-paws sleep-tail-hug").split():
    GROUP[_n] = "loaf"
for _n in ("walk trot sniff stretch pounce tap-yarn-ball butt-up-peek belly-roll").split():
    GROUP[_n] = "side"
for _n in ("sleep-on-side sleep-belly-up sleep-sploot sleep-loaf sleep-paw-over-eyes "
           "upside-down-peek").split():
    GROUP[_n] = "lie"
GROUP["melting-in-a-box"] = "box"
for _n in ("peek-in peek-meow look-up tongue-meow look-down rise-up stargaze").split():
    GROUP[_n] = "peek"


# Any pose change routes through hub poses (sit - loaf - lie, sit - side, loaf - box). Each hop is a
# squash-through: the old pose is compressed toward the midpoint of the two silhouettes, then the new
# pose grows out of it, so two poses are never drawn on top of each other (see build_bridge).
HUBS = {"sit": ("idle", 0), "loaf": ("knead", 0), "lie": ("sleep-on-side", 0),
        "side": ("walk", 0), "box": ("melting-in-a-box", 0)}
EDGES = {"sit": ("loaf", "side"), "loaf": ("sit", "lie", "side", "box"), "lie": ("loaf",),
         "side": ("sit", "loaf"), "box": ("loaf",)}
BRIDGE_FRAME_S = 0.055


def group_path(a, b):
    prev, queue = {a: None}, [a]
    while queue:
        g = queue.pop(0)
        if g == b:
            break
        for n in EDGES.get(g, ()):
            if n not in prev:
                prev[n] = g
                queue.append(n)
    if b not in prev:
        return None
    path, g = [], b
    while g is not None:
        path.insert(0, g)
        g = prev[g]
    return path


def bridge(a, b):
    """None | 'step' | 'path'"""
    ga, gb = GROUP.get(a), GROUP.get(b)
    c = COST.get(a, {}).get(b, 0)
    if ga is None or gb is None or "peek" in (ga, gb):
        return "step" if c >= .2 else None
    if ga == gb:
        return "path" if c >= .2 else None
    return "path" if group_path(ga, gb) else "step"


def closeness(a, b):
    c = COST.get(a, {}).get(b)
    k = 1.0 if c is None else max(0.4, math.exp(-c / 0.30))
    if GROUP.get(a) != GROUP.get(b):
        k *= 0.5          # crossing poses costs a bridge, so do it less often
    return k


def pick(cur, rng, sleepy=0.0, run=0, recent=()):
    ws = []
    for n, w in TABLE[cur]:
        if n in ("doze-sitting", "SLEEP"):
            w *= 1 + 5 * sleepy
        elif n in ("walk", "tap-yarn-ball", "pounce"):
            w *= 1 - 0.7 * sleepy
        tgt = "sleep" if n == "SLEEP" else n
        if tgt in LAYOUT:
            w *= closeness(cur, tgt)
        if cur == "idle" and n in recent:
            w *= .08        # favour a different idle activity, not the same loop
        if run >= 3 and GROUP.get(cur) == "side" and GROUP.get(tgt) != "side":
            w *= 4        # long side-view session: time to sit back down
        ws.append(w)
    return rng.choices([n for n, _ in TABLE[cur]], weights=ws)[0]


def next_state(cur, rng, sleepy=0.0, woke=False, run=0, recent=()):
    if cur in SLEEPERS:
        return "yawn"                      # wake-up: yawn → stretch → idle
    if cur == "yawn" and woke:
        return "stretch"
    nxt = pick(cur, rng, sleepy, run, recent)
    if nxt == "SLEEP":
        return rng.choice(SLEEP_POSES[:6] if rng.random() < .85 else SLEEP_POSES)
    return nxt


def simulate(n, seed=None):
    rng = random.Random(seed)
    cur, woke, sleepy, t, prev, run = "idle", False, 0.0, 0.0, None, 0
    for _ in range(n):
        d = DWELL.get("sleep" if cur in SLEEPERS else cur)
        one = sum(LAYOUT[cur][3]) / 1000 if cur in LAYOUT else 1.0
        if cur == "walk":
            dur = rng.uniform(4, 12)
        elif d and d[0] == "secs":
            dur = rng.uniform(d[1], d[2])
        elif d:
            dur = one * rng.randint(d[1], d[2])
        else:
            dur = one
        b = bridge(prev, cur) if prev else None
        br = f"  ~{b}" if b else ""
        print(f"{t:7.1f}s  {cur:<18} {dur:5.1f}s{br}")
        t += dur
        sleepy = 0.0 if cur in SLEEPERS else min(1, sleepy + (.09 if cur == "yawn" else dur / 480))
        prev = cur
        was = cur in SLEEPERS
        run = run + 1 if GROUP.get(cur) == "side" else 0
        nxt = next_state(cur, rng, sleepy, woke, run)
        woke = was or (woke and nxt == "stretch")
        cur = "idle" if nxt == "_unduck" else nxt


# ── Qt ─────────────────────────────────────────────────────────────────────
def run_gui(args):
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QImage, QPixmap, QPainter, QCursor
    from PyQt5.QtWidgets import QApplication, QWidget, QMenu

    app = QApplication(sys.argv)
    from PyQt5.QtCore import QLockFile
    lock = QLockFile(os.path.join(os.path.expanduser("~"), ".guagua_pet.lock"))
    if not os.environ.get("GP_NOLOCK") and not lock.tryLock(100):        # one cat at a time
        print("guagua_pet is already running (right-click the cat → 退出 first).")
        sys.exit(1)
    native_cocoa = app.platformName() == "cocoa"
    if native_cocoa:
        try:
            import AppKit
            AppKit.NSApplication.sharedApplication().setActivationPolicy_(
                AppKit.NSApplicationActivationPolicyAccessory)
        except Exception:
            pass
    import re
    import subprocess
    idle_cache = {"t": 0.0, "v": 0.0}

    def user_idle():
        """seconds since last keyboard/mouse input (ioreg HIDIdleTime; no permission needed)"""
        if os.environ.get("GP_FAKE_IDLE"):          # testing: pretend the user is away
            return float(os.environ["GP_FAKE_IDLE"])
        now = time.time()
        if now - idle_cache["t"] > 2.5:
            idle_cache["t"] = now
            try:
                out = subprocess.run(["ioreg", "-c", "IOHIDSystem", "-d", "4"],
                                     capture_output=True, text=True, timeout=2).stdout
                m = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', out)
                idle_cache["v"] = int(m.group(1)) / 1e9 if m else 0.0
            except Exception:
                idle_cache["v"] = 0.0
        return idle_cache["v"] + (now - idle_cache["t"])

    from PIL import Image as PILImage
    sheets = {k: PILImage.open(os.path.join(ASSETS, v[0])).convert("RGBA")
              for k, v in SHEETS.items()}
    cache = {}
    cfg_path = os.path.join(os.path.expanduser("~"), ".guagua_pet.json")
    saved = {}
    try:
        saved = json.load(open(cfg_path))
    except (OSError, ValueError):
        pass
    cfg = {"sc": args.scale or float(saved.get("scale", 1.75)),
           "smooth": saved.get("smooth", True)}
    dpr = QApplication.primaryScreen().devicePixelRatio()

    def save_cfg():
        try:
            json.dump({"scale": cfg["sc"], "smooth": cfg["smooth"]}, open(cfg_path, "w"))
        except OSError:
            pass

    def spr():
        return int(66 * cfg["sc"])

    import numpy as np
    import cv2

    def defringe(im):
        """Drop the dark rim of the source art: edge pixels take the colour of the
        nearest interior pixels, so the silhouette ends clean with no outline."""
        a = np.asarray(im, dtype=np.float32)
        col, al = a[..., :3].copy(), a[..., 3] > 127
        core = cv2.erode(al.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ring = al & ~core
        w = core.astype(np.float32)
        for _ in range(2):
            num = cv2.blur(col * w[..., None], (3, 3))
            den = cv2.blur(w, (3, 3))
            fill = ring & (w == 0) & (den > 0)
            col[fill] = num[fill] / den[fill][:, None]
            w = np.where(fill, 1.0, w)
        out = np.dstack([col, a[..., 3]])
        return PILImage.fromarray(out.astype(np.uint8), "RGBA")

    def smooth_up(im, px):
        """66px RGBA -> px: bleed colours past the edge (no halos), bicubic colour,
        bicubic alpha re-sharpened into a clean anti-aliased contour."""
        a = np.asarray(im, dtype=np.float32)
        col, al = a[..., :3].copy(), a[..., 3] / 255.0
        w = (al > 0.5).astype(np.float32)
        for _ in range(4):
            num = cv2.blur(col * w[..., None], (3, 3))
            den = cv2.blur(w, (3, 3))
            fill = (w == 0) & (den > 0)
            col[fill] = num[fill] / den[fill][:, None]
            w = np.where(fill, 1.0, w)
        col = cv2.resize(col, (px, px), interpolation=cv2.INTER_CUBIC)
        al = cv2.resize((al > 0.5).astype(np.float32), (px, px), interpolation=cv2.INTER_LINEAR)
        al = cv2.GaussianBlur(al, (0, 0), 0.75 * px / 66.0)       # round off the stair-steps
        k = max(3.0, px / 66.0 * 2.2)
        al = np.clip((al - 0.5) * k + 0.5, 0, 1)
        blur = cv2.GaussianBlur(col, (0, 0), 1.0 * px / 66.0)
        col = np.clip(col + 0.5 * (col - blur), 0, 255)          # light sharpen
        out = np.dstack([col, al * 255.0]).astype(np.uint8)
        return PILImage.fromarray(out, "RGBA")

    class LazyFrames:
        """Pixmaps are built the first time a frame is drawn (no stall on first use)."""

        def __init__(self, name, flip):
            self.name, self.flip = name, flip
            self.sheet, self.row, cnt, _ = LAYOUT[name]
            self.src = list(FRAME_CUTS.get(name, range(cnt)))
            self.px = int(round(spr() * dpr))
            self.smooth = cfg["smooth"]
            self.pms = {}

        def __len__(self):
            return len(self.src)

        def __getitem__(self, k):
            k = range(len(self.src))[k]
            if k not in self.pms:
                i, px = self.src[k], self.px
                im = sheets[self.sheet].crop((i * 66, self.row * 66, i * 66 + 66, self.row * 66 + 66))
                im = defringe(im)
                im = smooth_up(im, px) if self.smooth else im.resize((px, px), PILImage.NEAREST)
                im = fit_pose(im, self.name, self.smooth)
                if self.flip:
                    im = im.transpose(PILImage.FLIP_LEFT_RIGHT)
                qi = QImage(im.tobytes(), px, px, px * 4, QImage.Format_RGBA8888).copy()
                pm = QPixmap.fromImage(qi)
                pm.setDevicePixelRatio(dpr)
                self.pms[k] = pm
            return self.pms[k]

    def frames(name, flip):
        key = (name, flip, cfg["sc"], cfg["smooth"])
        if key not in cache:
            cache[key] = LazyFrames(name, flip)
        return cache[key]

    def raw_tile(name, i):
        """66px frame with its pose fit applied (nearest), exactly as the sheets draw it"""
        sheet, row, cnt, _ = LAYOUT[name]
        cut = FRAME_CUTS.get(name)
        col = cut[min(i, len(cut) - 1)] if cut else min(i, cnt - 1)
        im = sheets[sheet].crop((col * 66, row * 66, col * 66 + 66, row * 66 + 66))
        return fit_pose(im, name, False)

    def tile_box(im):
        bb = im.getchannel("A").point(lambda v: 255 if v > 10 else 0).getbbox()
        return bb or (0, 0, 66, 66)

    def place(im, src, dst):
        sx0, sy0, sx1, sy1 = src
        dx0, dy0, dx1, dy1 = dst
        kx, ky = (dx1 - dx0) / (sx1 - sx0), (dy1 - dy0) / (sy1 - sy0)
        return im.transform((66, 66), PILImage.Transform.AFFINE,
                            (1 / kx, 0, sx0 - dx0 / kx, 0, 1 / ky, sy0 - dy0 / ky),
                            resample=PILImage.Resampling.NEAREST)

    def squash(a, b, n=3):
        ba, bb = tile_box(a), tile_box(b)
        mid = [(ba[k] + bb[k]) / 2 for k in range(4)]
        out = []
        for k in range(1, n + 1):
            t = k / (n + 1)
            if t <= .5:
                u = t / .5 * .9
                out.append(place(a, ba, [ba[m] + (mid[m] - ba[m]) * u for m in range(4)]))
            else:
                u = (t - .5) / .5
                out.append(place(b, bb, [mid[m] * (1 - u) + bb[m] * u for m in range(4)]))
        return out

    def build_bridge(cur_key, prev, name, flip):
        path = group_path(GROUP.get(prev), GROUP.get(name))
        if not path or cur_key is None:
            return []
        kf = [raw_tile(*cur_key)]
        for i in range(1, len(path)):
            edge = (path[i - 1], path[i])
            if "turn-sit-side" in LAYOUT and edge in (("sit", "side"), ("side", "sit")):
                for c in ((0, 3) if edge[0] == "sit" else (3, 0)):
                    kf.append(raw_tile("turn-sit-side", c))
            if i < len(path) - 1 and HUBS[path[i]][0] in LAYOUT:
                kf.append(raw_tile(*HUBS[path[i]]))
        kf.append(raw_tile(name, 0))
        tiles = []
        for i in range(len(kf) - 1):
            tiles += squash(kf[i], kf[i + 1])
            if i + 2 < len(kf):
                tiles.append(kf[i + 1])
        px = int(round(spr() * dpr))
        out = []
        for im in tiles:
            im = smooth_up(im, px) if cfg["smooth"] else im.resize((px, px), PILImage.NEAREST)
            if flip:
                im = im.transpose(PILImage.FLIP_LEFT_RIGHT)
            qi = QImage(im.tobytes(), px, px, px * 4, QImage.Format_RGBA8888).copy()
            pm = QPixmap.fromImage(qi)
            pm.setDevicePixelRatio(dpr)
            out.append(pm)
        return out

    def ease(p):
        return p * p * (3 - 2 * p)

    class Pet(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint
                                | Qt.Tool | Qt.NoDropShadowWindowHint)
            for a in (Qt.WA_TranslucentBackground, Qt.WA_ShowWithoutActivating,
                      Qt.WA_MacAlwaysShowToolWindow):
                self.setAttribute(a)
            self.rng = random.Random()
            self.facing = -1
            self.state, self.prev, self.woke, self.sleepy = "idle", None, False, 0.0
            self.idle_recent = []
            self.pose_history = []
            self.fi, self.loops_left, self.until = 0, 1, 0.0
            self.walk_origin = self.walk_target = 0
            self.speed = 80
            self.walk_last = self.walk_settle_until = None
            self.walk_elapsed = self.walk_frame_elapsed = 0.0
            self.sink, self.fx, self.fx_sprite, self.after_hide = 0.0, None, "idle", "_emerge"
            self.rise_from = self.rise_t0 = 0.0
            self.rise_dur = 1.0
            self.xf = None                  # (old pixmap, offset, t0, dur, kind)
            self.cur_key, self.xf_seq = None, []
            self.side_run = 0
            self.cur_pm, self.cur_offset = None, 0
            self.queue = []                 # forced next states (event scripts)
            self.drag, self.fall_v = None, None
            self.clicks, self.cool = [], {}
            self.hover_t0 = None
            self.last_pos, self.last_t = QCursor.pos(), time.time()
            self.away_since, self.hour_done = None, -1
            self.resize_to_scale()
            g = self.geo()
            self.move(g.right() - self.width() - 160, self.floor_y())
            self.timer = QTimer(self)
            self.timer.setSingleShot(True)
            self.timer.timeout.connect(self.tick)
            self.sensor = QTimer(self)
            self.sensor.timeout.connect(self.sense)
            self.sensor.start(300)
            if args.action == "walk-sniff":
                self.preview_walk_sniff()
            elif args.action == "walk-sit":
                self.preview_walk_to("idle")
            elif args.action == "home-sleep":
                self.go_home()
            else:
                self.enter(args.action or "idle")
            self.show()
            self.raise_()
            self.pin_all_spaces()

        # geometry
        def resize_to_scale(self):
            self.W = spr() + 16
            self.setFixedSize(self.W, self.W)

        def geo(self):
            return QApplication.primaryScreen().availableGeometry()

        def floor_y(self):
            return self.geo().bottom() - self.W + 10

        def home_x(self):
            """Keep the sleeping nook inside the usable screen at any scale."""
            g = self.geo()
            return max(g.left(), g.right() - self.W + 1 - round(16 * cfg["sc"]))

        def go_home(self):
            target = self.home_x()
            self.log("home: right-side sleeping nook")
            if self.drag or self.fall_v is not None:
                return
            if abs(self.x() - target) <= 1:
                self.queue = []
                return self.enter("sleep-loaf")
            self.queue = ["sleep-loaf"]
            self.enter("walk", walk_target=target)

        def pin_all_spaces(self):
            if not native_cocoa:
                return
            try:
                import objc
                from AppKit import (NSWindowCollectionBehaviorCanJoinAllSpaces as A,
                                    NSWindowCollectionBehaviorFullScreenAuxiliary as B)
                w = objc.objc_object(c_void_p=int(self.winId())).window()
                w.setCollectionBehavior_(A | B)
                w.setLevel_(25)
                w.setHidesOnDeactivate_(False)
            except Exception as ex:
                if args.log:
                    print("pin_all_spaces:", ex)

        def log(self, msg):
            if args.log:
                print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)

        # ── state entry ──
        def enter(self, name, woke=False, walk_target=None):
            # groom was repainted (the grounded leg on the raised-paw side is gone, so no third
            # arm). ear-scratch still has a tail crossing the head: never play it.
            if name == "ear-scratch":
                name = "ear-perk"
            prev = self.state
            self.pose_history = (self.pose_history + [(name, time.monotonic())])[-8:]
            self.log(f"-> {name}" + (f"   (queue {self.queue})" if self.queue else ""))
            self.prev, self.state, self.woke, self.fi = prev, name, woke, 0
            self.xf = None
            self.walk_settle_until = None
            self.rise_from = 0
            if name in FX:
                dur = {"_duck": .55, "_hide": 1.0, "_unduck": .9, "_emerge": .8}[name]
                self.fx = (name, time.time(), dur)
                self.fx_sprite = "stargaze" if name == "_unduck" else "idle"
                self.sink = 1.0 if name in ("_hide", "_emerge") else 0.0
                self.schedule(30)
                return
            self.fx = None
            if name not in LAYOUT:
                return self.enter("idle")
            # Bridge poses without drawing both cats in the same frame.
            br = bridge(prev, name) if prev in LAYOUT and name != "peek-in" else None
            if prev == "walk" and name == "sniff":
                br = "step"
            if self.cur_pm is not None and br == "path":
                seq = build_bridge(self.cur_key, prev, name, self.facing > 0 and name not in PEEKS)
                if seq:
                    self.xf_seq = seq
                    self.xf = (None, 0, time.monotonic(), len(seq) * BRIDGE_FRAME_S, "path")
                else:
                    br = None
            elif self.cur_pm is not None and br:
                self.xf = (self.cur_pm, self.cur_offset, time.monotonic(), .075, "step")
            d = DWELL.get("sleep" if name in SLEEPERS else name)
            if name in ("walk", "trot"):
                self.start_walk(force_trot=name == "trot", target=walk_target)
            elif d and d[0] == "secs":
                self.until, self.loops_left = time.time() + self.rng.uniform(d[1], d[2]), 0
            else:
                self.until = 0
                self.loops_left = self.rng.randint(d[1], d[2]) if d else 1
            if self.xf and br == "front-turn":
                # Warm each sheet after deciding facing, so the initial paint
                # of an uncached turn doesn't consume its timing budget.
                frames("turn-sit-side", self.facing > 0)
                frames(self.state, self.facing > 0)
                old, off, _, dur, kind = self.xf
                self.xf = (old, off, time.monotonic(), dur, kind)
            if name == "peek-in":     # slowly rise from behind the floor
                self.rise_from, self.rise_t0, self.rise_dur = 1.0, time.time(), 1.3
            self.update()
            self.schedule(16 if self.state in ("walk", "trot") or br == "path" else self.dur())

        def preview_walk_sniff(self):
            self.preview_walk_to("sniff")

        def preview_walk_to(self, pose):
            g = self.geo()
            distance = round(96 * cfg["sc"])
            x = self.x()
            target = x - distance if x - distance >= g.left() else x + distance
            self.queue = [pose]
            self.enter("walk", walk_target=target)

        def start_walk(self, force_trot=False, target=None):
            g = self.geo()
            lo = g.left() - 10
            hi = max(lo, g.right() - self.W + 10)
            tx = self.x()
            if target is None:
                # Shorter patrols let other idle actions happen more often.
                max_leg = round(180 * cfg["sc"])
                local_lo = max(lo, min(hi, self.x() - max_leg))
                local_hi = min(hi, max(lo, self.x() + max_leg))
                for _ in range(8):
                    tx = self.rng.randint(local_lo, local_hi)
                    if abs(tx - self.x()) > min(max_leg / 2, (hi - lo) / 3):
                        break
            else:
                tx = max(lo, min(hi, target))
            self.walk_origin, self.walk_target = self.x(), tx
            self.walk_last = None if self.xf else time.monotonic()
            self.walk_elapsed = self.walk_frame_elapsed = 0.0
            self.facing = 1 if tx > self.x() else -1
            far = "trot" in LAYOUT and force_trot
            self.state = "trot" if far else "walk"
            if far:
                self.speed = 300
            else:
                cycle_ms = max(WALK_MIN_HALF_CYCLE_MS, sum(LAYOUT["walk"][3][:WALK_PLANT_INTERVAL]))
                self.speed = WALK_HALF_STRIDE_PX * cfg["sc"] * 1000 / cycle_ms
            self.loops_left = 0
            self.until = 0

        def dur(self):
            _, _, cnt, durs = LAYOUT[self.state]
            d = durs[min(self.fi, cnt - 1)]
            if self.state in SLEEPERS:
                d *= 1.5
            return max(30, int(d))

        def schedule(self, ms):
            if self.xf or self.rise_from:
                ms = min(ms, 33)
            self.timer.start(ms)

        def tick_walk(self, frame_count):
            now = time.monotonic()
            if self.walk_settle_until is not None:
                if now >= self.walk_settle_until:
                    return self.advance()
                return self.schedule(max(1, math.ceil((self.walk_settle_until - now) * 1000)))
            # Avoid jumping across the desktop after a sleep or a busy GUI tick.
            dt = min(now - self.walk_last, 0.10) if self.walk_last is not None else 0.0
            self.walk_last = now
            self.walk_elapsed += dt
            x, arrived = walk_position(self.walk_origin, self.walk_target,
                                       self.speed, self.walk_elapsed)
            self.move(round(x), self.y())
            if self.state == "walk":
                self.fi = walk_pose(abs(self.walk_target - self.walk_origin),
                                    abs(x - self.walk_origin), cfg["sc"], frame_count)
                if arrived:
                    self.walk_settle_until = now + WALK_SETTLE_MS / 1000
                    self.log("walk: paws planted")
                self.update()
                return self.schedule(WALK_SETTLE_MS if arrived else 16)
            if arrived:
                return self.advance()
            self.walk_frame_elapsed += dt
            while self.walk_frame_elapsed >= self.dur() / 1000:
                self.walk_frame_elapsed -= self.dur() / 1000
                self.fi = (self.fi + 1) % frame_count
            self.update()
            self.schedule(16)

        # ── frame tick ──
        def tick(self):
            if self.drag or self.fall_v is not None:
                return
            if self.fx:
                kind, t0, dur = self.fx
                p = min(1.0, (time.time() - t0) / dur)
                if kind in ("_duck", "_unduck"):
                    self.sink = ease(p)
                elif kind == "_emerge":
                    self.sink = 1 - ease(p)
                self.update()
                if p < 1:
                    return self.schedule(30)
                if kind == "_duck":
                    self.after_hide = "_emerge"
                    self.enter("_hide")
                elif kind == "_unduck":
                    self.after_hide = "_emerge"
                    self.enter("_hide")
                elif kind == "_hide":
                    self.enter(self.after_hide)
                elif kind == "_emerge":      # pixel-cat peek: rise from behind the floor, look around
                    self.queue = ["head-tilt", "ear-perk"]
                    self.enter("ear-perk")
                else:
                    self.enter("idle")
                return
            if self.xf and time.monotonic() - self.xf[2] >= self.xf[3]:
                self.xf = None
            if self.rise_from and time.time() - self.rise_t0 >= self.rise_dur:
                self.rise_from = 0
            _, _, cnt, _ = LAYOUT[self.state]
            if self.xf:                       # hold the animation still while bridging
                self.update()
                return self.schedule(16 if self.xf[4] == "path" else 33)
            if self.state in ("walk", "trot"):
                return self.tick_walk(cnt)
            self.fi += 1
            if self.fi >= cnt:
                self.fi = 0
                if self.until:
                    if time.time() >= self.until:
                        return self.advance()
                else:
                    self.loops_left -= 1
                    if self.loops_left <= 0:
                        return self.advance()
            self.update()
            self.schedule(self.dur())

        def advance(self):
            cur = self.state
            if cur in SLEEPERS and self.away_since is not None and user_idle() > 30:
                return self.enter(cur)          # user still away: keep sleeping
            if cur in SLEEPERS:
                self.sleepy = 0.0
            elif cur == "yawn":
                self.sleepy = min(1, self.sleepy + .09)
            else:
                self.sleepy = min(1, self.sleepy + .02)
            h = time.localtime().tm_hour
            base = .30 if (h >= 23 or h < 6) else 0
            sl = max(base, min(self.sleepy, .25) if user_idle() < 60 else self.sleepy)
            if self.queue:
                nxt = self.queue.pop(0)
                return self.enter(nxt, woke=(nxt == "stretch" and self.woke))
            if cur in SLEEPERS:
                return self.enter("yawn", woke=True)
            self.side_run = self.side_run + 1 if GROUP.get(cur) == "side" else 0
            nxt = next_state(cur, self.rng, sl, self.woke, self.side_run, self.idle_recent)
            if cur == "idle":
                self.idle_recent = [nxt] + [p for p in self.idle_recent if p != nxt][:2]
            self.enter(nxt, woke=self.woke and cur == "yawn")

        # ── painting ──
        def paintEvent(self, _):
            p = QPainter(self)
            S = spr()
            x = (self.W - S) // 2
            if self.fx:
                name = self.fx_sprite
                fr = frames(name, self.facing > 0 and name not in PEEKS)
                pm = fr[0 if name == "idle" else len(fr) - 1]
                offset = int(self.sink * (S + 8))
                p.drawPixmap(x, self.W - S + offset, pm)
                self.cur_pm, self.cur_offset = pm, offset
                self.cur_key = (name, 0 if name == "idle" else len(fr) - 1)
                return
            if self.xf and self.xf[4] == "path":
                i = min(len(self.xf_seq) - 1, int((time.monotonic() - self.xf[2]) / BRIDGE_FRAME_S))
                p.drawPixmap(x, self.W - S, self.xf_seq[i])
                return
            name = self.state
            fr = frames(name, self.facing > 0 and name not in PEEKS)
            pm = fr[min(self.fi, len(fr) - 1)]
            self.cur_key = (name, min(self.fi, len(fr) - 1))
            # The sniff sheet's paws end one source pixel above walk's plant.
            offset = round(S / 66) if name == "sniff" else 0
            if self.rise_from:
                q = min(1.0, (time.time() - self.rise_t0) / self.rise_dur)
                offset += int((1 - ease(q)) * self.rise_from * (S + 8))
            if self.xf:
                old, old_offset, t0, duration, kind = self.xf
                elapsed = time.monotonic() - t0
                if kind == "front-turn":
                    i = front_turn_frame(elapsed)
                    if i is not None:
                        pm, offset = frames("turn-sit-side", self.facing > 0)[i], 0
                    elif elapsed < .027:
                        pm, offset = old, old_offset
                elif elapsed < duration / 2:
                    pm, offset = old, old_offset
            # Never squash the entire cat or draw two overlapping poses.
            p.drawPixmap(x, self.W - S + offset, pm)
            self.cur_pm, self.cur_offset = pm, offset

        # ── events ──
        def cooldown(self, key, secs):
            now = time.time()
            if now < self.cool.get(key, 0):
                return False
            self.cool[key] = now + secs
            return True

        def busy(self):
            return (bool(self.fx) or bool(self.drag) or self.fall_v is not None
                    or self.state in PEEKS or self.walk_settle_until is not None)

        def script(self, first, *rest):
            """interrupt now with `first`, then play `rest` before normal choices resume"""
            self.queue = list(rest)
            self.enter(first)

        def sense(self):
            now = time.time()
            idle = user_idle()
            cp = QCursor.pos()
            c = self.geometry().center()
            dx, dy = cp.x() - c.x(), cp.y() - c.y()
            dist = math.hypot(dx, dy)
            dt = max(now - self.last_t, 1e-3)
            spd = math.hypot(cp.x() - self.last_pos.x(), cp.y() - self.last_pos.y()) / dt
            self.last_pos, self.last_t = cp, now
            asleep = self.state in SLEEPERS or self.state == "doze-sitting"

            if self.away_since is not None and idle < 2:       # user came back
                away = now - self.away_since
                self.away_since = None
                self.log(f"event: user back after {away:.0f}s")
                if asleep:
                    self.queue = []
                    return self.enter("yawn", woke=True)
                if self.state in PEEKS:
                    self.queue = ["_unduck"]
                    return self.enter("tongue-meow")
                if away > 180 and not self.busy():
                    self.script("meow")
                return
            if idle > 60 and self.away_since is None:
                self.away_since = now - idle
            if idle > 300 and not asleep and not self.busy() and self.cooldown("sleep", 600):
                self.log("event: user idle 5 min")
                return self.go_home()
            if 90 < idle < 280 and self.state == "idle" and not self.busy() \
                    and self.cooldown("peek", 420):
                self.log("event: user idle 90 s")
                return self.enter("_duck")
            if idle >= 30 or self.busy() or asleep:
                return
            lt = time.localtime()
            if lt.tm_min == 0 and self.hour_done != lt.tm_hour:
                self.hour_done = lt.tm_hour
                return self.script("meow")
            if self.state in ("idle", "tail-swish", "sniff", "crossed-paws"):
                if dist < 420 and abs(dx) > 40:
                    nf = 1 if dx > 0 else -1
                    if nf != self.facing:
                        self.facing = nf
                        self.update()
                if spd > 1400 and dist < 350 and self.cooldown("pounce", 90):
                    self.log("event: cursor sweeps")
                    return self.script("pounce")
                if dist < 170 and spd < 250:
                    self.hover_t0 = self.hover_t0 or now
                    if now - self.hover_t0 > 2.5 and self.cooldown("greet", 45):
                        self.log("event: cursor lingers")
                        return self.script("ear-perk", "head-tilt",
                                           self.rng.choice(["paw-wave", "tap-yarn-ball"]))
                else:
                    self.hover_t0 = None

        # ── mouse ──
        def mousePressEvent(self, e):
            if e.button() == Qt.LeftButton:
                self.drag = (e.globalPos(), self.pos(), False)
            e.accept()

        def mouseMoveEvent(self, e):
            if self.drag and e.buttons() & Qt.LeftButton:
                g0, p0, moved = self.drag
                d = e.globalPos() - g0
                if moved or abs(d.x()) + abs(d.y()) > 5:
                    if not moved:
                        self.timer.stop()
                        self.queue, self.fx, self.xf = [], None, None
                        self.state, self.fi, self.rise_from = "idle", 0, 0
                    self.drag = (g0, p0, True)
                    self.move(p0 + d)
                    self.update()

        def mouseReleaseEvent(self, e):
            if e.button() != Qt.LeftButton or not self.drag:
                return
            moved = self.drag[2]
            self.drag = None
            if moved:
                self.fall_v = 0.0
                self.fall()
            else:
                self.react()

        def fall(self):
            fy = self.floor_y()
            self.fall_v += 1.6
            y = self.y() + self.fall_v
            if y >= fy:
                self.move(self.x(), fy)
                self.fall_v = None
                self.log("event: dropped")
                return self.script("ear-perk")
            self.move(self.x(), int(y))
            QTimer.singleShot(16, self.fall)

        def react(self):
            s = self.state
            if self.fx:
                return
            now = time.time()
            self.clicks = [t for t in self.clicks if now - t < 3] + [now]
            if len(self.clicks) >= 3 and s not in PEEKS:
                self.clicks = []
                self.log("event: petting")
                return self.script("knead")
            if s in SLEEPERS or s == "doze-sitting":
                self.queue = []
                return self.enter("yawn", woke=True)
            if s in PEEKS:
                self.queue = [] if s == "tongue-meow" else ["_unduck"]
                return self.enter("tongue-meow")
            self.script(self.rng.choice(["meow", "ear-perk", "head-tilt", "paw-wave"]))

        def contextMenuEvent(self, e):
            m = QMenu(self)
            # Capture only pet state, before this menu itself can affect it.
            stamp = time.monotonic()
            trace = " → ".join(f"{name}（{stamp - start:.1f} 秒前）"
                               for name, start in self.pose_history)
            report = f"瓜瓜动作排查：{trace}；打开菜单时 {self.state} 第 {self.fi + 1} 帧"
            m.addAction(f"当前动作：{self.state} · 第 {self.fi + 1} 帧").setEnabled(False)
            m.addAction("复制最近动作（排查穿模）", lambda: app.clipboard().setText(report))
            m.addSeparator()
            m.addAction("走过去闻闻", self.preview_walk_sniff)
            m.addAction("走几步坐下", lambda: self.preview_walk_to("idle"))
            m.addAction("回窝睡觉", self.go_home)
            m.addAction("喵一声", lambda: self.script("meow"))
            m.addAction("出来偷看", lambda: self.enter("_duck"))
            m.addAction("睡觉", lambda: self.script("yawn", "doze-sitting", self.rng.choice(SLEEP_POSES[:6])))
            m.addAction("叫醒", lambda: (setattr(self, "queue", []), self.enter("yawn", woke=True)))
            sz = m.addMenu("大小")
            for label, k in (("极小", 1), ("小", 1.25), ("较小", 1.5), ("中", 1.75), ("较大", 2), ("大", 2.5), ("特大", 3)):
                sz.addAction(label, lambda k=k: self.set_scale(k))
            q = m.addMenu("画质")
            q.addAction("平滑（高清）", lambda: self.set_smooth(True))
            q.addAction("像素（复古）", lambda: self.set_smooth(False))
            sub = m.addMenu("选动作")
            groups = {"日常": ["idle", "walk", "meow", "stretch", "knead", "tail-swish",
                              "pounce", "belly-roll", "trot", "sniff", "yawn", "head-tilt",
                              "ear-perk", "paw-wave", "tap-yarn-ball"],
                      "睡姿": ["doze-sitting"] + SLEEP_POSES,
                      "怪动作": ["butt-up-peek", "crossed-paws", "melting-in-a-box",
                               "penguin-sit", "upside-down-peek"]}
            for g, names in groups.items():
                gm = sub.addMenu(g)
                for n in names:
                    gm.addAction(n, lambda n=n: self.script(n))
            m.addSeparator()
            m.addAction("退出", app.quit)
            m.exec_(e.globalPos())

        def set_smooth(self, on):
            cfg["smooth"] = on
            save_cfg()
            self.update()

        def set_scale(self, k):
            cfg["sc"] = k
            save_cfg()                       # remembered next launch
            self.resize_to_scale()
            self.move(self.x(), self.floor_y())
            self.update()

    pet = Pet()
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    keep = QTimer()
    keep.start(500)
    keep.timeout.connect(lambda: None)
    if args.then:
        def go():
            pet.enter(args.then)
            gd = os.environ.get("GP_GRAB_DIR")      # debug: dump the window every 40 ms
            for i in range(12 if gd else 0):
                QTimer.singleShot(40 * i, lambda i=i: print(pet.grab().save(f"{gd}/g{i:02d}.png"), flush=True))
        QTimer.singleShot(2000, go)
    if args.quit_after:
        QTimer.singleShot(int(args.quit_after * 1000), app.quit)
    sys.exit(app.exec_())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", type=int)
    ap.add_argument("--action", help="play an action, walk-sniff, walk-sit, or home-sleep")
    ap.add_argument("--log", action="store_true")
    ap.add_argument("--scale", type=float, help="pixel scale; default: last menu choice, else 1.75")
    ap.add_argument("--quit-after", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--then", help="debug: after 2 s switch to this action")
    args = ap.parse_args()
    if args.simulate:
        return simulate(args.simulate, args.seed)
    run_gui(args)


if __name__ == "__main__":
    main()

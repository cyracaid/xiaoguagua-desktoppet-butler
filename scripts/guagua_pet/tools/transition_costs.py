"""Pairwise pose distance between end frame of action A and start frame of action B.
cost = 1 - IoU of silhouettes aligned bottom-centre. Writes assets/transition_costs.json."""
import json, os
import numpy as np
from PIL import Image
A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
SH = {"smooth": ("round-pixel-cat/smooth-actions/round-cat-sprites-10.png", "round-pixel-cat/smooth-actions/sprite-layout.json"),
      "extra": ("round-pixel-cat/extra-actions/round-cat-sprites-extra.png", "round-pixel-cat/extra-actions/sprite-layout.json"),
      "quirky": ("round-pixel-cat/quirky-actions/round-cat-sprites-quirky.png", "round-pixel-cat/quirky-actions/sprite-layout.json"),
      "guagua": ("guagua-sprites.png", "guagua-layout.json")}
ends = {}
for k, (png, lay) in SH.items():
    im = np.array(Image.open(os.path.join(A, png)).convert("RGBA"))[..., 3] > 127
    for n, a in json.load(open(os.path.join(A, lay)))["animations"].items():
        r, c = a["row"], a["frameCount"]
        ends[n] = [im[r*66:(r+1)*66, i*66:(i+1)*66] for i in (0, c-1)]
def norm(m):
    ys, xs = np.where(m)
    out = np.zeros((66, 66), bool)
    if not len(ys): return out
    sub = m[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = sub.shape
    x0 = 33 - w//2
    out[66-h-2:64, max(0, x0):x0+w][:, :] = sub[:, :min(w, 66-max(0, x0))] if h <= 64 else out[66-h-2:64, max(0, x0):x0+w]
    return out
def place(m):
    ys, xs = np.where(m); out = np.zeros((66, 66), bool)
    if not len(ys): return out
    sub = m[ys.min():ys.max()+1, xs.min():xs.max()+1]; h, w = sub.shape
    x0 = 33 - w//2; y0 = 64 - h
    out[max(0, y0):64, max(0, x0):min(66, x0+w)] = sub[max(0, -y0):, max(0, -x0):66-x0 if x0 >= 0 else w][:64-max(0, y0), :min(66, x0+w)-max(0, x0)]
    return out
P = {n: (place(e[0]), place(e[1])) for n, e in ends.items()}
cost = {}
for a in P:
    cost[a] = {}
    for b in P:
        u = (P[a][1] | P[b][0]).sum(); i = (P[a][1] & P[b][0]).sum()
        cost[a][b] = round(1 - i / max(u, 1), 3)
json.dump(cost, open(os.path.join(A, "transition_costs.json"), "w"))
for a in ["idle", "groom", "walk", "doze-sitting", "sleep-loaf", "stargaze", "peek-in", "stretch", "pounce"]:
    print(a, "->", {b: cost[a][b] for b in ["idle", "walk", "groom", "sleep", "doze-sitting", "stretch", "peek-in", "yawn"]})

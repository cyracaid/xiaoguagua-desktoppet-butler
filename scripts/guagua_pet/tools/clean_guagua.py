"""Remove floating specks / whisker fragments from the video-derived sprites:
keep the largest blob per frame, open away 1px protrusions, fill pinholes."""
import json, os
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
im = np.array(Image.open(os.path.join(A, "guagua-sprites.png")).convert("RGBA"))
lay = json.load(open(os.path.join(A, "guagua-layout.json")))["animations"]
removed = 0
for n, a in lay.items():
    r = a["row"]
    for i in range(a["frameCount"]):
        t = im[r*66:(r+1)*66, i*66:(i+1)*66]
        m = t[..., 3] > 127
        o = ndi.binary_opening(m, structure=np.ones((3, 3)))
        o = ndi.binary_dilation(o, iterations=1) & m          # restore edge pixels of kept parts
        lab, k = ndi.label(o)
        if k > 1:
            sz = ndi.sum(o, lab, range(1, k + 1)); o = lab == (1 + int(np.argmax(sz)))
        o = ndi.binary_fill_holes(o)
        removed += int(m.sum() - (m & o).sum())
        t[..., 3] = np.where(o, 255, 0)
        t[~o, :3] = 0
Image.fromarray(im).save(os.path.join(A, "guagua-sprites.png"))
print("removed px:", removed)

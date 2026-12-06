"""Boundary-anchored polygon masks used for synthetic seal damage."""
import random
import cv2
import numpy as np

def generate_boundary_mask(height=256, width=256, rng=None):
    """Return a uint8 mask (1=missing region, 0=visible region).

    One of four corners or four image sides is selected as the anchor.
    Four vertices define a polygon extending inward from that boundary.
    One to three erosion/dilation operations perturb the polygon boundary.
    """
    r = rng if rng is not None else random
    h, w = int(height), int(width)
    mask = np.zeros((h, w), dtype=np.uint8)
    anchor = r.choice(["top_left", "top_right", "bottom_left", "bottom_right",
                       "left", "right", "top", "bottom"])
    if anchor == "top_left":
        pts = [[0,0],[r.randint(40,100),0],[r.randint(80,160),r.randint(40,100)],[0,r.randint(80,160)]]
    elif anchor == "top_right":
        pts = [[w,0],[w-r.randint(40,100),0],[w-r.randint(80,160),r.randint(40,100)],[w,r.randint(80,160)]]
    elif anchor == "bottom_left":
        pts = [[0,h],[r.randint(40,100),h],[r.randint(80,160),h-r.randint(40,100)],[0,h-r.randint(80,160)]]
    elif anchor == "bottom_right":
        pts = [[w,h],[w-r.randint(40,100),h],[w-r.randint(80,160),h-r.randint(40,100)],[w,h-r.randint(80,160)]]
    elif anchor == "left":
        pts = [[0,0],[r.randint(40,80),r.randint(0,60)],[r.randint(60,100),r.randint(100,180)],[0,h]]
    elif anchor == "right":
        pts = [[w,0],[w-r.randint(40,80),r.randint(0,60)],[w-r.randint(60,100),r.randint(100,180)],[w,h]]
    elif anchor == "top":
        pts = [[0,0],[r.randint(60,100),r.randint(20,60)],[w-r.randint(60,100),r.randint(20,60)],[w,0]]
    else:
        pts = [[0,h],[r.randint(60,100),h-r.randint(20,60)],[w-r.randint(60,100),h-r.randint(20,60)],[w,h]]
    cv2.fillPoly(mask, [np.asarray(pts, dtype=np.int32)], 1)
    for _ in range(r.randint(1,3)):
        k = r.choice([3,5])
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (k,k))
        if r.random() > 0.5:
            mask = cv2.erode(mask, kernel, iterations=1)
        else:
            mask = cv2.dilate(mask, kernel, iterations=1)
    return mask

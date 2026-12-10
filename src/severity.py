# Frame-level severity index. See README for the reasoning behind the numbers.
#
# The road region is cut into a grid. Each cell gets the weight of the worst
# damage class whose box covers it (cracks 1, alligator 2, pothole 3, nothing 0).
# SI_frame = 100 * mean(cell weight) / 3, so a frame whose whole road region is
# pothole scores 100. If boxes never overlap this is the same as
# 100 * sum_c(w_c * A_c) / 3 with A_c the covered fraction for class c.

import numpy as np

CLASS_NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
WEIGHTS = np.array([1.0, 1.0, 2.0, 3.0])

# Only the bottom part of the frame counts as road. 0.45 works for a windscreen
# mounted cam with the bonnet just out of view; change per camera if needed.
ROAD_TOP = 0.45
GRID = (36, 64)  # rows, cols. Coarse grid so overlapping boxes aren't double counted


def frame_severity(boxes_xyxy, classes, img_w, img_h, road_top=ROAD_TOP):
    rows, cols = GRID
    y0 = road_top * img_h
    road_h = img_h - y0
    cover = np.zeros((len(CLASS_NAMES), rows, cols), dtype=bool)
    for (x1, y1, x2, y2), c in zip(boxes_xyxy, classes):
        y1, y2 = max(y1, y0), max(y2, y0)
        if y2 <= y1:
            continue
        r1 = int(np.floor((y1 - y0) / road_h * rows))
        r2 = int(np.ceil((y2 - y0) / road_h * rows))
        c1 = int(np.floor(x1 / img_w * cols))
        c2 = int(np.ceil(x2 / img_w * cols))
        cover[int(c), max(r1, 0):min(r2, rows), max(c1, 0):min(c2, cols)] = True

    # a cell can only belong to one class, the worst one, otherwise a pothole
    # sitting inside an alligator crack box gets counted twice
    worst = np.zeros((rows, cols), dtype=float)
    for c in range(len(CLASS_NAMES)):
        worst = np.where(cover[c], np.maximum(worst, WEIGHTS[c]), worst)
    area = {name: float(cover[i].mean()) for i, name in enumerate(CLASS_NAMES)}
    si = 100.0 * worst.mean() / WEIGHTS.max()
    return si, area


# Provisional bands. Not calibrated against any field condition survey yet,
# they only exist so the dashboard has something to colour by.
BANDS = [(2.0, "good"), (5.0, "fair"), (10.0, "poor"), (float("inf"), "very_poor")]


def condition(si):
    if si is None or np.isnan(si):
        return ""
    for limit, label in BANDS:
        if si < limit:
            return label

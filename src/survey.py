# Video in, per-segment CSVs out.
#
#   python src/survey.py --video data/video/drive.mp4 --weights runs/rdd_yolo26n/weights/best.pt
#
# Outputs go to outputs/<video name>/:
#   detections.csv      one row per box per processed frame
#   frames.csv          one row per processed frame (time, chainage, severity)
#   segments_100m.csv   per 100 m
#   segments_1km.csv    per 1 km
#   annotated.mp4       boxes drawn on the processed frames (--save-video)
#   worst_frames/       the highest-severity frames as jpgs

import argparse
import json
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import ultralytics
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace

from gps import load_track
from severity import CLASS_NAMES, condition, frame_severity


def readable_video(path):
    # OpenCV's bundled ffmpeg gives up on Ogg/Theora after ~10 frames (no error,
    # grab() just returns False). The system ffmpeg decodes it fine, so convert once.
    if path.suffix.lower() not in (".ogg", ".ogv"):
        return path
    mp4 = path.with_suffix(".mp4")
    if not mp4.exists():
        if shutil.which("ffmpeg") is None:
            raise SystemExit(f"{path.name}: OpenCV can't read Ogg/Theora properly and ffmpeg isn't installed")
        print(f"converting {path.name} -> {mp4.name}")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-c:v", "libx264", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-an", str(mp4)], check=True)
    return mp4


def write_tracker_cfg(conf, out_dir):
    # Ultralytics' default ByteTrack only starts a new track for boxes >= 0.25.
    # My survey threshold is picked from the F1 curve (0.206 for the current
    # weights), so everything between the two would be counted as a box but could
    # never become a tracked defect. Line the tracker up with the threshold.
    default = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml"
    lines = []
    for line in default.read_text().splitlines():
        for key in ("track_high_thresh", "new_track_thresh"):
            if line.startswith(key + ":"):
                line = f"{key}: {conf}"
        lines.append(line)
    cfg = out_dir / "bytetrack_used.yaml"
    cfg.write_text("\n".join(lines) + "\n")
    return cfg


def run_detection(args, track, out_dir):
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, round(fps / args.sample_fps))
    first = int(round(args.start_s * fps))
    last = n_frames - 1 if args.end_s is None else min(n_frames - 1, int(round(args.end_s * fps)))
    print(f"{args.video}: {n_frames} frames at {fps:.2f} fps, {w}x{h}, "
          f"processing frames {first}-{last}, every {stride}")

    model = YOLO(args.weights)
    tracker = BYTETracker(IterableSimpleNamespace(**YAML.load(write_tracker_cfg(args.conf, out_dir))))
    writer = None
    if args.save_video:
        scale = min(1.0, 960 / w)
        vw, vh = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
        writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (vw, vh))

    det_rows, frame_rows = [], []
    worst = []  # (si, frame_idx, image) kept small
    # Reading frames myself rather than model.track(source=video) so the frame
    # index (and so the time) is exact, and so I can skip intros and credits.
    # Seeking in .ogg/.webm isn't reliable, so just read and throw frames away.
    frame_idx = -1
    n_done = 0
    while True:
        ok = cap.grab()
        frame_idx += 1
        if not ok or frame_idx > last:
            break
        if frame_idx < first or (frame_idx - first) % stride:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        t = frame_idx / fps
        r = model.predict(frame, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        boxes = r.boxes.cpu().numpy()
        xyxy = boxes.xyxy if len(boxes) else np.zeros((0, 4))
        cls = boxes.cls.astype(int) if len(boxes) else np.zeros(0, int)
        conf = boxes.conf if len(boxes) else np.zeros(0)

        # Every box counts for severity. The tracker only hands out ids so that
        # one physical defect can be counted once. Not using model.track() here:
        # it returns only boxes the tracker has activated (and falls back to the
        # raw ones when it has none), so frames ended up using different inputs.
        ids = np.full(len(boxes), -1)
        for row in tracker.update(boxes):
            ids[int(row[-1])] = int(row[4])

        si, area = frame_severity(xyxy, cls, w, h, road_top=args.road_top)
        frame_rows.append({"frame": frame_idx, "time_s": round(t, 3), "severity": si,
                           **{f"area_{k}": v for k, v in area.items()}})
        for b, c, p, tid in zip(xyxy, cls, conf, ids):
            det_rows.append({"frame": frame_idx, "time_s": round(t, 3), "track_id": int(tid),
                             "class": CLASS_NAMES[c], "conf": round(float(p), 3),
                             "x1": round(b[0], 1), "y1": round(b[1], 1), "x2": round(b[2], 1), "y2": round(b[3], 1),
                             "box_area_px": float((b[2] - b[0]) * (b[3] - b[1]))})

        if writer is not None or si > 0:
            img = r.plot(line_width=2, font_size=12)
            cv2.line(img, (0, int(args.road_top * h)), (w, int(args.road_top * h)), (255, 255, 0), 1)
            cv2.putText(img, f"t={t:6.1f}s  SI={si:5.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            if writer is not None:
                writer.write(cv2.resize(img, (vw, vh)))
            if si > 0:
                worst.append((si, frame_idx, img))
                worst.sort(key=lambda x: -x[0])
                del worst[args.n_worst:]
        n_done += 1
        if n_done % 200 == 0:
            print(f"  frame {frame_idx}/{last}")

    cap.release()
    if writer is not None:
        writer.release()
    wdir = out_dir / "worst_frames"
    wdir.mkdir(exist_ok=True)
    for si, fi, img in worst:
        cv2.imwrite(str(wdir / f"frame{fi:07d}_si{si:.1f}.jpg"), img)

    frames = pd.DataFrame(frame_rows)
    dets = pd.DataFrame(det_rows, columns=["frame", "time_s", "track_id", "class", "conf",
                                           "x1", "y1", "x2", "y2", "box_area_px"])
    frames["chainage_m"] = track.chainage_at(frames["time_s"])
    frames["lat"], frames["lon"] = track.latlon_at_time(frames["time_s"])
    if len(dets):
        dets = dets.merge(frames[["frame", "chainage_m", "lat", "lon"]], on="frame", how="left")
    else:
        # keep the same columns so nothing downstream trips on an empty file
        dets = dets.assign(chainage_m=[], lat=[], lon=[])
    return frames, dets


def unique_defects(dets, min_hits):
    # One physical defect shows up in many frames. Count each ByteTrack id once,
    # class by majority vote, located where its box was biggest (closest to the car).
    cols = ["track_id", "class", "time_s", "chainage_m", "hits"]
    if dets.empty:
        return pd.DataFrame(columns=cols)
    tracked = dets[dets["track_id"] >= 0]
    rows = []
    for tid, g in tracked.groupby("track_id"):
        if len(g) < min_hits:
            continue
        cls = Counter(g["class"]).most_common(1)[0][0]
        nearest = g.loc[g["box_area_px"].idxmax()]
        rows.append({"track_id": tid, "class": cls, "time_s": nearest["time_s"],
                     "chainage_m": nearest["chainage_m"], "hits": len(g)})
    return pd.DataFrame(rows, columns=cols)


def segment_table(frames, defects, size, by, track):
    # by = "distance" (size in metres, needs GPS or an assumed speed) or
    # "time" (size in seconds of video, for footage with no location at all).
    # Same columns either way so the dashboard only has to handle one format.
    key = "chainage_m" if by == "distance" else "time_s"
    end = frames[key].max()
    # ids stay tied to absolute chainage/time (id 3 at 100 m = 300-400 m), but
    # start at the first surveyed one so a trimmed intro doesn't leave empty rows
    id0 = int(np.floor(frames[key].min() / size))
    n = int(np.floor(end / size)) + 1 - id0
    seg = pd.DataFrame({"segment_id": np.arange(id0, id0 + n)})
    seg["segment_by"] = by
    seg["segment_size"] = size

    fseg = np.floor(frames[key] / size).astype(int)
    by_seg = frames.groupby(fseg)
    seg["start_s"] = by_seg["time_s"].min().reindex(seg["segment_id"]).values
    seg["end_s"] = by_seg["time_s"].max().reindex(seg["segment_id"]).values
    if by == "distance":
        seg["start_m"] = seg["segment_id"] * size
        seg["end_m"] = np.minimum(seg["start_m"] + size, end).round(1)
        seg["start_lat"], seg["start_lon"] = track.latlon_at_chainage(seg["start_m"])
        seg["end_lat"], seg["end_lon"] = track.latlon_at_chainage(seg["end_m"])
    else:
        for c in ("start_m", "end_m", "start_lat", "start_lon", "end_lat", "end_lon"):
            seg[c] = np.nan

    sev = by_seg["severity"]
    seg["frames"] = sev.size().reindex(seg["segment_id"]).fillna(0).astype(int).values
    seg["severity_mean"] = sev.mean().reindex(seg["segment_id"]).round(3).values
    seg["severity_p90"] = sev.quantile(0.9).reindex(seg["segment_id"]).round(3).values

    counts = defaultdict(lambda: np.zeros(n, int))
    if not defects.empty:
        dseg = np.floor(defects[key] / size).astype(int).clip(id0, id0 + n - 1)
        for s, c in zip(dseg, defects["class"]):
            counts[c][s - id0] += 1
    for c in CLASS_NAMES:
        seg[f"n_{c}"] = counts[c]
    seg["n_total"] = seg[[f"n_{c}" for c in CLASS_NAMES]].sum(axis=1)
    if by == "distance":
        seg["defects_per_km"] = (seg["n_total"] / (seg["end_m"] - seg["start_m"]).clip(lower=1) * 1000).round(1)
    else:
        seg["defects_per_km"] = np.nan
    seg["condition"] = [condition(v) for v in seg["severity_mean"]]
    seg["location_source"] = track.source
    return seg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--weights", default="runs/rdd_yolo26n/weights/best.pt")
    ap.add_argument("--gpx")
    ap.add_argument("--nmea")
    ap.add_argument("--track-csv", help="csv with time_s,lat,lon (time_s = seconds from video start)")
    ap.add_argument("--assume-speed-kmh", type=float,
                    help="only used when no GPS is found; chainage = speed * time")
    ap.add_argument("--no-gps", action="store_true",
                    help="footage has no location: segment by video time (10 s and 60 s) instead of distance")
    ap.add_argument("--gps-offset-s", type=float, default=0.0,
                    help="added to video time before looking up the GPS track")
    ap.add_argument("--start-s", type=float, default=0.0, help="skip intros, parking etc.")
    ap.add_argument("--end-s", type=float, default=None)
    ap.add_argument("--sample-fps", type=float, default=10.0)
    ap.add_argument("--conf", type=float, default=None,
                    help="default: survey_conf from notes/eval_test.json (best F1 on val), else 0.25")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--road-top", type=float, default=0.45)
    ap.add_argument("--min-hits", type=int, default=2)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--n-worst", type=int, default=12)
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args()

    if args.conf is None:
        eval_file = Path(__file__).resolve().parent.parent / "notes" / "eval_test.json"
        args.conf = json.loads(eval_file.read_text())["survey_conf"] if eval_file.exists() else 0.25
    print("confidence threshold:", args.conf)
    args.video = readable_video(args.video)

    track = load_track(args.video, gpx=args.gpx, nmea=args.nmea, csv=args.track_csv,
                       assumed_speed_kmh=args.assume_speed_kmh, time_offset_s=args.gps_offset_s,
                       allow_no_distance=args.no_gps)
    print("chainage from:", track.source)
    out_dir = args.out / args.video.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    frames, dets = run_detection(args, track, out_dir)
    if frames.empty:
        raise SystemExit("no frames were read, check --start-s/--end-s and that OpenCV can decode the file")
    defects = unique_defects(dets, args.min_hits)
    frames.to_csv(out_dir / "frames.csv", index=False)
    dets.to_csv(out_dir / "detections.csv", index=False)
    defects.to_csv(out_dir / "defects.csv", index=False)
    if track.has_distance:
        plan = [(100, "distance", "segments_100m.csv"), (1000, "distance", "segments_1km.csv")]
    else:
        plan = [(10, "time", "segments_10s.csv"), (60, "time", "segments_60s.csv")]
    for size, by, name in plan:
        segment_table(frames, defects, size, by, track).to_csv(out_dir / name, index=False)

    surveyed = f"{frames['chainage_m'].max():.0f} m" if track.has_distance else f"{frames['time_s'].max():.0f} s (no distance)"
    print(f"{len(frames)} frames, {len(dets)} boxes, {len(defects)} tracked defects, {surveyed} -> {out_dir}")


if __name__ == "__main__":
    main()

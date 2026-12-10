# Getting a GPS track out of the dashcam footage (or a sidecar file) and turning
# video time into chainage.
#
# Dashcams store GPS in lots of different ways (Novatek "freeGPS" boxes on Viofo
# and friends, GoPro GPMF, BlackVue's embedded NMEA, separate .gpx/.nmea files).
# exiftool -ee already knows most of the in-file ones, so I just shell out to it
# instead of writing parsers per brand.

import json
import math
import shutil
import subprocess
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import numpy as np


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371008.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def _parse_time(s):
    s = str(s).strip().replace("Z", "+00:00")
    for fmt in ("%Y:%m:%d %H:%M:%S.%f%z", "%Y:%m:%d %H:%M:%S%z", "%Y:%m:%d %H:%M:%S.%f", "%Y:%m:%d %H:%M:%S"):
        try:
            t = datetime.strptime(s, fmt)
            if t.tzinfo is None:
                t = t.replace(tzinfo=timezone.utc)
            return t.timestamp()
        except ValueError:
            pass
    return datetime.fromisoformat(s).timestamp()


def from_exiftool(video_path):
    exe = shutil.which("exiftool")
    if exe is None:
        return None
    out = subprocess.run(
        [exe, "-ee3", "-n", "-G3", "-j", "-api", "LargeFileSupport=1",
         "-GPSLatitude", "-GPSLongitude", "-GPSDateTime", "-SampleTime", str(video_path)],
        capture_output=True, text=True,
    )
    if out.returncode != 0 or not out.stdout.strip():
        return None
    tags = json.loads(out.stdout)[0]
    docs = {}
    for key, val in tags.items():
        if ":" not in key or not key.startswith("Doc"):
            continue
        doc, name = key.split(":", 1)
        docs.setdefault(doc, {})[name] = val
    rows = []
    for d in docs.values():
        if "GPSLatitude" in d and "GPSLongitude" in d:
            rows.append(d)
    if len(rows) < 2:
        return None

    if all("SampleTime" in r for r in rows):
        t = [float(r["SampleTime"]) for r in rows]
    elif all("GPSDateTime" in r for r in rows):
        abs_t = [_parse_time(r["GPSDateTime"]) for r in rows]
        t = [x - abs_t[0] for x in abs_t]
    else:
        # no timing at all, most of these log at 1 Hz
        t = list(range(len(rows)))
    return _clean(np.array(t), np.array([float(r["GPSLatitude"]) for r in rows]),
                  np.array([float(r["GPSLongitude"]) for r in rows]))


def from_gpx(path, video_start=None):
    ns = {"g": "http://www.topografix.com/GPX/1/1"}
    root = ET.parse(path).getroot()
    pts = root.findall(".//g:trkpt", ns) or root.findall(".//{http://www.topografix.com/GPX/1/0}trkpt")
    lat = np.array([float(p.get("lat")) for p in pts])
    lon = np.array([float(p.get("lon")) for p in pts])
    times = []
    for p in pts:
        te = p.find("g:time", ns)
        if te is None:
            te = p.find("{http://www.topografix.com/GPX/1/0}time")
        times.append(datetime.fromisoformat(te.text.replace("Z", "+00:00")).timestamp())
    t0 = video_start if video_start is not None else times[0]
    return _clean(np.array(times) - t0, lat, lon)


def _nmea_deg(v, hemi):
    v = float(v)
    deg = int(v // 100)
    d = deg + (v - deg * 100) / 60
    return -d if hemi in ("S", "W") else d


def from_nmea(path):
    t, lat, lon = [], [], []
    day0 = None
    for line in open(path, errors="ignore"):
        parts = line.strip().split("*")[0].split(",")
        if not parts[0].endswith("RMC") or len(parts) < 10 or parts[2] != "A":
            continue
        hhmmss, date = parts[1], parts[9]
        dt = datetime.strptime(date + hhmmss.split(".")[0], "%d%m%y%H%M%S").replace(tzinfo=timezone.utc)
        secs = dt.timestamp() + (float("0." + hhmmss.split(".")[1]) if "." in hhmmss else 0)
        day0 = secs if day0 is None else day0
        t.append(secs - day0)
        lat.append(_nmea_deg(parts[3], parts[4]))
        lon.append(_nmea_deg(parts[5], parts[6]))
    if len(t) < 2:
        return None
    return _clean(np.array(t), np.array(lat), np.array(lon))


def from_csv(path):
    import pandas as pd
    df = pd.read_csv(path)
    return _clean(df["time_s"].to_numpy(float), df["lat"].to_numpy(float), df["lon"].to_numpy(float))


def _clean(t, lat, lon):
    order = np.argsort(t, kind="stable")
    t, lat, lon = t[order], lat[order], lon[order]
    keep = (lat != 0) & (lon != 0) & np.isfinite(lat) & np.isfinite(lon)
    t, lat, lon = t[keep], lat[keep], lon[keep]
    _, first = np.unique(t, return_index=True)
    t, lat, lon = t[first], lat[first], lon[first]

    step = np.r_[0, haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])]
    dt = np.r_[1, np.diff(t)]
    speed = step / np.maximum(dt, 1e-6)
    # GPS wanders a few metres while parked at a junction. Steps slower than
    # ~1 m/s don't add chainage, and anything faster than 60 m/s is a glitch.
    step[(speed < 1.0) | (speed > 60.0)] = 0.0
    return {"t": t, "lat": lat, "lon": lon, "chainage": np.cumsum(step)}


class Track:
    # Three cases: a real GPS track, an assumed constant speed, or nothing at
    # all (then chainage is NaN and survey.py falls back to time segments).
    def __init__(self, track=None, assumed_speed_kmh=None, time_offset_s=0.0):
        self.track = track
        self.speed = None if assumed_speed_kmh is None else assumed_speed_kmh / 3.6
        self.offset = time_offset_s
        if track is not None:
            self.source = "gps"
        elif self.speed is not None:
            self.source = f"assumed_{assumed_speed_kmh:g}kmh"
        else:
            self.source = "none"

    @property
    def has_distance(self):
        return self.source != "none"

    def chainage_at(self, video_t):
        video_t = np.asarray(video_t, float) + self.offset
        if self.track is None:
            if self.speed is None:
                return np.full(np.shape(video_t), np.nan)
            return video_t * self.speed
        return np.interp(video_t, self.track["t"], self.track["chainage"])

    def latlon_at_chainage(self, ch):
        if self.track is None:
            n = np.size(ch)
            return np.full(n, np.nan), np.full(n, np.nan)
        # chainage is flat while stopped, np.interp still behaves because xp is non-decreasing
        return (np.interp(ch, self.track["chainage"], self.track["lat"]),
                np.interp(ch, self.track["chainage"], self.track["lon"]))

    def latlon_at_time(self, video_t):
        if self.track is None:
            n = np.size(video_t)
            return np.full(n, np.nan), np.full(n, np.nan)
        video_t = np.asarray(video_t, float) + self.offset
        return np.interp(video_t, self.track["t"], self.track["lat"]), np.interp(video_t, self.track["t"], self.track["lon"])


def load_track(video_path, gpx=None, nmea=None, csv=None, assumed_speed_kmh=None, time_offset_s=0.0,
               allow_no_distance=False):
    track = None
    if gpx:
        track = from_gpx(gpx)
    elif nmea:
        track = from_nmea(nmea)
    elif csv:
        track = from_csv(csv)
    else:
        track = from_exiftool(video_path)

    if track is not None and track["chainage"][-1] > 0:
        return Track(track, time_offset_s=time_offset_s)
    if assumed_speed_kmh:
        return Track(None, assumed_speed_kmh=assumed_speed_kmh)
    if allow_no_distance:
        return Track(None)
    hint = "" if shutil.which("exiftool") else " (exiftool isn't installed, so embedded GPS can't be read: brew install exiftool)"
    raise SystemExit(f"No usable GPS found for {video_path}{hint}. Pass --gpx/--nmea/--track-csv, "
                     "or --assume-speed-kmh if you accept a constant-speed chainage, "
                     "or --no-gps to report by video time only.")

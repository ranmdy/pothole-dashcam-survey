# Quick sanity checks for the bits that don't need a trained model.
#   .venv/bin/python -m pytest tests -q

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gps import Track, _clean, from_csv, from_gpx, from_nmea, haversine_m  # noqa: E402
from severity import condition, frame_severity  # noqa: E402
from survey import segment_table, unique_defects  # noqa: E402


def test_haversine_one_degree_lat():
    # 1 degree of latitude is about 111.2 km
    assert abs(haversine_m(6.0, 3.0, 7.0, 3.0) - 111_195) < 50


def test_parked_gps_jitter_adds_no_chainage():
    t = np.arange(10.0)
    lat = 6.5 + np.random.default_rng(0).normal(0, 2e-6, 10)  # ~0.2 m wobble
    lon = np.full(10, 3.4)
    tr = _clean(t, lat, lon)
    assert tr["chainage"][-1] == 0


def test_nmea_rmc(tmp_path):
    f = tmp_path / "log.nmea"
    # two fixes 1 s apart, ~11 m apart in latitude, Lagos-ish position
    f.write_text(
        "$GPRMC,120000.00,A,0631.2000,N,00323.4000,E,0.0,0.0,091226,,,A*00\n"
        "$GPRMC,120001.00,A,0631.2060,N,00323.4000,E,0.0,0.0,091226,,,A*00\n"
    )
    tr = from_nmea(f)
    assert abs(tr["lat"][0] - 6.52) < 1e-9
    assert abs(tr["lon"][0] - 3.39) < 1e-9
    assert 10 < tr["chainage"][-1] < 12


def test_gpx(tmp_path):
    f = tmp_path / "t.gpx"
    f.write_text(
        '<?xml version="1.0"?><gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>'
        '<trkpt lat="9.0000" lon="7.4900"><time>2026-12-09T10:00:00Z</time></trkpt>'
        '<trkpt lat="9.0009" lon="7.4900"><time>2026-12-09T10:00:10Z</time></trkpt>'
        "</trkseg></trk></gpx>"
    )
    tr = from_gpx(f)
    assert tr["t"][-1] == 10
    assert 99 < tr["chainage"][-1] < 101


def test_track_interp_and_assumed_speed():
    tr = Track({"t": np.array([0.0, 10.0]), "lat": np.array([9.0, 9.0009]),
                "lon": np.array([7.49, 7.49]), "chainage": np.array([0.0, 100.0])})
    assert tr.chainage_at(5.0) == 50.0
    assumed = Track(None, assumed_speed_kmh=36)
    assert assumed.chainage_at(10.0) == 100.0
    none = Track(None)
    assert not none.has_distance and np.isnan(none.chainage_at(1.0))


def test_severity_full_pothole_is_100():
    si, area = frame_severity([[0, 0, 640, 360]], [3], 640, 360, road_top=0.0)
    assert abs(si - 100) < 1e-9
    assert area["pothole"] == 1.0


def test_severity_overlap_counts_worst_class_once():
    # pothole box inside an alligator box covering the whole road
    si_both, _ = frame_severity([[0, 0, 640, 360], [0, 0, 320, 360]], [2, 3], 640, 360, road_top=0.0)
    # half the cells weight 3, half weight 2 -> mean 2.5 -> 2.5/3*100
    assert abs(si_both - 250 / 3) < 1e-6


def test_severity_ignores_sky():
    si, _ = frame_severity([[0, 0, 640, 100]], [3], 640, 360, road_top=0.45)
    assert si == 0


def test_condition_bands():
    assert condition(0.5) == "good"
    assert condition(12) == "very_poor"
    assert condition(float("nan")) == ""


def _fake_frames(track):
    t = np.arange(0, 120, 0.5)
    frames = pd.DataFrame({"frame": (t * 10).astype(int), "time_s": t, "severity": np.where(t < 60, 1.0, 8.0)})
    frames["chainage_m"] = track.chainage_at(frames["time_s"])
    return frames


def test_segments_by_distance():
    track = Track(None, assumed_speed_kmh=36)  # 10 m/s -> 1190 m over the clip
    frames = _fake_frames(track)
    defects = pd.DataFrame({"track_id": [1, 2], "class": ["pothole", "transverse_crack"],
                            "time_s": [5.0, 70.0], "chainage_m": [50.0, 700.0], "hits": [3, 3]})
    seg = segment_table(frames, defects, 100, "distance", track)
    assert len(seg) == 12
    assert seg.loc[0, "n_pothole"] == 1 and seg.loc[7, "n_transverse_crack"] == 1
    assert seg.loc[0, "defects_per_km"] == 10.0
    assert seg.loc[0, "condition"] == "good" and seg.loc[11, "condition"] == "poor"
    km = segment_table(frames, defects, 1000, "distance", track)
    assert km["n_total"].sum() == 2


def test_segments_by_time():
    track = Track(None)
    frames = _fake_frames(track)
    defects = pd.DataFrame({"track_id": [1], "class": ["pothole"], "time_s": [65.0],
                            "chainage_m": [np.nan], "hits": [4]})
    seg = segment_table(frames, defects, 60, "time", track)
    assert list(seg["n_pothole"]) == [0, 1]
    assert seg["start_m"].isna().all() and seg["defects_per_km"].isna().all()
    assert (seg["location_source"] == "none").all()


def test_unique_defects_majority_class_and_min_hits():
    dets = pd.DataFrame({
        "track_id": [7, 7, 7, 9],
        "class": ["pothole", "alligator_crack", "pothole", "pothole"],
        "time_s": [1.0, 1.1, 1.2, 3.0],
        "chainage_m": [10.0, 11.0, 12.0, 30.0],
        "box_area_px": [100.0, 200.0, 900.0, 50.0],
    })
    d = unique_defects(dets, min_hits=2)
    assert len(d) == 1
    assert d.iloc[0]["class"] == "pothole" and d.iloc[0]["chainage_m"] == 12.0


def test_segments_start_at_first_surveyed_one():
    track = Track(None)
    t = np.arange(110, 135, 0.5)  # survey trimmed to start at 110 s
    frames = pd.DataFrame({"frame": (t * 25).astype(int), "time_s": t, "severity": 1.0, "chainage_m": np.nan})
    defects = pd.DataFrame({"track_id": [1], "class": ["pothole"], "time_s": [131.0],
                            "chainage_m": [np.nan], "hits": [2]})
    seg = segment_table(frames, defects, 10, "time", track)
    assert list(seg["segment_id"]) == [11, 12, 13]
    assert list(seg["n_pothole"]) == [0, 0, 1]
    assert seg["frames"].min() > 0


def test_track_csv_and_stop(tmp_path):
    f = tmp_path / "track.csv"
    # 25 m/s north, stopped between t=8 and t=11
    rows = ["time_s,lat,lon"]
    d = 0.0
    for t in range(21):
        rows.append(f"{t},{9.0 + d / 111195.0:.7f},7.49")
        if not (8 <= t < 11):
            d += 25.0
    f.write_text("\n".join(rows))
    tr = Track(from_csv(f))
    assert abs(tr.chainage_at(8.0) - 200) < 1
    assert abs(tr.chainage_at(11.0) - 200) < 1  # the stop adds nothing
    assert abs(tr.chainage_at(12.0) - 225) < 1
    lat, lon = tr.latlon_at_chainage(100.0)
    assert abs(lat - (9.0 + 100 / 111195.0)) < 1e-6 and abs(lon - 7.49) < 1e-9

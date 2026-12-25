# Errors and snags

Running log of everything that broke or looked off while building this. Newest at the bottom.

## 2026-12-09 - uv install hung for 10+ minutes

`uv pip install ultralytics==8.4.231` sat there with nothing installed in the venv. Turned out I had other projects installing packages at the same time and they were all queued on the lock file in the shared uv cache (`~/.cache/uv/.lock`). Not a network problem.

Fix: killed it and reinstalled with a separate cache dir, `UV_CACHE_DIR=<some tmp dir> uv pip install ...`. The first (killed) command then reported `ModuleNotFoundError: No module named 'ultralytics'`, which was just the import check after the aborted install, not a real error.

## 2026-12-09 - RDD2022 is one 13.3 GB zip, and Norway alone is 10.6 GB

The figshare record (https://figshare.com/articles/dataset/21431547) only has a single zip. I have ~35 GB free on this laptop so I didn't want the full thing plus an extracted copy. Reading the zip's central directory over HTTP range requests showed it is just seven country zips stored without compression:

| country zip | size |
|---|---|
| China_Drone | 0.16 GB |
| China_MotorBike | 0.19 GB |
| Czech | 0.26 GB |
| India | 0.53 GB |
| Japan | 1.07 GB |
| Norway | 10.61 GB |
| United_States | 0.44 GB |

Since they're stored (compression type 0) I could pull each country with `curl -r start-end` straight from the figshare URL. Took India, Japan, Czech, United_States and China_MotorBike, about 2.5 GB. Skipped Norway (size) and China_Drone (top-down drone view, nothing like a dashcam).

Gotcha on the way: figshare redirects to a signed R2 URL that expires after 10 s, so the ranged requests have to go through the ndownloader URL every time and follow the redirect, not reuse the signed link. My first try at reading the zip index also crashed with `NotImplementedError` because I wrapped my HTTP reader in `io.BufferedReader`, which needs `readinto()`. Passing the raw reader to `zipfile` directly worked.

## 2026-12-09 - no Nigerian road damage dataset I could verify

Looked for a public, labelled Nigerian (or wider West African) pothole/crack set on Kaggle, Roboflow, Mendeley and in the literature and didn't find one I could confirm. The closest African data is the Stellenbosch pothole set from South Africa (Nienaber, Booysen and Kroon 2015), but it's pothole-only and about 23 GB in the Dataset Ninja mirror, too big for this disk right now. Still open. For now the model is trained on RDD2022 only, and India is the closest match in the mix (similar mix of road quality and phone-on-dashboard camera).

## 2026-12-10 - venv empty again the next morning

The reinstall from last night never finished. The shell that was waiting on it got killed (exit 137) when I closed things down, and the venv still only had `_virtualenv.py` in it. The RDD2022 range downloads had finished fine though, and I checked every zip against the byte ranges (India 526,709,145 B, Japan 1,072,598,857 B, etc.). Reinstalled ultralytics 8.4.231 with the private uv cache and it took a couple of minutes. torch 2.15.0, MPS available.

## 2026-12-10 - RDD2022 has more label codes than the paper's four classes

`prepare_rdd.py` keeps D00/D10/D20/D40 and drops everything else. What got dropped over the five countries:

| code | count | what it is (my reading) |
|---|---|---|
| D44 | 5057 | white line blur |
| D50 | 3581 | manhole cover |
| D43 | 793 | crosswalk blur |
| Repair | 277 | patched area |
| D01 | 179 | longitudinal construction joint |
| D11 | 45 | transverse construction joint |
| D0w0 | 1 | typo for D00, only one so I just dropped it |
| degenerate box | 1 | zero-width box |

D44/D43/D50 are from the older RDD2018/2020 label set and only show up in Japan and India. Mentioning it because if you train with them still in, the class count silently changes. The split came out as 22,265 train / 2,779 val / 2,779 test images, about 7,000 of the train images have no damage at all (kept as background).

## 2026-12-10 - Ultralytics saved my smoke run to ~/runs/detect/runs/

Passing `project="runs"` to `model.train()` didn't put it in the project folder. Ultralytics 8.4 treats a relative project as relative to its own runs dir, so it ended up in `~/runs/detect/runs/smoke`. Fixed by building an absolute path from `__file__` in train.py and evaluate.py, and deleted the stray folder.

Same smoke run also printed `NMS time limit 3.600s exceeded` during validation. That is normal after 1 epoch on 2% of the data: the model fires thousands of low-confidence boxes per image. Not a bug.

## 2026-12-10 - training is much slower than I planned for

Full train set at 640 px on the M5: about 2 s per batch of 16, so ~45-50 min per epoch. Ultralytics also logs "Using 0 dataloader workers" on MPS. The real problem is that four other projects were running heavy Python jobs on the same machine at the same time, so the GPU and CPU were shared. 20 epochs would have been ~15 h. Killed it 8 minutes in and restarted at 10 epochs (around 8 h). Ten epochs is short for RDD (the CRDDC papers train for 100+), so the mAP here should be read as a fine-tune baseline, not a tuned number.

## 2026-12-10 - pandas missing

`ModuleNotFoundError: No module named 'pandas'` when running the tests. Older ultralytics pulled pandas in, 8.4 doesn't. It was already in requirements.txt, it just wasn't installed in the venv. Installed it.

## 2026-12-10 - no open Nigerian dashcam video with GPS

Still open, and it changes how the demo reports.

- Wikimedia Commons: found a few CC-licensed Nigerian road videos. Only one is a real drive (Enugu Expressway to UNN Nsukka, 7 min, 640x360). It's a route guide with a presenter intro, text overlays and jump cuts, and no GPS. The Abuja highway clip is filmed out of a side window, and the two East-West road clips are handheld.
- Commons API started answering `HTTP 429 Too Many Requests` after a handful of search calls (probably shared IP with my other projects). Read the file pages a different way instead of hammering it.
- KartaView (OpenStreetCam) API: no response at all (`HTTP 000`), even though kartaview.org itself loads.
- Mapillary: `Invalid OAuth 2.0 Access Token`. The API needs a token from a developer account, so I decided not to go that way for now.

Since there's no GPS and I don't want to make up a driving speed, the survey script got a `--no-gps` mode that segments by video time (10 s and 60 s) instead of distance. Same CSV columns, the distance ones are just empty.

## 2026-12-10 - first survey run: zero detections, and lap auto-installed

Ran survey.py end to end on the East-West clip with the epoch-1 checkpoint. It worked, but found 0 boxes. The same checkpoint also gave 0 boxes at conf 0.25 on 40 RDD India test images, so it isn't (only) the Nigerian footage. After one epoch YOLO26's class scores are all still low, and a fixed 0.25 cut-off throws everything away. At conf 0.05 it did start firing on the cracked East-West road.

Fix: evaluate.py now picks the confidence threshold where mean F1 over the four classes peaks on the val split, saves it as `survey_conf` in notes/eval_test.json, and survey.py uses that by default. It's chosen on val, not test, so the test mAP stays clean.

Also, the first `model.track()` call made Ultralytics auto-install `lap` (needed by the ByteTrack matcher) mid-run and print "Restart runtime". The run still finished fine. Added `lap` to requirements.txt so it's installed up front.

## 2026-12-10 - OpenCV reads 10 frames of the Ogg video and stops

The trimmed Enugu run crashed with `KeyError: 'time_s'` after processing nothing. The KeyError was just the empty frames table. The cause was that OpenCV's own bundled ffmpeg reports 10,787 frames for the Theora `.ogg` but `grab()` returns False after frame 10, with no error. The system ffmpeg (Homebrew) decodes the whole file with no complaints, and the VP9 `.webm` clips read fine in OpenCV (542/543 and 1839/1839 frames).

Fix: survey.py now converts `.ogg`/`.ogv` input to H.264 mp4 once with the system ffmpeg before reading, and stops with a readable message if no frames come out at all. Side note: the converted file reports 24.5 fps and 10,570 frames instead of 25 fps and 10,787, but the duration matches (431.4 s vs 431.5 s), and all times in the output are frame / fps from the file that was actually read, so they're consistent.

While at it I replaced `model.track(source=video, vid_stride=...)` with my own frame loop so I can trim with `--start-s/--end-s`. The Enugu clip has a presenter intro until ~110 s and credits after ~415 s.

## 2026-12-10 - val mAP didn't match between training and evaluate.py

End of training printed val mAP50 0.570, then evaluate.py gave 0.586 on the same val split with the same best.pt. I thought something had leaked at first. It's just the NMS IoU: Ultralytics validates during training with iou=0.7, and I run evaluate.py with iou=0.6. Kept 0.6 and wrote it down in the README so the two numbers don't confuse anyone.

## 2026-12-10 - results that look wrong (or at least weak) on Nigerian footage

Not a bug, but worth logging because it's the main finding.

- Per-country test mAP50 runs from 0.77 (China motorbike) down to 0.31 (India). India is the country most like Nigerian roads and it's the worst.
- East-West road clip: 3 tracked defects on a road that's visibly broken almost everywhere. What it does find looks right, but it misses most of the cracking, and the 10 s segment table calls it "good" then "fair".
- Enugu clip: the only tracked defect is a false positive (kerb and grass at a bend, ~346.7 s), and the other low-confidence pothole boxes are edge marks.

Still open. The fix is local training data: label a few hundred frames of real Nigerian dashcam footage and fine-tune again. Also worth trying more epochs (val mAP was still rising at epoch 10) and a larger model than nano.

## 2026-12-25 - final pass: three things I found wrong in my own survey code

Re-read the README against what the code and the outputs actually do and found these. All three changed the numbers for the Nigerian clips, so I reran both and rewrote that part of the README.

1. Tracker threshold didn't match the survey threshold. Ultralytics' default ByteTrack only starts a new track for boxes with confidence >= 0.25 (`new_track_thresh`), but the survey threshold chosen from the F1 curve is 0.206. 13 of the 15 Enugu boxes had `track_id` -1 and every one of them was under 0.25. Fix: survey.py writes a tracker config per run with `track_high_thresh` and `new_track_thresh` set to the survey confidence (saved next to the outputs as `bytetrack_used.yaml`).

2. `model.track()` hands back only the boxes the tracker has activated, and raw detections when it has none. So each frame's severity was being computed from a different set of boxes depending on tracker state. That's why the rerun after fix 1 dropped from 15 to 2 boxes on Enugu, which looked wrong and made me read the Ultralytics source (`trackers/track.py`, `on_predict_postprocess_end`). Fix: survey.py now runs plain `model.predict()` on every frame, uses all boxes for severity, and feeds the same boxes to `BYTETracker` only to hand out ids for counting defects. East-West went from 14 to 39 boxes and Enugu from 15 to 53 (same 0.206 threshold).

3. README claims I couldn't back up, corrected: "after the 2022 floods" for the East-West clip (the Commons page gives a 2023 date and no year for the flood), "walking height" for the camera (I don't know that), pothole labels "far down the road" (I measured it: they're small, median 0.6% of the image, but sit at the same height in the frame as other classes), "published results are usually F1" (the repo README doesn't say how the CRDDC results were scored), "Norway is too big for my disk" (it was a judgement call, I had about 30 GB), "byte ranges are in errors.md" (they were in the README commands), and a sentence about Nigerian roads not being regularly surveyed, which I have no source for and have reworded as my impression.

Also could not verify: the volume and pages for the Maeda et al. 2018 journal paper (the DOI redirected somewhere unexpected and the Wiley page returned 403). Cited the arXiv preprint (1801.09454) instead, which I did confirm exists. Added the YOLO26 paper (arXiv:2606.03748), checked on arxiv.org.

Not tested and now stated as such in the README: the exiftool branch of gps.py (exiftool isn't installed here and I have no footage with embedded GPS). The distance mode of survey.py was run once end to end on a synthetic GPX (straight line, 25 m/s, 3 s stop): chainage 0-384 m over 18.4 s, the stop added nothing, 100 m segments landed where expected. That checks the arithmetic, not real GPS data.

Closing out this round. Still open: Nigerian labelled data (the main one), real dashcam footage with GPS, longer training and a larger model, calibrating the severity bands.

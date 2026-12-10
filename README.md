# Pothole and crack survey from dashcam video

This takes a drive recorded on a dashcam (or a phone stuck to the windscreen), finds potholes and road cracks frame by frame with a YOLO26 detector, and rolls the result up into 100 m and 1 km road segments with a simple severity score. The output is a CSV per segment that a road agency, or my results dashboard (project 11), can colour on a map.

Why I built it: most Nigerian roads, including a lot of federal ones, don't get a regular condition survey. Pavement condition is usually judged by eye or by complaint. A cheap camera that's in a lot of cars and buses already is a reasonable way to get a first screening of where the bad kilometres are, before anyone sends a proper survey crew. It isn't a replacement for a PCI survey to ASTM D6433. It's a way to decide where to look first.

## What's in here

```
src/prepare_rdd.py   RDD2022 zips -> YOLO labels, train/val/test split
src/train.py         fine-tune YOLO26 on that split
src/evaluate.py      mAP on the held-out test split -> notes/eval_test.json
src/survey.py        video -> detections, per-frame severity, per-segment CSVs
src/gps.py           GPS track from the video or a sidecar file -> chainage
src/severity.py      the severity index and condition bands
tests/               sanity checks for GPS, severity and segment logic
notes/errors.md      every problem I hit along the way and what I did about it
notes/eval_test.json test-set numbers from the last evaluation
notes/figures/       training curves, test PR curve and confusion matrix, example frames
outputs/             survey results for the sample videos (CSVs and a few frames)
```

Weights, the dataset and the videos are not in the repo (too big). How to get them is below.

## Model

Ultralytics YOLO26, nano size (`yolo26n.pt`, 2.4 M parameters fused), starting from the COCO-pretrained weights and fine-tuned on road damage. I checked that YOLO26 actually exists and installs before building on it: it ships in `ultralytics>=8.4.0`, and I'm on 8.4.231. I went with nano because the end use is a laptop or a cheap edge box going through hours of video. A bigger model would probably score a few points higher.

Training settings worth knowing: 640 px, batch 16, 10 epochs, AdamW chosen automatically by Ultralytics, seed 42. I turned off vertical flips and rotation augmentation because a longitudinal crack rotated 90 degrees becomes a transverse crack, which would teach the model the wrong label. Left-right flips are fine.

10 epochs is short. Papers on RDD2022 typically train for 100 or more. I was limited by running on a laptop GPU (Apple M5, MPS backend) that was busy with other jobs at the same time (see notes/errors.md). Treat the numbers below as a fine-tune baseline.

## Data

### Training: RDD2022

Arya et al. (2024), the multi-national Road Damage Dataset released for the CRDDC 2022 challenge. Downloaded from figshare: https://figshare.com/articles/dataset/21431547. Images are CC BY-SA 4.0 according to the dataset's GitHub (https://github.com/sekilab/RoadDamageDetector).

Four classes are used, the ones defined in the paper:

| RDD code | my class name | |
|---|---|---|
| D00 | longitudinal_crack | along the direction of travel |
| D10 | transverse_crack | across the lane |
| D20 | alligator_crack | interconnected, block-like cracking (fatigue) |
| D40 | pothole | |

Other codes in the xml files (white line blur, manholes, crosswalk blur, construction joints, repairs) are dropped. Counts are in notes/errors.md.

The full archive is a single 13.3 GB zip, and Norway alone is 10.6 GB of it. I only used five countries: India, Japan, Czech, United States and China (motorbike). Norway is too big for my disk, and China_Drone is a top-down drone view, which doesn't look like a dashcam. The country zips are stored uncompressed inside the big zip, so you can pull a single country with an HTTP range request instead of downloading 13 GB. The byte ranges I used are in notes/errors.md.

```bash
mkdir -p data/raw/rdd2022 && cd data/raw/rdd2022
U=https://ndownloader.figshare.com/files/38030910
curl -L -r 609341079-1136050223 $U -o India.zip
curl -L -r 1136050271-2208649127 $U -o Japan.zip
curl -L -r 352223814-609341031 $U -o Czech.zip
curl -L -r 12819836065-13264172022 $U -o United_States.zip
curl -L -r 160193651-352223766 $U -o China_MotorBike.zip
```

The official RDD2022 test folders have no labels (they were for the challenge leaderboard), so I made my own held-out test set out of the labelled training folders. 10% val, 10% test, per image, stratified by country, seed 42:

| split | images | longitudinal | transverse | alligator | pothole |
|---|---|---|---|---|---|
| train | 22,265 | 12,808 | 7,093 | 7,875 | 4,773 |
| val | 2,779 | 1,648 | 868 | 991 | 593 |
| test | 2,779 | 1,564 | 876 | 989 | 631 |

About a third of the images have no damage at all. They stay in as background images.

### Nigerian or African training data

I looked for a public, labelled road damage set from Nigeria or West Africa and couldn't find one I could verify. The nearest is the Stellenbosch pothole dataset from South Africa (Nienaber, Booysen and Kroon 2015), but it's pothole-only and ~23 GB, so I left it out for now. So the model has never seen a Nigerian road in training. That's the biggest limitation of this project, and it's why the Nigerian video results below are qualitative.

### Test video: Nigerian roads from Wikimedia Commons

I don't have my own dashcam footage yet, so the demo runs on freely licensed video from Wikimedia Commons. None of it is proper dashcam footage with GPS. I checked Commons, KartaView and Mapillary (details in notes/errors.md). The clips:

| file in data/video/ | what it is | licence | author |
|---|---|---|---|
| enugu_nsukka_expressway.ogg | 7 min route guide along Enugu Expressway into UNN Nsukka, 640x360. Mostly forward-facing driving, with a presenter intro, overlays and cuts | CC BY-SA 4.0 | Alligator TV |
| eastwest_rivers_damage.webm | 18 s, handheld, severely cracked and broken section of the East-West road, Rivers State, after the 2022 floods | CC BY-SA 4.0 | Ayaosigodfrey |

Source pages:
- https://commons.wikimedia.org/wiki/File:Enugu_Express_Road,_Enugu_State_to_the_University_of_Nigeria,_Nsukka_(UNN).ogg
- https://commons.wikimedia.org/wiki/File:Damagaes_done_to_east_west_road_in_Rivers_state.webm

To download them:

```bash
mkdir -p data/video && cd data/video
curl -L -o enugu_nsukka_expressway.ogg "https://upload.wikimedia.org/wikipedia/commons/7/7b/Enugu_Express_Road%2C_Enugu_State_to_the_University_of_Nigeria%2C_Nsukka_%28UNN%29.ogg"
curl -L -o eastwest_rivers_damage.webm "https://upload.wikimedia.org/wikipedia/commons/a/ae/Damagaes_done_to_east_west_road_in_Rivers_state.webm"
```

Neither has GPS, and I didn't want to make up a driving speed to turn seconds into metres. So these are reported per 10 s and per 60 s of video, not per km. The pipeline does per-km when it has a GPS track (see below).

## Running it

Python 3.12. On a Mac the default device is `mps`; use `--device cpu` or `--device 0` (CUDA) elsewhere.

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
```

```bash
.venv/bin/python src/prepare_rdd.py
```

```bash
.venv/bin/python src/train.py --epochs 10
```

```bash
.venv/bin/python src/evaluate.py --weights runs/rdd_yolo26n/weights/best.pt
```

```bash
.venv/bin/python src/survey.py --video data/video/drive.mp4 --weights runs/rdd_yolo26n/weights/best.pt --save-video
```

The two sample runs in `outputs/` were made with:

```bash
.venv/bin/python src/survey.py --video data/video/enugu_nsukka_expressway.ogg --no-gps --start-s 110 --end-s 415 --save-video
```

```bash
.venv/bin/python src/survey.py --video data/video/eastwest_rivers_damage.webm --no-gps --save-video
```

`.ogg` input gets converted to mp4 with ffmpeg first, because OpenCV can't read Theora properly (see notes/errors.md).

```bash
.venv/bin/python -m pytest tests -q
```

`yolo26n.pt` downloads itself from the Ultralytics release on first use. train.py expects it in `weights/`.

### Where the location comes from

survey.py tries these in order:

1. `--gpx track.gpx`, `--nmea log.nmea`, or `--track-csv track.csv` (columns `time_s,lat,lon`, time in seconds from the start of the video). Use one of these if your camera or phone app logs GPS separately.
2. GPS embedded in the video file, read with `exiftool -ee`. That covers most dashcams that store GPS in the MP4 (Novatek-based ones like Viofo, BlackVue, GoPro and others). Needs `brew install exiftool`.
3. `--assume-speed-kmh 40`: constant-speed chainage. Only if you accept that assumption. It goes into the `location_source` column so nobody mistakes it for GPS.
4. `--no-gps`: no distance at all, segments are by video time.

If none of these is given and no embedded GPS is found, the script stops and tells you, rather than quietly guessing.

GPS chainage is the running sum of the distances between fixes. Steps under 1 m/s are treated as standing still, so a car parked at a junction doesn't build up metres from GPS wander. Steps over 60 m/s are treated as glitches. If the GPS clock and the video clock are out of step, `--gps-offset-s` shifts one against the other.

## Severity index

I wanted something simple, explainable in one sentence, and reproducible. It is loosely in the spirit of PCI (ASTM D6433), where the deduct depends on distress type and how much of the area it covers, but it is not PCI and isn't calibrated against it.

Per frame:

1. Only the bottom 55% of the frame counts as road (`--road-top 0.45`). Above that line it's mostly sky, buildings and the far distance, where boxes are tiny and unreliable. Adjust for your camera mount.
2. That road region is cut into a 36 x 64 grid. Each cell takes the weight of the worst damage class whose box covers it: longitudinal or transverse crack 1, alligator crack 2, pothole 3, nothing 0. Taking only the worst class stops a pothole that sits inside an alligator-cracked patch from being counted twice.
3. `SI_frame = 100 x mean(cell weight) / 3`. 0 is a clean road, 100 would be a road region entirely covered by pothole boxes.

The weights 1/2/3 are my own judgement. Isolated linear cracks are the least urgent, alligator cracking means the pavement is failing structurally, and potholes are the immediate safety and vehicle-damage problem. A road engineer could reasonably pick other numbers. Bounding boxes also overstate the area of thin diagonal cracks, so SI is better used to rank segments against each other than as a physical "percent damaged".

Per segment, `severity_mean` is the average SI over all processed frames in the segment, and `severity_p90` is the 90th percentile (useful when a short bad patch gets diluted by a long good stretch).

The defect counts aren't counted per frame, because one pothole shows up in 10+ frames as you drive towards it. Boxes are tracked across frames with ByteTrack (Zhang et al. 2022). Each track is counted once, with its class by majority vote, and placed where its box was largest, which is roughly when the car was closest to it. Tracks seen in fewer than 2 processed frames are ignored.

The condition bands are provisional and not calibrated against any field survey. They only exist so the dashboard has something to colour by:

| severity_mean | condition |
|---|---|
| < 2 | good |
| 2 to 5 | fair |
| 5 to 10 | poor |
| >= 10 | very_poor |

## Output files

Everything goes to `outputs/<video name>/`.

### segments_100m.csv and segments_1km.csv (or segments_10s.csv and segments_60s.csv with --no-gps)

One row per segment. This is the file the dashboard (project 11) should read. The columns are the same in both modes, the distance ones are just empty when there's no location.

| column | units | meaning |
|---|---|---|
| segment_id | | 0, 1, 2 ... in driving order |
| segment_by | | `distance` or `time` |
| segment_size | m or s | 100 or 1000 (distance), 10 or 60 (time) |
| start_s, end_s | s | first and last processed video time in the segment |
| start_m, end_m | m | chainage from the start of the video. The last segment is usually shorter. Empty in time mode |
| start_lat, start_lon, end_lat, end_lon | deg, WGS84 | position at start_m and end_m. Empty without GPS |
| frames | | processed frames in the segment |
| severity_mean | 0 to 100 | mean frame severity index |
| severity_p90 | 0 to 100 | 90th percentile frame severity |
| n_longitudinal_crack, n_transverse_crack, n_alligator_crack, n_pothole | count | tracked defects placed in this segment |
| n_total | count | sum of the four |
| defects_per_km | 1/km | n_total over segment length. Empty in time mode |
| condition | | good / fair / poor / very_poor, from severity_mean |
| location_source | | `gps`, `assumed_<speed>kmh` or `none` |

### The other files

- `frames.csv`: one row per processed frame. `frame, time_s, severity, area_<class>` (fraction of the road region covered by each class), `chainage_m, lat, lon`.
- `detections.csv`: every box. `frame, time_s, track_id, class, conf, x1, y1, x2, y2` (pixels), `box_area_px, chainage_m, lat, lon`. `track_id` is -1 if the tracker didn't assign one.
- `defects.csv`: one row per tracked defect. `track_id, class, time_s, chainage_m, hits`.
- `worst_frames/`: the 12 highest-severity frames with boxes drawn.
- `annotated.mp4`: with `--save-video`. Not committed, it's big.

## Results

### Detector on the RDD2022 held-out test split

10 epochs took 2.9 h. Val mAP50 was still going up at epoch 10 (0.25, 0.30, 0.36 ... 0.56, 0.57), so the model is undertrained and more epochs would help. Curves are in `notes/figures/training_curves.png`.

Test split, 2,779 images that weren't used for training or for picking the checkpoint or the threshold. Raw numbers are in `notes/eval_test.json`.

| class | test mAP50 | test mAP50-95 | precision @ 0.206 | recall @ 0.206 |
|---|---|---|---|---|
| longitudinal_crack | 0.635 | 0.339 | 0.590 | 0.627 |
| transverse_crack | 0.536 | 0.237 | 0.544 | 0.510 |
| alligator_crack | 0.696 | 0.362 | 0.695 | 0.635 |
| pothole | 0.400 | 0.157 | 0.516 | 0.368 |
| all | 0.567 | 0.274 | 0.586 | 0.535 |

The 0.206 is the confidence threshold the survey uses. I picked it on the val split, where mean F1 over the four classes is highest (F1 on test at that threshold is 0.557). Evaluation uses NMS IoU 0.6, which is why val mAP50 here (0.586) is a bit higher than the 0.570 Ultralytics printed at the end of training with its default 0.7.

Potholes are the weakest class, which is a bit unfortunate given they matter most. At the survey threshold the model finds only about 37% of labelled potholes. Many RDD pothole labels are small and far down the road, and potholes are the rarest class in training (4,773 boxes against 12,808 longitudinal cracks). In the confusion matrix (`notes/figures/test_confusion_matrix.png`) the four classes are rarely mixed up with each other. The errors are nearly all against background: missed damage, or damage-like marks boxed on clean road.

Split by country, the spread is big:

| country | test images | mAP50 | mAP50-95 |
|---|---|---|---|
| China (motorbike) | 197 | 0.770 | 0.421 |
| United States | 480 | 0.582 | 0.301 |
| Japan | 1,050 | 0.535 | 0.242 |
| Czech | 282 | 0.323 | 0.133 |
| India | 770 | 0.309 | 0.132 |

India is the closest thing in RDD to Nigerian roads, and it's the worst. That's the part of this result I'd take most seriously. A model that does 0.31 on Indian roads shouldn't be trusted to give clean numbers on a Lagos or Enugu road without some local labels. You can rerun this with `src/evaluate.py --by-country`.

For context, published RDD2022/CRDDC results are usually reported as F1 on the hidden challenge test set, not mAP on a self-made split, so I'm not putting my numbers next to theirs.

### Nigerian footage

Both Commons clips were run with the final model at the 0.206 threshold, 10 frames a second, no GPS (so segments are by video time). The CSVs and worst frames are in `outputs/`. Four of the frames are in `notes/figures/nigeria_examples.jpg`.

East-West road, Rivers State (handheld, 18 s, badly broken pavement): 14 boxes, 3 tracked defects, one longitudinal, one transverse and one alligator crack. The detections it makes look right. It picks up a real longitudinal crack at 0.74 confidence, and it boxes the most broken stretch (around 10.7 s) as alligator cracking, which takes that frame's severity to 62.5. But it misses most of the cracking you can see with your eye. The segment table puts the first 10 s at severity 0.2 ("good") and the second at 2.9 ("fair"), and nobody who watched the clip would call that road fair. This is partly the camera, since handheld footage at walking height looks nothing like a windscreen view, and partly the domain gap.

Enugu Expressway to UNN Nsukka (driving, 110-415 s of the clip, 3,737 frames): 15 boxes, 1 tracked defect. That one "pothole" (around 346.7 s) is a false positive on the kerb and grass verge at a bend, and the other low-confidence pothole boxes are edge marks and patches. The roads in this stretch, mostly inside the UNN campus, look in fair shape to me, so a near-empty result is roughly right. Still, every defect the pipeline reported on this clip is a false alarm.

So the pipeline works end to end on Nigerian video, but the detector isn't good enough on Nigerian roads yet for the severity numbers to mean much. The obvious next step is to label a few hundred frames from real Nigerian dashcam drives and fine-tune on them.

## Limitations

- No Nigerian or African images in training. Nigerian roads look different from the RDD countries: more unpaved shoulders, laterite dust and mud on the surface, more edge failure, bigger and water-filled potholes, a lot more motorcycles and keke in frame. I'd expect the model to miss some of these and confuse others. The fix is labelling a few hundred Nigerian frames and fine-tuning again.
- 10 epochs of nano. More training and a larger model would score better on RDD.
- The sample videos aren't real dashcam surveys. The Enugu clip has cuts, overlays and non-road shots, and the East-West clip is handheld. Severity numbers from them are a demonstration of the pipeline, not a statement about those roads.
- No GPS on the sample videos, so they're reported by time, not distance.
- Bounding boxes are a crude area measure for cracks. A segmentation model would give a better damaged-area figure.
- The severity weights and condition bands are my assumptions, not calibrated against any field condition survey.
- Fixed road-region line. On a steep hill or with a different mount it'll be off.

## References

- Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., Sekimoto, Y. (2024). RDD2022: A multi-national image dataset for automatic road damage detection. Geoscience Data Journal 11(4), 846-862. https://doi.org/10.1002/gdj3.260 (preprint arXiv:2209.08538)
- Maeda, H., Sekimoto, Y., Seto, T., Kashiyama, T., Omata, H. (2018). Road damage detection and classification using deep neural networks with smartphone images. Computer-Aided Civil and Infrastructure Engineering 33. https://doi.org/10.1111/mice.12387
- Cha, Y.-J., Choi, W., Büyüköztürk, O. (2017). Deep learning-based crack damage detection using convolutional neural networks. Computer-Aided Civil and Infrastructure Engineering 32(5), 361-378. https://doi.org/10.1111/mice.12263
- Ultralytics YOLO26 documentation, https://docs.ultralytics.com/models/yolo26/ (ultralytics 8.4.231)
- Zhang, Y. et al. (2022). ByteTrack: Multi-object tracking by associating every detection box. ECCV 2022. arXiv:2110.06864
- ASTM D6433-24, Standard Practice for Roads and Parking Lots Pavement Condition Index Surveys. ASTM International.
- Nienaber, S., Booysen, M. J., Kroon, R. S. (2015). Detecting potholes using simple image processing techniques and real-world footage. Southern African Transport Conference (SATC) 2015.

Video credits are in the table above. Both clips are CC BY-SA 4.0, so any frames I publish from them in `outputs/` are under the same licence.

## Licence

The code is MIT, see LICENSE. That only covers what I wrote. The datasets and videos I credit above keep their own licences: RDD2022 images are CC BY-SA 4.0 per the dataset's GitHub, and the Wikimedia Commons clips are CC BY-SA 4.0 by their authors. The YOLO26 weights come from Ultralytics under their own licence (AGPL-3.0 unless you have an Ultralytics enterprise licence).

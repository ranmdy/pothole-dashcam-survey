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

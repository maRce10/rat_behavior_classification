# Tools

## Distance moved

Two steps, with the DeepLabCut Python environment (needs numpy, pandas and OpenCV):

1. **Calibrate once per camera setup.** Mark a known distance on one frame; the calibration is saved under a setup name.

   ```bash
   python tools/calibrate.py video.mp4 --setup arena_A --mode line --length 60
   python tools/calibrate.py video.mp4 --setup arena_A --mode box --width 60 --height 60
   ```

   - `line`: click the two ends of something of known length (for example one side of the arena floor).
   - `box`: click the four corners of the arena floor (top-left, top-right, bottom-right, bottom-left). This also corrects
     for a camera that is not exactly above the arena, so use it when the four corners are visible.
   - Left click adds a point, right click removes the last one, Enter saves, Esc cancels. `--points x1,y1,x2,y2,...` gives
     the points without opening a window, to repeat a calibration exactly.
   - The calibration goes to `calibration.json` (or `--file`), with a picture of the marked frame for the record.

2. **Measure distance** for any number of videos filmed with that setup:

   ```bash
   python tools/distance.py path/to/dlc_csvs/ --calibration calibration.json --setup arena_A --bin 60 --out distance
   ```

   Output: `distance_summary.csv` (one row per video: duration, total distance in cm, cm per minute, share of frames with
   reliable tracking) and `distance_by_bin.csv` (distance in each bin; one minute by default).

How it is measured: the position is the mean of the spine points (Spine_1, Center, Spine_2), using points with likelihood
above 0.6, with gaps interpolated and a 5-frame median filter. The path is summed at about 6 positions per second so that
small back-and-forth tracking jitter is not counted as movement. In the 68 labelled clips, distance correlates with the time
annotated as locomotion (r = 0.78).

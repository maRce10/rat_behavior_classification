# Tools

## Distance moved

Two steps, with the DeepLabCut Python environment (needs numpy, pandas and OpenCV):

1. **Calibrate**, either once for all the videos of a camera setup, or once per video when the camera position or zoom
   changes between videos (`--per-video`). Either way the calibration is saved under a setup name.

   ```bash
   python tools/calibrate.py video.mp4 --setup arena_A --mode line --length 60               # once, for all videos
   python tools/calibrate.py video.mp4 --setup arena_A --mode box --width 60 --height 60     # once, for all videos
   python tools/calibrate.py videos/ --setup arena_B --per-video --mode line --length 60     # one per video
   ```

   - `line`: click the two ends of something of known length (for example one side of the arena floor).
   - `box`: click the four corners of the arena floor (top-left, top-right, bottom-right, bottom-left). This also corrects
     for a camera that is not exactly above the arena, so use it when the four corners are visible.
   - Left click adds a point, right click removes the last one, Enter saves, Esc cancels. With `--per-video` the videos are
     shown one after another: P reuses the previous video's points (handy when the camera barely moved), S skips a video,
     Esc stops; what was done so far is kept, and running it again adds to the same setup.
   - Without a window: `--points x1,y1,x2,y2,...` (one calibration), or `--points-file points.csv` with columns
     `video,points` (and optionally `length` or `width,height` per video) for `--per-video`. Useful to repeat a calibration
     exactly.
   - The calibration goes to `calibration.json` (or `--file`), with a picture of each marked frame in
     `calibration_pictures/` for the record.

2. **Measure distance** for any number of videos filmed with that setup:

   ```bash
   python tools/distance.py path/to/dlc_csvs/ --calibration calibration.json --setup arena_A --bin 60 --out distance
   ```

   With a per-video setup, each video uses its own calibration; videos without one are skipped and listed.

   Output: `distance_summary.csv` (one row per video: duration, total distance in cm, cm per minute, share of frames with
   reliable tracking) and `distance_by_bin.csv` (distance in each bin; one minute by default).

How it is measured: the position is the mean of the spine points (Spine_1, Center, Spine_2), using points with likelihood
above 0.6, with gaps interpolated and a 5-frame median filter. The path is summed at about 6 positions per second so that
small back-and-forth tracking jitter is not counted as movement. In the 68 labelled clips, distance correlates with the time
annotated as locomotion (r = 0.78).

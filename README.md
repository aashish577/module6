# CSc 8830 Computer Vision - Assignment 6
## Dense Optical Flow and Motion Tracking Validation

**Student:** Aashish  
**Course:** CSc 8830 Computer Vision  
**Assignment:** Assignment 6  
**GitHub repo placeholder:** `[https://github.com/<your-username>/Aashish_Assignment6_CSc8830](https://github.com/aashish577/module6)`

---

## Project overview
This project solves both parts of Assignment 6 using the two required videos:

1. **Video 1:** `slow_traffic_small.mp4` (cars moving on a road)  
2. **Video 2:** `people_walking_traffic.mp4` (pedestrians and cars)

The scripts automatically:
- download the videos if they are missing,
- process the first **900 frames** (approximately 30 seconds at 30 fps),
- compute **dense optical flow** using **Farneback**,
- save HSV-colored flow visualization videos,
- extract sample screenshots,
- select 4-5 strong feature points for validation,
- estimate point motion using a hand-coded **Lucas-Kanade least-squares** update,
- use **bilinear interpolation** for sub-pixel sampling,
- compare predicted point positions with reference locations in the next frame,
- save annotated validation images and tables,
- build `derivations.pdf` automatically.

---

## Folder structure

```text
Aashish_Assignment6_CSc8830/
├── optical_flow_demo.py
├── motion_tracking_validation.py
├── README.md
├── requirements.txt
├── derivations.pdf
├── sample_frames/
│   ├── .gitkeep
│   └── (generated PNGs and CSV tables)
├── outputs/
│   ├── .gitkeep
│   └── (generated optical flow MP4 videos)
└── .git/ (optional when you push to GitHub)
```

---

## Required videos and download sources
The main script uses these exact URLs and downloads the videos automatically if they are not present:

- `https://www.bogotobogo.com/python/OpenCV_Python/images/mean_shift_tracking/slow_traffic_small.mp4`
- `https://videos.pexels.com/video-files/5222540/5222540-uhd_2560_1440_30fps.mp4`

The second URL is downloaded and then saved locally as:

- `people_walking_traffic.mp4`

---

## Part A - Dense Optical Flow (Farneback)
The script computes **dense optical flow** on the first 900 frames of each video and produces HSV-colored motion videos:

- `outputs/optical_flow_video1.mp4`
- `outputs/optical_flow_video2.mp4`

### HSV flow visualization meaning
The saved optical flow videos are encoded as follows:
- **Hue** = motion direction  
- **Value (brightness)** = motion magnitude  
- **Saturation** = fixed to maximum for vivid colors

### What can be inferred from the flow videos?
From the generated dense flow videos, the following information can be inferred:

1. **Motion direction**  
   Regions moving in similar directions appear in similar colors. This helps separate traffic moving left/right or pedestrians moving differently from cars.

2. **Relative speed**  
   Brighter areas have stronger motion magnitude. Faster vehicles generally appear brighter than slower objects.

3. **Object boundaries and motion discontinuities**  
   Sudden changes in the flow field often align with edges of cars, pedestrians, sidewalks, or road markings.

4. **Camera motion vs. object motion**  
   If the background shows a coherent global flow, that suggests camera motion. If only the foreground objects have strong flow while the background is weak, the scene is dominated by object motion.

5. **Motion segmentation potential**  
   Groups of pixels with similar motion vectors can be clustered into candidate moving objects or regions.

6. **Occlusions or noisy regions**  
   Weak texture, blur, shadows, or occlusions often produce inconsistent or unstable flow.

### Evidence screenshots
After running the script, the following representative screenshots are saved automatically:

- `sample_frames/video1_flow_frame_0150.png`
- `sample_frames/video1_flow_frame_0450.png`
- `sample_frames/video1_flow_frame_0750.png`
- `sample_frames/video2_flow_frame_0150.png`
- `sample_frames/video2_flow_frame_0450.png`
- `sample_frames/video2_flow_frame_0750.png`

Example markdown image references for GitHub/local preview after generation:

```md
![Video 1 flow screenshot](sample_frames/video1_flow_frame_0150.png)
![Video 2 flow screenshot](sample_frames/video2_flow_frame_0150.png)
```

---

## Part B - Derivations and validation
This assignment also requires a theoretical derivation and frame-to-frame validation.

### Included derivations
The generated `derivations.pdf` contains:
- derivation of the **optical flow constraint equation** from brightness constancy,
- Lucas-Kanade **least-squares motion tracking formulation**,
- derivation of **bilinear interpolation**,
- validation methodology for two consecutive frames from each video,
- saved tables and annotated screenshots.

### Validation outputs saved by the script
For each video, the validation script saves:

- raw frame `t`
- raw frame `t+1`
- frame `t` with selected feature points
- frame `t+1` with **predicted vs. actual** point overlays
- CSV table of point coordinates and errors

Generated filenames:

#### Video 1
- `sample_frames/video1_frame_t.png`
- `sample_frames/video1_frame_t1.png`
- `sample_frames/video1_frame_t_points.png`
- `sample_frames/video1_frame_t1_predicted_vs_actual.png`
- `sample_frames/video1_validation_table.csv`

#### Video 2
- `sample_frames/video2_frame_t.png`
- `sample_frames/video2_frame_t1.png`
- `sample_frames/video2_frame_t_points.png`
- `sample_frames/video2_frame_t1_predicted_vs_actual.png`
- `sample_frames/video2_validation_table.csv`

### How the validation works
1. Pick two consecutive frames from each video.  
2. Select 4-5 strong feature points in frame `t`.  
   - The script supports **manual clicking** using `--manual-clicks`.  
   - It also supports **automatic Shi-Tomasi corner selection** for fully automatic execution.
3. Solve for local motion `(u, v)` using a hand-coded **Lucas-Kanade least-squares** method over a small window.
4. Use **bilinear interpolation** to evaluate intensities and gradients at sub-pixel coordinates.
5. Predict the new position in frame `t+1`.
6. Compare the predicted position against a reference location found by local template matching in frame `t+1`.
7. Save the result as images plus a numerical table.

---

## How to run

### 1) Create and activate a virtual environment (recommended)

#### Windows (PowerShell)
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

#### Windows (Command Prompt)
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

#### macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Run the full assignment pipeline
```bash
python optical_flow_demo.py
```

This command will:
- download the two required videos if missing,
- compute dense Farneback optical flow,
- save the two output videos,
- extract sample flow screenshots,
- run the motion tracking validation,
- regenerate `derivations.pdf` with the validation tables and figures.

### 4) Optional: show a live preview window
```bash
python optical_flow_demo.py --display
```

When preview is enabled, the script prints:

```text
Press ESC to quit the preview windows.
```

### 5) Optional: manually click 4-5 points for Part B
```bash
python optical_flow_demo.py --manual-clicks
```

This mode lets you manually select strong feature points in frame `t`, which aligns closely with the wording of the assignment.

### 6) Optional: run Part B only
```bash
python motion_tracking_validation.py
```

Or with manual clicks:

```bash
python motion_tracking_validation.py --manual-clicks
```

---

## Example terminal output
A typical run looks like this:

```text
================================================================================
CSc 8830 Assignment 6 - Dense Optical Flow + Motion Tracking Validation
================================================================================
[INFO] Project root: .../Aashish_Assignment6_CSc8830
[INFO] The script will attempt to download the assignment videos if they are missing.
[INFO] The script uses the first 900 frames by default and saves all artifacts automatically.
[INFO] Press ESC to quit the preview windows if --display is enabled.
[INFO] Downloading: https://www.bogotobogo.com/python/OpenCV_Python/images/mean_shift_tracking/slow_traffic_small.mp4
[INFO] Downloading: https://videos.pexels.com/video-files/5222540/5222540-uhd_2560_1440_30fps.mp4
[INFO] Processing slow_traffic_small.mp4: 900 frames at up to 960px width
[INFO] slow_traffic_small.mp4: processed 30/899 frame pairs
...
[INFO] Saved dense flow visualization to: outputs/optical_flow_video1.mp4
[INFO] Saved dense flow visualization to: outputs/optical_flow_video2.mp4
[INFO] Running Part B validation for slow_traffic_small.mp4
[INFO] Running Part B validation for people_walking_traffic.mp4
[INFO] Saved derivations PDF to: derivations.pdf
[INFO] Finished. Check the outputs/ and sample_frames/ folders.
```

---

## Screenshot section for the final submission
After running the scripts, insert or preview the generated screenshots from `sample_frames/`.

Suggested screenshots to include in the final submission or GitHub page:
- one screenshot of each optical flow video,
- frame `t` with selected points for video 1,
- frame `t+1` with predicted vs actual overlay for video 1,
- frame `t` with selected points for video 2,
- frame `t+1` with predicted vs actual overlay for video 2.

Recommended files:
- `sample_frames/video1_flow_frame_0150.png`
- `sample_frames/video2_flow_frame_0150.png`
- `sample_frames/video1_frame_t_points.png`
- `sample_frames/video1_frame_t1_predicted_vs_actual.png`
- `sample_frames/video2_frame_t_points.png`
- `sample_frames/video2_frame_t1_predicted_vs_actual.png`

---

## 1-minute screen-recording description
A simple 1-minute recording for submission can follow this outline:

1. Open the project folder and briefly show the required files.  
2. Open a terminal in the project folder.  
3. Run:
   ```bash
   python optical_flow_demo.py --display
   ```
4. Show that the script prints progress messages and the line:
   ```text
   Press ESC to quit the preview windows.
   ```
5. Let the optical flow visualization run for a few seconds.  
6. Show the generated files inside `outputs/` and `sample_frames/`.  
7. Open `derivations.pdf` to show the derivations, tables, and saved figures.

---

## Notes on practicality and robustness
- The second video is high resolution, so the scripts resize frames to a configurable maximum width (default: `960`) before computing flow. This keeps the assignment practical on ordinary laptops while preserving the motion pattern.
- The default pipeline is fully automatic.
- If video download fails because of a temporary network issue, the error message explains where to place the files manually.
- If manual point selection is not available, the validation script falls back to automatic Shi-Tomasi feature detection.

---

## Submission checklist
Before zipping and submitting, make sure you have run the scripts at least once so the generated artifacts exist:

- [ ] `outputs/optical_flow_video1.mp4`
- [ ] `outputs/optical_flow_video2.mp4`
- [ ] validation PNGs in `sample_frames/`
- [ ] validation CSV tables in `sample_frames/`
- [ ] final regenerated `derivations.pdf`
- [ ] optional GitHub push completed

Then zip the folder as:

```text
Aashish_Assignment6_CSc8830.zip
```


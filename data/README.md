# Data folder

Nothing in `raw/` or `processed/` is committed to GitHub (see `.gitignore`). **No dataset is
included with this project. NITYMED, MRL, YawDD and UTA-RLDD must be downloaded by the team**
under each dataset's licence.

```
data/raw/        original downloads - never modified by our scripts
data/processed/  everything our scripts generate
    frames/<video>/<video>__<frame>.jpg     extracted video frames
    eyes_unlabeled/                         eye crops waiting for manual labels
    eyes/open/<group>__*.png                labelled training data
    eyes/closed/<group>__*.png
    eyes_split.json                         saved train/val/test split (by group)
    eval_frames/labels.csv                  full-face frames for model comparison
```

## The group rule (prevents data leakage)
File names start with `<group>__`. The group is the ORIGINAL video / participant / session.
The split puts all files of one group into one split only. Use a different `--session` /
video name per recording. At least 3 groups are required.

## Typical workflows
```
# MRL eye images (one subject = one group)
python tools/prepare_mrl.py --src data/raw/mrl_eye_dataset

# videos (NITYMED etc.): frames -> eye crops -> label
python tools/extract_frames.py --video data/raw/nitymed/clip01.mp4 --every 5
python tools/extract_eyes.py --frames data/processed/frames/clip01          # unlabeled
python tools/label_tool.py                                                  # o / c / s / q
#   if a whole clip is known to be "eyes closed":
python tools/extract_eyes.py --frames data/processed/frames/clip01 --label closed

# own webcam samples
python tools/capture_samples.py --session alice_01

python tools/dataset_summary.py       # counts per class / group / split
```

## Evaluation frames (`eval_frames/labels.csv`)
Columns `image_path,label,group[,split]`, label = `open|closed`, images are full-face frames from
recordings NOT used for CNN training. If a `split` column exists only `test` rows are used.

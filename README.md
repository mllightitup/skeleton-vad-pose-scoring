# Skeleton-based video anomaly detection: pose extraction and robust likelihood scoring

Code, pose sets and trained models for the paper "Skeleton-Based Video Anomaly Detection: Pose Extraction and Robust
Likelihood Scoring" (in Russian: «Обнаружение аномалий на видео по скелетам: извлечение поз и устойчивая оценка
правдоподобия»).

The anomaly detector is [STG-NF](https://github.com/orhir/STG-NF) (Hirschorn and Avidan, ICCV 2023) with its
architecture and training unchanged. The paper changes what goes in and what comes out:

- **Pose extraction** (`annotation/`): RF-DETR 2XL detector, BoT-SORT tracker with the confirmation threshold of new
  tracks raised from the library default 0.41 to 0.7, ViTPose++-H poses, two filters.
- **Scoring rules** (`scripts/evaluate.py`), applied to the trained model: the joint with the largest contribution to
  the negative log-likelihood is left out, the window is scored together with its mirrored copy, and the score is
  normalised per camera.

On ShanghaiTech the frame-level AUC averaged over 30 training runs rises from 85.21 to 87.24 %.

## Contents

| Path | What it is |
|---|---|
| `train_eval.py`, `args.py`, `dataset.py`, `models/`, `utils/` | STG-NF. For a given seed the training gives the same model as the original code; only data loading was made faster |
| `annotation/` | the pose-extraction pipeline: detection, tracking, pose, filters |
| `scripts/configs.py` | the pose sets of the paper and the STG-NF arguments used with them |
| `scripts/train.py` | trains STG-NF for 30 seeds of a config |
| `scripts/evaluate.py` | AUC under the original rule and under the scoring rules of the paper |
| `scripts/tables.py` | the tables and headline numbers of the paper |
| `expected_output.txt` | what `scripts/tables.py` prints for the released models |
| `checkpoints/*.tar` | the checkpoints published by the authors of STG-NF |

## Setup

Python 3.14 and [uv](https://docs.astral.sh/uv/); PyTorch 2.15 with CUDA is installed from the lock file.

```
uv sync
```

A GPU is not required for evaluation, but everything below was run on one (RTX 5080, Windows 11).

## Data

The pose sets, the frame labels and the trained models are not in the repository. Download the archives from the
[Google Drive folder](https://drive.google.com/drive/folders/1qoh_UGEvgkqLOHSZwjHvcv_N1Ua-7gIR?usp=sharing) and unpack them into the repository root (they contain the `data/` and
`checkpoints/paper/` folders):

| Archive | Contents | Size |
|---|---|---|
| `ShanghaiTech.zip` | six pose sets of the new pipeline, frame labels of the test videos | 0.6 GB |
| `UBnormal.zip` | four pose sets, labels of the test and validation videos | 0.2 GB |
| `Avenue.zip` | four pose sets, frame labels of the test videos | 0.1 GB |
| `AlphaPose_STG-NF.zip` | the AlphaPose poses released with STG-NF for ShanghaiTech and UBnormal (the base method), repacked | 0.3 GB |
| `trained_models.zip` | the 520 models behind the tables: 30 per config, 100 for the base method | 40 MB |

A pose set is one file, `<set>/poses.npz`; a filtered set stores only a mask over the rows of the set it was made
from. The code reads it through `utils/pose_store.py`:

```python
from utils import pose_store
clip = 'data/ShanghaiTech/pose_rfdetr2xl_botsort-loose_vitpose-h_min04_minh24/test/01_0014'
people = pose_store.load_json(clip + '_alphapose_tracked_person.json')   # the STG-NF format:
# {track id: {frame: {'keypoints': [x, y, confidence] * 17 (COCO order), 'scores': detector confidence}}}
rows = pose_store.load_npz(clip + '.npz')   # arrays per row: frame, track_id, xyxy, score, interp, keypoints [17, 3]
```

`python -m utils.pose_store unpack <set directory>` writes the per-clip JSON and npz files, for use with other code.

Config names used by the scripts (`scripts/configs.py`): `sht-`, `ub-`, `av-` for ShanghaiTech, UBnormal, Avenue,
followed by the pose set.

| Pose set | In the paper | Directory under `data/<dataset>/` |
|---|---|---|
| `alphapose` | AlphaPose poses (base method) | `pose` |
| `d041` | new pipeline, δ = 0.41 (library default) | `pose_rfdetr2xl_botsort_vitpose-h` |
| `d07` | new pipeline, δ = 0.7 | `pose_rfdetr2xl_botsort-loose_vitpose-h` |
| `A` | set A: δ = 0.7 and the detector-confidence filter | `pose_rfdetr2xl_botsort-loose_vitpose-h_min04` |
| `A-h24` | set A with the height threshold of 24 px | `pose_rfdetr2xl_botsort-loose_vitpose-h_min04_minh24` |
| `B` | set B: as A with ByteTrack (ShanghaiTech only) | `pose_rfdetr2xl_bytetrack_vitpose-h_min04` |

The proposed method on ShanghaiTech is `sht-A-h24` with the rule `flip+cal+drop1`; the base method is
`sht-alphapose` with the rule `original`.

## Reproducing the tables from the released models

```
uv run python scripts/evaluate.py all
uv run python scripts/tables.py
```

The first command applies the scoring rules to every released model and takes about 15 minutes on the GPU;
the second prints Tables 1, 2 and 4, the headline numbers (AUC, AUC on the human-related subset, average precision),
the bootstrap interval over the test videos and the numbers on the reproducibility of STG-NF. The output should
match `expected_output.txt`. One config is evaluated with `scripts/evaluate.py sht-A-h24`.

## Training from scratch

```
uv run python scripts/train.py sht-A-h24
uv run python scripts/evaluate.py sht-A-h24 --models runs
uv run python scripts/tables.py
```

`scripts/train.py` runs the unchanged `train_eval.py` for seeds 0-29; one run takes about a minute on ShanghaiTech
(40 s on UBnormal, 30 s on Avenue). Training is deterministic: on the same machine and software a seed gives the same
model, and the released models were obtained this way. On another GPU or library version the AUC of a single seed
changes by tenths of a point, as between seeds, so compare means over the 30 runs. `results/<config>.json` holds the
latest evaluation of a config, whichever models it used.

`train_eval.py` works as in STG-NF, for example
`uv run python train_eval.py --dataset ShanghaiTech --checkpoint checkpoints/ShanghaiTech_85_9.tar`
evaluates the checkpoint of its authors on the AlphaPose poses (85.94 %).

## Extracting the poses from the videos

The released pose sets were produced by `annotation/run_pipeline.sh`; the header of the script lists the stages and
the settings. It needs the videos of the datasets, a GPU with TensorRT, and two more environments (BoxMOT does not
support Python 3.14):

```
uv venv annotation/.venv --python 3.14
uv pip install --python annotation/.venv -r annotation/requirements.txt --index-strategy unsafe-best-match
uv venv annotation/.venv-track --python 3.13
uv pip install --python annotation/.venv-track -r annotation/requirements-track.txt --index-strategy unsafe-best-match
```

Put the videos under `data/<dataset>/raw` as described in `annotation/frames.py` and `annotation/prepare_dataset.py`
(for ShanghaiTech: `raw/training/videos/*.avi` and `raw/testing/frames/<clip>/*.jpg`), then, in a POSIX shell
(Git Bash on Windows; there the interpreters are `annotation/.venv/Scripts/python.exe` and so on):

```
export PY_ANNOT=annotation/.venv/bin/python PY_TRACK=annotation/.venv-track/bin/python PY=.venv/bin/python
$PY_ANNOT -m annotation.prepare_dataset shanghaitech
bash annotation/run_pipeline.sh data/ShanghaiTech
```

`CLIPS=01_0063 SPLITS=test bash annotation/run_pipeline.sh data/ShanghaiTech` processes one clip, which is enough to
check the installation. On the RTX 5080 the whole of ShanghaiTech takes about 2 hours for detection and 2.5 hours for
the poses of every track set; tracking takes minutes. The detector and pose weights are downloaded by the `rfdetr`
and `transformers` packages on first use.

## What is covered

Tables 1-4 of the paper, the headline numbers and the pose extraction. The diagnostic analyses and the variants that
were tried and rejected (section 5 of the paper) are not part of this repository.

## Licence and acknowledgements

The code is derived from [STG-NF](https://github.com/orhir/STG-NF) and is distributed under the same licence,
CC BY-NC 4.0 (`LICENSE`). The pose sets are derived from the videos of
[ShanghaiTech Campus](https://svip-lab.github.io/dataset/campus_dataset.html),
[UBnormal](https://github.com/lilygeorgescu/UBnormal) and
[CUHK Avenue](https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html); they are provided for
research, and the terms of the datasets apply to them. Please cite the datasets and STG-NF when you use them.
The pipeline uses [RF-DETR](https://github.com/roboflow/rf-detr) (the 2XL model is under the Roboflow Platform Model
License), [BoxMOT](https://github.com/mikel-brostrom/boxmot) (AGPL-3.0) and
[ViTPose++](https://huggingface.co/usyd-community/vitpose-plus-huge) (Apache-2.0) as installed packages; none of
their code or weights is included here.

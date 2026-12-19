#!/bin/bash
# The pose-extraction pipeline of the paper for one dataset: person detection -> tracking -> pose -> filters.
#
#   bash annotation/run_pipeline.sh data/ShanghaiTech
#   bash annotation/run_pipeline.sh data/UBnormal
#   bash annotation/run_pipeline.sh data/Avenue
#
# Run from anywhere; the script changes to the repository root. Raw frames are read from $STG_RAW (default <root>/raw,
# layout: annotation/frames.py; Avenue and UBnormal: annotation/prepare_dataset.py first). Each stage skips what is done.
#
# Stages and settings (the same for all datasets, nothing is tuned per dataset):
#   1. Detection: RF-DETR 2XL, persons only, score >= 0.05, batch 16.
#        ShanghaiTech and Avenue: FP32 model; UBnormal: TensorRT FP16 engine of the same detector (DETECTOR=trt|fp32).
#   2. Tracking (BoxMOT 26.0, no ReID, no camera-motion compensation), post-processing GSI (linear interpolation of gaps
#        shorter than 20 frames + Gaussian smoothing): BoT-SORT with the library defaults (botsort), BoT-SORT with
#        unconfirmed_match_thresh 0.7 (botsort-loose), and for ShanghaiTech also ByteTrack (bytetrack).
#   3. Pose: ViTPose++-H (usyd-community/vitpose-plus-huge), TensorRT FP16 engine, flip test, on every tracked box.
#   4. Filters: detection score >= 0.4 without interpolated rows (_min04), then box height >= 24 px (_minh24) on top of it.
#
# Output (under the dataset root), for <tracker> = botsort-loose and botsort (ShanghaiTech: also bytetrack):
#   pose_rfdetr2xl_<tracker>_vitpose-h, pose_rfdetr2xl_<tracker>_vitpose-h_min04, pose_rfdetr2xl_<tracker>_vitpose-h_min04_minh24
# plus the intermediate annot/dets/rfdetr-2xl and annot/tracks/rfdetr-2xl_<tracker>_gsi, and logs/.
#
# Environment variables (defaults in brackets):
#   PY_ANNOT  interpreter of the detection/pose environment, requirements.txt, Python 3.14   [python]
#   PY_TRACK  interpreter of the tracking environment, requirements-track.txt, Python 3.13   [python]
#   PY        interpreter for the filters (numpy + orjson)                                   [python]
#   ENGINES   directory of the TensorRT engines; missing ones are built there                [data/engines]
#   SPLITS    splits to process                [test,train; test,validation,train for UBnormal]
#   CLIPS     comma-separated clip names, to run on a few clips only                        [all clips]
set -e
cd "$(dirname "$0")/.."
ROOT="${1:?dataset root, e.g. data/ShanghaiTech}"
NAME="$(basename "$ROOT")"
PY_ANNOT="${PY_ANNOT:-python}"; PY_TRACK="${PY_TRACK:-python}"; PY="${PY:-python}"
ENGINES="${ENGINES:-data/engines}"
case "$NAME" in
  UBnormal) SPLITS="${SPLITS:-test,validation,train}"; DETECTOR="${DETECTOR:-trt}" ;;
  *)        SPLITS="${SPLITS:-test,train}";            DETECTOR="${DETECTOR:-fp32}" ;;
esac
TRACKERS="botsort-loose botsort"; [ "$NAME" = ShanghaiTech ] && TRACKERS="botsort-loose botsort bytetrack"
export PYTHONUTF8=1 STG_RAW="${STG_RAW:-$ROOT/raw}"
CLIP_ARG=(); [ -n "$CLIPS" ] && CLIP_ARG=(--clips "$CLIPS")
DET="$ROOT/annot/dets/rfdetr-2xl"
POSE_ENGINE="$ENGINES/vitpose-plus-huge_fp16.engine"
mkdir -p "$ROOT/logs"
log() { echo "$(date +%H:%M) $*"; }

# 0. TensorRT engines (built once)
if [ "$DETECTOR" = trt ] && [ ! -f "$ENGINES/rfdetr-2xl_fp16.trt" ]; then
  $PY_ANNOT -m annotation.export_detector --out_dir "$ENGINES"
fi
[ -f "$POSE_ENGINE" ] || $PY_ANNOT -m annotation.trt_vitpose build --engine "$POSE_ENGINE"

# 1. detection
DET_ARG=(); [ "$DETECTOR" = trt ] && DET_ARG=(--engine "$ENGINES/rfdetr-2xl_fp16.trt")
log "detection ($DETECTOR)"
$PY_ANNOT -m annotation.detect --splits "$SPLITS" --out "$DET" "${DET_ARG[@]}" "${CLIP_ARG[@]}" > "$ROOT/logs/detect.log" 2>&1

for trk in $TRACKERS; do
  # 2. tracking
  TR="$ROOT/annot/tracks/rfdetr-2xl_${trk}_gsi"
  log "tracking $trk"
  $PY_TRACK -m annotation.track --dets "$DET" --tracker $trk --splits "$SPLITS" --out "$TR" "${CLIP_ARG[@]}" \
      > "$ROOT/logs/track_$trk.log" 2>&1
  # 3. pose
  P="$ROOT/pose_rfdetr2xl_${trk}_vitpose-h"
  log "pose $trk"
  $PY_ANNOT -m annotation.pose --tracks "$TR" --engine "$POSE_ENGINE" --splits "$SPLITS" --out "$P" "${CLIP_ARG[@]}" \
      > "$ROOT/logs/pose_$trk.log" 2>&1
  # 4. filters
  log "filters $trk"
  $PY -m annotation.filter_set --src "$P" --dst "${P}_min04" --min_score 0.4 --drop_interp "${CLIP_ARG[@]}"
  $PY -m annotation.filter_set --src "${P}_min04" --dst "${P}_min04_minh24" --min_box_h 24 "${CLIP_ARG[@]}"
done
log "done"

#!/bin/bash
# Download the two OpenCV Zoo face models into models/ and check their hashes.
# YuNet (detection) is MIT-licensed; SFace (recognition) is Apache-2.0. See github.com/opencv/opencv_zoo.
set -eu
cd "$(dirname "$0")/.."
mkdir -p models
base=https://github.com/opencv/opencv_zoo/raw/main/models
get() {  # <subdir/file> <sha256>
  f=models/$(basename "$1")
  [ -f "$f" ] || curl -fsSL --retry 3 -o "$f" "$base/$1"
  echo "$2  $f" | (sha256sum -c - 2>/dev/null || shasum -a 256 -c -)
}
get face_detection_yunet/face_detection_yunet_2023mar.onnx 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
get face_recognition_sface/face_recognition_sface_2021dec.onnx 0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79

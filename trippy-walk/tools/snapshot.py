"""Freeze a copy of a run's growing so_far.mp4 under runs/<shot>/previews/, named by its length, and print its path.

The live so_far.mp4 is replaced every few parts, so a player streaming it can stall; a snapshot never changes.

    snapshot.py runs/dog_trip_2h_morph
"""
import shutil
import sys
from pathlib import Path

import cv2

run = Path(sys.argv[1])
previews = run / "previews"
previews.mkdir(exist_ok=True)
tmp = previews / "snapshot.partial.mp4"
shutil.copyfile(run / "so_far.mp4", tmp)
cap = cv2.VideoCapture(str(tmp))
seconds = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 24))
cap.release()
out = previews / f"so_far_{seconds // 60:03d}m{seconds % 60:02d}s.mp4"
tmp.replace(out)
print(out.resolve())

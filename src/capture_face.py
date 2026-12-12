"""Detect a face on the webcam with a Haar cascade and save a padded crop.

    python src/capture_face.py --out mica_input/face_1.jpg
"""

import argparse
import time
from pathlib import Path

import cv2

PADDING = 0.2   # enlarge the detected box so MICA sees the whole head


def capture_face(out_path: Path, camera: int = 0) -> bool:
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(camera)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print("Looking for a face. Face the camera (press Q to quit).")
    saved = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
            if len(faces) > 0:
                time.sleep(1)   # give the user a moment to hold still
                x, y, w, h = faces[0]
                pw, ph = int(w * PADDING), int(h * PADDING)
                x1, y1 = max(x - pw, 0), max(y - ph, 0)
                x2, y2 = min(x + w + pw, frame.shape[1]), min(y + h + ph, frame.shape[0])
                saved = cv2.imwrite(str(out_path), frame[y1:y2, x1:x2])
                print(f"saved {out_path}" if saved else f"could not write {out_path}")
                break
            cv2.imshow("face capture (Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("mica_input/face_1.jpg"))
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    capture_face(args.out, args.camera)


if __name__ == "__main__":
    main()

"""
capture_webcam.py  —  collect YOUR OWN honest-eval images (Week 2 prep)

WHAT
    A tiny helper to photograph your hand signs with your webcam and save them
    into data/webcam/<LETTER>/, ~10 images per letter. These become the
    DIFFERENT-source test set that produces the honest accuracy number.

WHY IT MATTERS
    Different hand, room, and lighting than the training data = a real test of
    generalization, not memorization. This folder is what makes the leakage story
    true instead of just claimed.

USAGE
    python capture_webcam.py --letter A --count 10
    # a window opens; press SPACE to capture a frame, 'q' to quit.
    # Repeat for each letter you want in your honest test set.
"""

from __future__ import annotations
import argparse
import os
import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--letter", required=True, help="class label, e.g. A or space")
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--out-dir", default="data/webcam")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    save_dir = os.path.join(args.out_dir, args.letter)
    os.makedirs(save_dir, exist_ok=True)
    existing = len([f for f in os.listdir(save_dir) if f.lower().endswith((".jpg", ".png"))])

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam. Check --camera index / permissions.")

    print(f"Capturing '{args.letter}'. SPACE = save, q = quit. "
          f"({existing} already saved)")
    saved = 0
    while saved < args.count:
        ok, frame = cap.read()
        if not ok:
            break
        view = frame.copy()
        cv2.putText(view, f"{args.letter}: saved {existing + saved}/{existing + args.count}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("SignSpeak capture", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            idx = existing + saved
            path = os.path.join(save_dir, f"{args.letter}_{idx:03d}.jpg")
            cv2.imwrite(path, frame)
            saved += 1
            print(f"  saved {path}")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. {saved} new image(s) in {save_dir}")


if __name__ == "__main__":
    main()

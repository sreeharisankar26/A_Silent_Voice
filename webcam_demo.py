"""
webcam_demo.py  —  STEP 3: the live demo (Week 3)

WHAT
    Opens your webcam and predicts the ASL letter in real time, drawing the
    predicted letter + confidence on each frame. This is the GIF for your README.

USAGE
    python webcam_demo.py --backbone dinov3
    # press 'q' to quit.

NOTE ON SPEED
    Running the backbone on every frame can be slow on CPU. We predict every
    Nth frame (--every) and reuse the last result in between, so the video stays
    smooth.
"""

from __future__ import annotations
import argparse
import cv2
from PIL import Image

from predict import Predictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="dinov3", choices=["dinov3", "mobilenet"])
    ap.add_argument("--model", default="models/classifier.joblib")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--every", type=int, default=5, help="predict every Nth frame")
    args = ap.parse_args()

    predictor = Predictor(model_path=args.model, backbone=args.backbone,
                          uncertain_threshold=args.threshold)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam. Check --camera index / permissions.")

    print("Live demo running. Press 'q' to quit.")
    frame_idx, last = 0, {"letter": "...", "confidence": 0.0}
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % args.every == 0:
            # OpenCV frames are BGR; PIL/backbones expect RGB.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            last = predictor.predict(Image.fromarray(rgb))
        frame_idx += 1

        label = f"{last['letter']}  ({last['confidence']:.2f})"
        color = (0, 200, 0) if last["letter"] != "uncertain" else (0, 165, 255)
        cv2.putText(frame, label, (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        cv2.imshow("SignSpeak — live", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

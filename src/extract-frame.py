from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "input" / "nimbus.mp4"
OUTPUT_PATH = PROJECT_ROOT / "output" / "sample_frame.jpg"
TARGET_FRAME = 300

def main() -> None:
    capture = cv2.VideoCapture(str(INPUT_PATH))

    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {INPUT_PATH.resolve()}")

    capture.set(cv2.CAP_PROP_POS_FRAMES, TARGET_FRAME)

    success, frame = capture.read()
    capture.release()

    if not success:
        raise RuntimeError(f"Could not read frame: {OUTPUT_PATH.resolve()}")

    saved = cv2.imwrite(str(OUTPUT_PATH), frame)

    if not saved:
        raise RuntimeError(f"Could not save frame: {OUTPUT_PATH.resolve()}")

    print(f"Saved frame {TARGET_FRAME} to:")
    print(OUTPUT_PATH.resolve())


if __name__ == "__main__":
    main()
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

    print(f"Frame shape: {frame.shape}")
    print(f"Frame dtype: {frame.dtype}")

    height, width, _ = frame.shape

    box_x = width // 4
    box_y = height // 4
    box_width = width // 3
    box_height = height // 2

    top_left = (box_x, box_y)
    bottom_right = (box_x + box_width, box_y + box_height)

    cv2.rectangle(
        frame,
        top_left,
        bottom_right,
        (0, 255, 0),
        thickness=4,
    )

    cv2.putText(
        frame,
        "Test face",
        (box_x, box_y - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        thickness=2,
        lineType=cv2.LINE_AA,
    )

    saved = cv2.imwrite(str(OUTPUT_PATH), frame)

    if not saved:
        raise RuntimeError(f"Could not save frame: {OUTPUT_PATH.resolve()}")

    print(f"Saved frame {TARGET_FRAME} to:")
    print(OUTPUT_PATH.resolve())


if __name__ == "__main__":
    main()
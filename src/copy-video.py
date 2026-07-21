from pathlib import Path
from time import perf_counter

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "input" / "nimbus.mp4"
OUTPUT_PATH = PROJECT_ROOT / "output" / "annotated_video.mp4"

def main() -> None:
    capture = cv2.VideoCapture(str(INPUT_PATH))

    if not capture.isOpened():
         raise RuntimeError(f"Could not open input video: {INPUT_PATH.resolve()}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(OUTPUT_PATH),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output  video: {OUTPUT_PATH.resolve()}")

    frame_number = 0
    started_at = perf_counter()

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            cv2.putText(
                frame,
                f"Frame: {frame_number}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                thickness = 2,
                lineType = cv2.LINE_AA
            )

            writer.write(frame)
            frame_number += 1

            if frame_number % 100 == 0:
                percentage = frame_number / frame_count * 100
                print(
                    f"\rProcessed {frame_number}/{frame_count}"
                    f"frames ({percentage:.1f}%)",
                    end = "",
                    flush = True
                )

    finally:
        capture.release()
        writer.release()

    elapsed = perf_counter() - started_at
    processing_fps = frame_number / elapsed if elapsed else 0

    print()
    print(f"Output: {OUTPUT_PATH.resolve()}")
    print(f"Elapsed: {elapsed:.2f} seconds")
    print(f"Processing speed: {processing_fps:.2f} FPS")

if __name__ == "__main__":
    main()
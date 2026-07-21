from pathlib import Path

import cv2

def main() -> None:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    video_path = PROJECT_ROOT / "input" / "nimbus.mp4"

    if not video_path.exists():
        raise FileNotFoundError(f"Video Not found: {video_path.resolve()}")

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path.resolve()}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    duration_seconds = frame_count / fps if fps > 0 else 0

    print(f"Path:        {video_path.resolve()}")
    print(f"Resolution:  {width}x{height}")
    print(f"FPS:         {fps:.3f}")
    print(f"Frames:      {frame_count}")
    print(f"Duration:    {duration_seconds:.2f} seconds")

    capture.release()


if __name__ == "__main__":
    main()
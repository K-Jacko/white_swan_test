from pathlib import Path
from time import perf_counter
import json

import cv2
import numpy as np
import subprocess
from deepface import DeepFace


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATABASE_PATH = PROJECT_ROOT / "reference_database.json"
INPUT_VIDEO_PATH = PROJECT_ROOT / "input" / "nimbus.mp4"
OUTPUT_VIDEO_NAME = "processed_nimbus.mp4"
OUTPUT_DIR_PATH = PROJECT_ROOT / "output"
OUTPUT_VIDEO_PATH = OUTPUT_DIR_PATH / OUTPUT_VIDEO_NAME

MODEL_NAME = "Facenet512"
DETECTOR_BACKEND = "retinaface"
MATCH_THRESHOLD = 0.35
PROCESS_EVERY_N_FRAMES = 5


def load_reference_database() -> dict[str, list[list[float]]]:
    with DATABASE_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def draw_recognition_result(
    image,
    area: dict,
    name: str,
    distance: float,
) -> None:
    x = area["x"]
    y = area["y"]
    w = area["w"]
    h = area["h"]

    label = f"{name} ({distance:.2f})"

    cv2.rectangle(
        image,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2,
    )

    cv2.putText(
        image,
        label,
        (x, max(y - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )


def cosine_distance(
    embedding_a: list[float],
    embedding_b: list[float],
) -> float:
    vector_a = np.asarray(embedding_a, dtype=np.float32)
    vector_b = np.asarray(embedding_b, dtype=np.float32)

    denominator = (
        np.linalg.norm(vector_a)
        * np.linalg.norm(vector_b)
    )

    if denominator == 0:
        raise ValueError("Cannot compare an embedding with zero length.")

    cosine_similarity = np.dot(vector_a, vector_b) / denominator

    return float(1 - cosine_similarity)


def find_closest_match(
    unknown_embedding: list[float],
    database: dict[str, list[list[float]]],
) -> tuple[str, float]:
    best_name = "Unknown"
    best_distance = float("inf")

    for character_name, known_embeddings in database.items():
        for known_embedding in known_embeddings:
            distance = cosine_distance(
                unknown_embedding,
                known_embedding,
            )

            if distance < best_distance:
                best_name = character_name
                best_distance = distance

    return best_name, best_distance


def recognise_face(
    embedding: list[float],
    database: dict[str, list[list[float]]],
) -> tuple[str, float]:
    closest_name, closest_distance = find_closest_match(
        embedding,
        database,
    )

    if closest_distance > MATCH_THRESHOLD:
        return "Unknown", closest_distance

    return closest_name, closest_distance


def main() -> None:
    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            f"Reference database not found: {DATABASE_PATH}"
        )

    if not INPUT_VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Input video not found: {INPUT_VIDEO_PATH}"
        )

    database = load_reference_database()

    capture = cv2.VideoCapture(str(INPUT_VIDEO_PATH))

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open video: {INPUT_VIDEO_PATH}"
        )

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO_PATH),
        fourcc,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        capture.release()
        raise RuntimeError(
            f"Could not create output video: {OUTPUT_VIDEO_PATH}"
        )

    frame_number = 0
    start_time = perf_counter()

    try:
        last_recognised_results = []

        while True:
            success, frame = capture.read()

            if not success:
                break

            frame_number += 1

            should_process = (
                    (frame_number - 1) % PROCESS_EVERY_N_FRAMES == 0
            )

            if should_process:
                new_results = []

                try:
                    detected_faces = DeepFace.represent(
                        img_path=frame,
                        model_name=MODEL_NAME,
                        detector_backend=DETECTOR_BACKEND,
                        enforce_detection=False,
                    )

                    for face in detected_faces:
                        name, distance = recognise_face(
                            face["embedding"],
                            database,
                        )

                        if name == "Unknown":
                            continue

                        new_results.append(
                            {
                                "name": name,
                                "distance": distance,
                                "area": face["facial_area"],
                            }
                        )

                    last_recognised_results = new_results

                except Exception as error:
                    print(
                        f"\nCould not process frame "
                        f"{frame_number}: {error}"
                    )

            for result in last_recognised_results:
                draw_recognition_result(
                    frame,
                    result["area"],
                    result["name"],
                    result["distance"],
                )

            writer.write(frame)

            progress = (frame_number / total_frames) * 100

            print(
                f"\rProgress: {progress:6.2f}% | "
                f"Frame {frame_number}/{total_frames}",
                end="",
                flush=True,
            )

    finally:
        capture.release()
        writer.release()

    elapsed = perf_counter() - start_time

    print()
    print(f"Finished in {elapsed:.2f} seconds")
    print(f"Saved video to: {OUTPUT_VIDEO_PATH}")

    audio_output = OUTPUT_DIR_PATH / f"with_audio_{OUTPUT_VIDEO_NAME}"

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i", str(OUTPUT_VIDEO_PATH),
            "-i", str(INPUT_VIDEO_PATH),
            "-c:v", "copy",
            "-c:a", "aac",
            "-map", "0:v:0",
            "-map", "1:a:0",
            str(audio_output),
        ],
        check=True,
    )

    print(f"Saved video with audio to: {audio_output}")


if __name__ == "__main__":
    main()
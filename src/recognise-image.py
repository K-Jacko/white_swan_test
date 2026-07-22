from pathlib import Path
import json

import numpy as np
import cv2
from deepface import DeepFace


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_ROOT / "reference_database.json"
OUTPUT_PATH = PROJECT_ROOT / "output" / "recognised_test1.png"

TEST_IMAGE_PATH = PROJECT_ROOT / "test-images" / "test3.png"

MODEL_NAME = "Facenet512"
DETECTOR_BACKEND = "retinaface"

MATCH_THRESHOLD = 0.35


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

    if not TEST_IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Test image not found: {TEST_IMAGE_PATH}"
        )

    image = cv2.imread(str(TEST_IMAGE_PATH))

    if image is None:
        raise ValueError(
            f"OpenCV could not load image: {TEST_IMAGE_PATH}"
        )

    database = load_reference_database()

    print(f"Testing image: {TEST_IMAGE_PATH.name}")

    try:
        detected_faces = DeepFace.represent(
            img_path=str(TEST_IMAGE_PATH),
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
        )
    except Exception as error:
        print(f"Could not process image: {error}")
        return

    print(f"Faces detected: {len(detected_faces)}\n")

    for face_number, face in enumerate(detected_faces, start=1):
        embedding = face["embedding"]
        area = face["facial_area"]

        name, distance = recognise_face(
            embedding,
            database,
        )

        print(f"Face {face_number}")
        print(f"  Name: {name}")
        print(f"  Distance: {distance:.4f}")
        print(
            f"  Area: x={area['x']}, y={area['y']}, "
            f"w={area['w']}, h={area['h']}"
        )
        print()

        draw_recognition_result(
            image,
            area,
            name,
            distance,
        )


    cv2.imwrite(str(OUTPUT_PATH), image)

    print(f"Saved recognised image to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
from pathlib import Path
import json

import cv2
from deepface import DeepFace


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_ROOT = PROJECT_ROOT / "refs"
DATABASE_PATH = PROJECT_ROOT / "reference_database.json"

MODEL_NAME = "Facenet512"
DETECTION_BACKEND = "retinaface"


def choose_face_from_image(
    image_path: Path,
    results: list[dict],
) -> dict | None:
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read image: {image_path}")
        return None

    preview = image.copy()

    for index, result in enumerate(results):
        area = result["facial_area"]

        x = area["x"]
        y = area["y"]
        w = area["w"]
        h = area["h"]

        cv2.rectangle(
            preview,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            preview,
            str(index + 1),
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

    window_name = f"Choose face: {image_path.name}"

    cv2.imshow(window_name, preview)
    cv2.waitKey(1)

    print(f"\nMultiple faces found in {image_path.name}")

    while True:
        choice = input(
            f"Choose face 1-{len(results)}, or S to skip: "
        ).strip()

        if choice.lower() == "s":
            cv2.destroyWindow(window_name)
            return None

        try:
            selected_index = int(choice) - 1
        except ValueError:
            print("Please enter a number or S.")
            continue

        if 0 <= selected_index < len(results):
            cv2.destroyWindow(window_name)
            return results[selected_index]

        print(f"Please enter a number from 1 to {len(results)}.")


def build_reference_database() -> dict[str, list[list[float]]]:
    database: dict[str, list[list[float]]] = {}

    for character_directory in REFERENCE_ROOT.iterdir():
        if not character_directory.is_dir():
            continue

        character_name = character_directory.name
        database[character_name] = []

        for image_path in character_directory.iterdir():
            if image_path.suffix.lower() not in {
                ".jpg",
                ".jpeg",
                ".png",
            }:
                continue

            print(f"\nProcessing {character_name}: {image_path.name}")

            try:
                results = DeepFace.represent(
                    img_path=str(image_path),
                    model_name=MODEL_NAME,
                    detector_backend=DETECTION_BACKEND,
                )
            except Exception as error:
                print(f"Could not process {image_path.name}: {error}")
                continue

            if not results:
                print(f"No faces found in {image_path.name}")
                continue

            if len(results) == 1:
                selected_face = results[0]
            else:
                selected_face = choose_face_from_image(
                    image_path,
                    results,
                )

            if selected_face is None:
                print(f"Skipping {image_path.name}")
                continue

            embedding = selected_face["embedding"]
            database[character_name].append(embedding)

        if not database[character_name]:
            print(
                f"Warning: no usable references found for "
                f"{character_name}"
            )

    return database


def load_reference_database() -> dict[str, list[list[float]]]:
    with DATABASE_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_reference_database(
    database: dict[str, list[list[float]]],
) -> None:
    with DATABASE_PATH.open("w", encoding="utf-8") as file:
        json.dump(database, file, indent=4)


def main() -> None:
    if not REFERENCE_ROOT.exists():
        raise FileNotFoundError(
            f"Reference directory not found: {REFERENCE_ROOT}"
        )

    if DATABASE_PATH.exists():
        print("Loading existing reference database...")
        database = load_reference_database()
    else:
        print("Building reference database...")
        database = build_reference_database()
        save_reference_database(database)
        print(f"\nSaved database to: {DATABASE_PATH}")

    print("\nReference database complete:")

    for character_name, embeddings in database.items():
        print(f"{character_name}: {len(embeddings)} embeddings")


if __name__ == "__main__":
    main()
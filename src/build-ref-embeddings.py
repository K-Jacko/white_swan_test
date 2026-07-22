from pathlib import Path
from deepface import DeepFace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_ROOT = PROJECT_ROOT / "refs"

MODEL_NAME = "Facenet512"
DETECTION_BACKEND = "retinaface"

def build_reference_database() -> dict[str, list[list[float]]]:
    database: dict[str, list[list[float]]] = {}

    for character_dictionary in REFERENCE_ROOT.iterdir():
        if not character_dictionary.is_dir():
            continue

        character_name = character_dictionary.name
        database[character_name] = []

        for image_path in character_dictionary.iterdir():
            if image_path.suffix.lower() not in {".jpg", ".png", ".jpeg"}:
                continue

            print(f"Processing {character_name}: {image_path}")

            results = DeepFace.represent(
                img_path = str(image_path),
                model_name = MODEL_NAME,
                detector_backend = DETECTION_BACKEND
            )

            if len(results) != 1:
                print(
                    f"Skipping {image_path.name}:"
                    f"expected 1 face, found {len(results)}"
                )
                continue

            embedding = results[0]["embedding"]
            database[character_name].append(embedding)

    return database

def main() -> None:
    if not REFERENCE_ROOT.exists():
        raise FileNotFoundError(
            f"Reference directory not found: {REFERENCE_ROOT}"
        )
    database = build_reference_database()

    print("\nReference database complete:")

    for character_name, embeddings in database.items():
        print(f"{character_name}: {len(embeddings)} embeddings")

if __name__ == "__main__":
    main()
from deepface import DeepFace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_PATH = PROJECT_ROOT / "refs" / "harry-potter" / "harry1.png"

def main() -> None:
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    result = DeepFace.represent(
        img_path = str(IMAGE_PATH),
        detector_backend = "retinaface",
        model_name = "Facenet512"
    )

    print(type(result))
    print(f"Faces detected: {len(result)}")

    for index, face in enumerate(result):
        print(f"\nFace {index + 1}")
        print(face.keys())
        print("Facial area:", face["facial_area"])
        print("Confidence:", face["face_confidence"])
        print("Embedding length:", len(face["embedding"]))

if __name__ == "__main__":
    main()
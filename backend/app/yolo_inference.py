import argparse
import importlib
import json


def normalize_box(box, page_width: int, page_height: int) -> list[float]:
    x0, y0, x1, y1 = [float(value) for value in box]
    x0 = max(0.0, min(float(page_width), x0))
    y0 = max(0.0, min(float(page_height), y0))
    x1 = max(0.0, min(float(page_width), x1))
    y1 = max(0.0, min(float(page_height), y1))
    return [
        x0 / page_width,
        y0 / page_height,
        x1 / page_width,
        y1 / page_height,
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()

    model = importlib.import_module("ultralytics").YOLO(args.checkpoint)
    results = model.predict(
        args.source,
        conf=args.confidence,
        device="cpu",
        verbose=False,
    )
    detections = []
    for result in results:
        page_width = int(result.orig_shape[1])
        page_height = int(result.orig_shape[0])
        if result.boxes is None:
            continue
        for box in result.boxes:
            class_id = int(box.cls.item())
            names = model.names
            label = names.get(class_id, f"class_{class_id}") if isinstance(names, dict) else names[class_id]
            detections.append({
                "label": str(label),
                "confidence": round(float(box.conf.item()), 6),
                "bbox": normalize_box(box.xyxy[0].tolist(), page_width, page_height),
            })

    print(json.dumps({
        "status": "completed",
        "detections": detections,
    }))


if __name__ == "__main__":
    main()

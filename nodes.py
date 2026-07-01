import json
import os

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

import folder_paths


MODEL_CACHE = {}
SORT_FIELDS = ("x1", "center_x", "x2", "y1", "center_y", "y2", "area", "confidence")


def resolve_model_path(model_path):
    model_path = os.path.expanduser(str(model_path).strip())
    candidates = []

    if os.path.isabs(model_path):
        candidates.append(model_path)
    else:
        candidates.extend(
            [
                os.path.join(folder_paths.models_dir, "ultralytics", model_path),
                os.path.join(folder_paths.models_dir, model_path),
                os.path.abspath(model_path),
            ]
        )

    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.realpath(candidate)

    checked = "\n".join(f"  - {candidate}" for candidate in candidates)
    raise FileNotFoundError(f"YOLO model file not found for '{model_path}'. Checked:\n{checked}")


def get_model(resolved_path):
    model = MODEL_CACHE.get(resolved_path)
    if model is None:
        model = YOLO(resolved_path)
        MODEL_CACHE[resolved_path] = model
    return model


def model_names(model):
    names = getattr(model, "names", {}) or {}
    if isinstance(names, list):
        return {idx: name for idx, name in enumerate(names)}
    return {int(idx): name for idx, name in names.items()}


def parse_class_filter(class_filter, names):
    text = str(class_filter).strip()
    if not text:
        return None

    name_to_id = {str(name).lower(): class_id for class_id, name in names.items()}
    class_ids = []

    for raw_part in text.split(","):
        part = raw_part.strip()
        if not part:
            continue

        try:
            class_ids.append(int(part))
            continue
        except ValueError:
            pass

        class_id = name_to_id.get(part.lower())
        if class_id is None:
            print(f"[YOLO BBox Coordinates] Warning: class '{part}' was not found in model names.")
            continue
        class_ids.append(class_id)

    if not class_ids:
        return []

    return sorted(set(class_ids))


def image_to_uint8(image, image_index):
    img = image[image_index].detach().cpu().numpy()
    img = np.clip(img, 0.0, 1.0)
    return (img * 255.0).round().astype(np.uint8)


def make_box(index, xyxy, confidence, class_id, names, image_width, image_height):
    x1, y1, x2, y2 = [int(round(float(v))) for v in xyxy]
    x1 = max(0, min(image_width, x1))
    x2 = max(0, min(image_width, x2))
    y1 = max(0, min(image_height, y1))
    y2 = max(0, min(image_height, y2))
    width = max(0, x2 - x1)
    height = max(0, y2 - y1)
    center_x = x1 + width / 2
    center_y = y1 + height / 2

    return {
        "index": index,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "width": width,
        "height": height,
        "center_x": center_x,
        "center_y": center_y,
        "area": width * height,
        "confidence": round(float(confidence), 6),
        "class_id": int(class_id),
        "label": str(names.get(int(class_id), int(class_id))),
    }


def sort_boxes(boxes, sort_by, sort_order):
    reverse = sort_order == "descending"
    return sorted(boxes, key=lambda box: box[sort_by], reverse=reverse)


def draw_boxes(img_uint8, boxes):
    pil_image = Image.fromarray(img_uint8.copy(), mode="RGB")
    draw = ImageDraw.Draw(pil_image)
    font = ImageFont.load_default()

    for box in boxes:
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
        text = f'{box["index"]}: {box["label"]} {box["confidence"]:.2f}'
        draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 0), width=3)

        if hasattr(draw, "textbbox"):
            tx1, ty1, tx2, ty2 = draw.textbbox((x1, y1), text, font=font)
            text_width, text_height = tx2 - tx1, ty2 - ty1
        else:
            text_width, text_height = draw.textsize(text, font=font)

        text_y = max(0, y1 - text_height - 4)
        draw.rectangle((x1, text_y, x1 + text_width + 4, text_y + text_height + 4), fill=(255, 0, 0))
        draw.text((x1 + 2, text_y + 2), text, fill=(255, 255, 255), font=font)

    return np.asarray(pil_image).astype(np.float32) / 255.0


def empty_selected():
    return {
        "image_index": 0,
        "index": -1,
        "x1": 0,
        "y1": 0,
        "x2": 0,
        "y2": 0,
        "width": 0,
        "height": 0,
        "center_x": 0.0,
        "center_y": 0.0,
        "area": 0,
        "confidence": 0.0,
        "class_id": -1,
        "label": "",
    }


class YOLOBBoxCoordinates:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model_path": ("STRING", {"default": "bbox/yolo11m.pt"}),
                "class_filter": ("STRING", {"default": "person"}),
                "conf": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01}),
                "iou": ("FLOAT", {"default": 0.70, "min": 0.0, "max": 1.0, "step": 0.01}),
                "imgsz": ("INT", {"default": 640, "min": 32, "max": 4096, "step": 32}),
                "device": ("STRING", {"default": "cuda:0"}),
                "half": ("BOOLEAN", {"default": False}),
                "sort_by": (SORT_FIELDS,),
                "sort_order": (("ascending", "descending"),),
                "selected_index": ("INT", {"default": 0, "min": 0, "max": 100000}),
                "max_boxes_json": ("INT", {"default": 50, "min": 0, "max": 100000}),
            }
        }

    RETURN_TYPES = (
        "IMAGE",
        "STRING",
        "INT",
        "INT",
        "INT",
        "INT",
        "INT",
        "INT",
        "FLOAT",
        "FLOAT",
        "FLOAT",
        "STRING",
        "INT",
        "INT",
    )
    RETURN_NAMES = (
        "annotated_image",
        "bbox_json",
        "x1",
        "y1",
        "x2",
        "y2",
        "width",
        "height",
        "center_x",
        "center_y",
        "confidence",
        "label",
        "class_id",
        "box_count",
    )
    FUNCTION = "detect"
    CATEGORY = "YOLO/coordinates"

    def detect(
        self,
        image,
        model_path,
        class_filter,
        conf,
        iou,
        imgsz,
        device,
        half,
        sort_by,
        sort_order,
        selected_index,
        max_boxes_json,
    ):
        resolved_path = resolve_model_path(model_path)
        model = get_model(resolved_path)
        names = model_names(model)
        class_ids = parse_class_filter(class_filter, names)

        annotated_images = []
        image_entries = []
        first_image_selected = empty_selected()
        first_image_box_count = 0

        batch_size = int(image.shape[0])
        for image_index in range(batch_size):
            img_uint8 = image_to_uint8(image, image_index)
            image_height, image_width = img_uint8.shape[:2]

            boxes = []
            if class_ids != []:
                results = model.predict(
                    source=img_uint8,
                    conf=float(conf),
                    iou=float(iou),
                    imgsz=int(imgsz),
                    device=str(device).strip() or None,
                    half=bool(half),
                    classes=class_ids,
                    verbose=False,
                )
                result = results[0] if results else None
                result_boxes = getattr(result, "boxes", None)

                if result_boxes is not None and len(result_boxes) > 0:
                    xyxys = result_boxes.xyxy.detach().cpu().numpy()
                    confidences = result_boxes.conf.detach().cpu().numpy()
                    class_values = result_boxes.cls.detach().cpu().numpy()

                    boxes = [
                        make_box(idx, xyxy, confidence, class_id, names, image_width, image_height)
                        for idx, (xyxy, confidence, class_id) in enumerate(zip(xyxys, confidences, class_values))
                    ]

            sorted_boxes = sort_boxes(boxes, sort_by, sort_order)
            for idx, box in enumerate(sorted_boxes):
                box["index"] = idx

            selected = sorted_boxes[selected_index] if selected_index < len(sorted_boxes) else empty_selected()
            selected = {**selected, "image_index": image_index}

            if image_index == 0:
                first_image_box_count = len(sorted_boxes)
                first_image_selected = selected

            json_boxes = sorted_boxes if max_boxes_json == 0 else sorted_boxes[: int(max_boxes_json)]
            image_entries.append(
                {
                    "image_index": image_index,
                    "image_width": image_width,
                    "image_height": image_height,
                    "box_count": len(sorted_boxes),
                    "boxes": json_boxes,
                }
            )
            annotated_images.append(draw_boxes(img_uint8, sorted_boxes))

        bbox_data = {"images": image_entries, "selected": first_image_selected}
        bbox_json = json.dumps(bbox_data, indent=2)
        annotated = torch.from_numpy(np.stack(annotated_images, axis=0)).to(device=image.device, dtype=torch.float32)

        return (
            annotated,
            bbox_json,
            int(first_image_selected["x1"]),
            int(first_image_selected["y1"]),
            int(first_image_selected["x2"]),
            int(first_image_selected["y2"]),
            int(first_image_selected["width"]),
            int(first_image_selected["height"]),
            float(first_image_selected["center_x"]),
            float(first_image_selected["center_y"]),
            float(first_image_selected["confidence"]),
            str(first_image_selected["label"]),
            int(first_image_selected["class_id"]),
            int(first_image_box_count),
        )


NODE_CLASS_MAPPINGS = {
    "YOLOBBoxCoordinates": YOLOBBoxCoordinates,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "YOLOBBoxCoordinates": "YOLO BBox Coordinates",
}

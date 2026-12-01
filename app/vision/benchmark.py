"""Dataset holdout benchmark evaluator for the custom traffic detector."""

from pathlib import Path

import cv2

from app.config import BENCHMARK_TEST_DIR
from app.vision.associator import box_iou
from app.vision.models_loader import INFERENCE_LOCK, get_custom_traffic_model
from app.vision.pipeline_common import get_proc_hook


def run_dataset_benchmark(
    test_dir: str | Path = BENCHMARK_TEST_DIR,
    *,
    conf: float = 0.35,
    iou_thresh: float = 0.45,
    max_images: int | None = None,
) -> dict:
    """Evaluate custom traffic detector against YOLO-format ground truth."""
    root = Path(test_dir)
    img_dir = root / "images"
    lbl_dir = root / "labels"
    images = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if max_images is not None:
        images = images[:max_images]
    if not images:
        raise FileNotFoundError(f"No benchmark images found in {img_dir}")

    model = get_proc_hook("get_custom_traffic_model", get_custom_traffic_model)()
    class_stats: dict[str, dict[str, int]] = {
        str(name): {"tp": 0, "fp": 0, "fn": 0} for name in model.names.values()
    }

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        gt_boxes: list[tuple[int, list[float]]] = []
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = [float(x) for x in parts[1:]]
                gt_boxes.append(
                    (
                        cid,
                        [
                            (xc - bw / 2) * iw,
                            (yc - bh / 2) * ih,
                            (xc + bw / 2) * iw,
                            (yc + bh / 2) * ih,
                        ],
                    )
                )

        with INFERENCE_LOCK:
            pred = model(img, conf=conf, verbose=False)[0]
        preds: list[tuple[int, float, list[float]]] = []
        if pred.boxes is not None and len(pred.boxes) > 0:
            for b, cid, cf in zip(
                pred.boxes.xyxy.cpu().numpy(),
                pred.boxes.cls.cpu().numpy().astype(int),
                pred.boxes.conf.cpu().numpy(),
            ):
                preds.append((int(cid), float(cf), [float(x) for x in b]))
        preds.sort(key=lambda x: x[1], reverse=True)

        matched_gt: set[int] = set()
        for p_cid, _p_conf, p_box in preds:
            cname = str(model.names.get(p_cid, p_cid))
            best_iou = 0.0
            best_idx = -1
            for g_idx, (g_cid, g_box) in enumerate(gt_boxes):
                if g_idx in matched_gt or g_cid != p_cid:
                    continue
                iou = box_iou(p_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = g_idx
            if best_idx >= 0 and best_iou >= iou_thresh:
                matched_gt.add(best_idx)
                class_stats.setdefault(cname, {"tp": 0, "fp": 0, "fn": 0})["tp"] += 1
            else:
                class_stats.setdefault(cname, {"tp": 0, "fp": 0, "fn": 0})["fp"] += 1

        for g_idx, (g_cid, _g_box) in enumerate(gt_boxes):
            if g_idx not in matched_gt:
                cname = str(model.names.get(g_cid, g_cid))
                class_stats.setdefault(cname, {"tp": 0, "fp": 0, "fn": 0})["fn"] += 1

    tp = sum(s["tp"] for s in class_stats.values())
    fp = sum(s["fp"] for s in class_stats.values())
    fn = sum(s["fn"] for s in class_stats.values())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    per_class = {}
    for cname, st in class_stats.items():
        ctp, cfp, cfn = st["tp"], st["fp"], st["fn"]
        cp = ctp / (ctp + cfp) if (ctp + cfp) > 0 else 0.0
        cr = ctp / (ctp + cfn) if (ctp + cfn) > 0 else 0.0
        cf1 = (2 * cp * cr / (cp + cr)) if (cp + cr) > 0 else 0.0
        per_class[cname] = {
            "precision": round(cp, 4),
            "recall": round(cr, 4),
            "f1": round(cf1, 4),
            "tp": ctp,
            "fp": cfp,
            "fn": cfn,
        }

    return {
        "images_evaluated": len(images),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "per_class": per_class,
    }

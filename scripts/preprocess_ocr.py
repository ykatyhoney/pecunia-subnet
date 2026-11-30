"""Run PaddleOCR-VL-1.6 over a pool's page images and store the OCR text the model is given.

Perception is fixed for everyone. The pool owner runs this once, on one
reference setup, and the OCR is stored with the pool; validators and miners only read it, because
OCR output differs slightly across hardware. For every page it writes ocr/<document_id>_p<n>.json
in the normalised form pecunia.prompt reads ({"engine", "width", "height", "blocks": [{"label",
"bbox", "text"}]}, blocks in reading order), and records the paths in the manifest's ocr_paths.

  python scripts/preprocess_ocr.py --manifest <pool>/manifests/<name>.jsonl \
      --vl-model-dir /models/PaddleOCR-VL-1.6 --layout-model-dir /models/PP-DocLayoutV3 \
      [--server-url http://127.0.0.1:8118/v1]

Use its own virtual environment: paddlepaddle-gpu 3.3.1 (cu126, from paddlepaddle.org.cn),
paddleocr[doc-parser] 3.7.0 and paddlex 3.7.2. Download the models first, at pinned revisions:
  PaddlePaddle/PaddleOCR-VL-1.6  c5630abae1d940eafe0697512a0325494b02ab42
  PaddlePaddle/PP-DocLayoutV3    241f8bdfc77a7c7bee915a5057aaee58c235a8d3
The built-in backend reads one block at a time; --server-url points at a PaddleOCR-VL vLLM
server, which is much faster for large pools.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ENGINE = "PaddleOCR-VL-1.6"
# Every prediction setting is fixed here, so the OCR does not depend on library defaults.
PREDICT = {"layout_threshold": 0.3, "layout_nms": True, "layout_unclip_ratio": [1.0, 1.0], "layout_shape_mode": "auto",
           "min_pixels": 112_896, "max_pixels": 1_003_520, "max_new_tokens": 4096}


def load_bgr(path: Path) -> np.ndarray:
    """The page as PaddleOCR expects it: EXIF rotation applied, transparency flattened onto white, BGR order.
    Keep in step with pecunia.prompt.load_image, so the OCR and the model see the same page."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode in ("RGBA", "LA", "P", "PA"):
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image.convert("RGBA"))
        rgb = np.asarray(image.convert("RGB"))
    return np.ascontiguousarray(rgb[:, :, ::-1])


def normalise(result) -> dict:
    page = result.json["res"]
    return {"engine": ENGINE, "width": page["width"], "height": page["height"],
            "blocks": [{"label": b["block_label"], "bbox": b["block_bbox"], "text": b["block_content"]}
                       for b in page["parsing_res_list"]]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", required=True, help="manifest .jsonl of the pool; its ocr_paths are updated")
    parser.add_argument("--root", help="pool root (default: two levels above the manifest)")
    parser.add_argument("--vl-model-dir", required=True)
    parser.add_argument("--layout-model-dir", required=True)
    parser.add_argument("--server-url", help="PaddleOCR-VL vLLM server, e.g. http://127.0.0.1:8118/v1")
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--force", action="store_true", help="redo pages that already have OCR")
    args = parser.parse_args(argv)

    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")  # read when paddleocr is imported
    from paddleocr import PaddleOCRVL

    manifest = Path(args.manifest)
    pool = Path(args.root) if args.root else manifest.resolve().parent.parent
    (pool / "ocr").mkdir(exist_ok=True)
    server = {"vl_rec_backend": "vllm-server", "vl_rec_server_url": args.server_url,
              "vl_rec_max_concurrency": 32} if args.server_url else {}
    pipeline = PaddleOCRVL(
        pipeline_version="v1.6", layout_detection_model_dir=args.layout_model_dir, vl_rec_model_dir=args.vl_model_dir,
        use_doc_orientation_classify=False, use_doc_unwarping=False, use_layout_detection=True,
        use_chart_recognition=False, use_seal_recognition=False, use_ocr_for_image_block=False,
        format_block_content=False, merge_layout_blocks=True, markdown_ignore_labels=[], device=args.device, **server)

    entries = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]

    def save():  # after every document, so a crash keeps the work already done
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries), encoding="utf-8")
        tmp.replace(manifest)

    done, failed = 0, 0
    for entry in entries:
        if entry["ocr_paths"] and not args.force:
            continue
        try:
            # The id names the files: one with a path separator in it would write outside ocr/.
            if not isinstance(entry["document_id"], str) or re.search(r"[/\\\0]", entry["document_id"]):
                raise ValueError("the document id cannot name a file: it holds a path separator")
            results = pipeline.predict([load_bgr(pool / p) for p in entry["page_paths"]], **PREDICT)
            if len(results) != len(entry["page_paths"]):
                raise RuntimeError(f"{len(results)} OCR results for {len(entry['page_paths'])} pages")
            paths = []
            for n, page in enumerate(normalise(result) for result in results):
                path = f"ocr/{entry['document_id']}_p{n + 1}.json"
                (pool / path).write_text(json.dumps(page, ensure_ascii=False) + "\n", encoding="utf-8")
                paths.append(path)
        except Exception as exc:  # one bad page must not stop the pool; run again later to retry it
            failed += 1
            print(f"{entry['document_id']!r}: failed: {exc}", flush=True)
            continue
        entry["ocr_paths"] = paths
        save()
        done += 1
        print(f"{entry['document_id']}: {len(paths)} pages", flush=True)

    pipeline.close()
    print(f"{done} documents processed, {failed} failed; {manifest} updated")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

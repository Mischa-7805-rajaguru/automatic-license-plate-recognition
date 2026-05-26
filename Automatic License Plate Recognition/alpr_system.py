"""
AI-Based Automatic License Plate Recognition (ALPR) System
Uses YOLOv8 for plate detection + EasyOCR for character recognition
"""

import cv2
import numpy as np
import easyocr
import re
import os
import time
from pathlib import Path

# Optional: Use ultralytics YOLO for plate detection
# pip install ultralytics easyocr opencv-python


# ─────────────────────────────────────────────
# 1. IMAGE PREPROCESSING
# ─────────────────────────────────────────────

def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Enhance image for better OCR accuracy."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Resize for consistency
    scale = 2.0
    resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Denoise
    denoised = cv2.fastNlMeansDenoising(resized, h=10)

    # Adaptive thresholding for different lighting
    thresh = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    # Morphological operations to clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    return cleaned


# ─────────────────────────────────────────────
# 2. LICENSE PLATE DETECTOR (OpenCV Fallback)
# ─────────────────────────────────────────────

class PlateDetectorOpenCV:
    """
    Traditional OpenCV-based plate detector using contours.
    Use this if you don't have a YOLO model.
    """

    def detect(self, image: np.ndarray) -> list[np.ndarray]:
        """Returns list of cropped plate regions."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.bilateralFilter(gray, 11, 17, 17)
        edges = cv2.Canny(blur, 30, 200)

        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

        plates = []
        for c in contours:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.018 * peri, True)

            # License plates are roughly rectangular (4 corners)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                aspect_ratio = w / h

                # License plate aspect ratio typically between 2:1 and 5:1
                if 2.0 <= aspect_ratio <= 5.5 and w > 100:
                    plate_crop = image[y:y+h, x:x+w]
                    plates.append({
                        "crop": plate_crop,
                        "bbox": (x, y, w, h)
                    })

        return plates


# ─────────────────────────────────────────────
# 3. LICENSE PLATE DETECTOR (YOLO-based)
# ─────────────────────────────────────────────

class PlateDetectorYOLO:
    """
    Deep learning detector using YOLOv8.
    More accurate than OpenCV contours.

    Install: pip install ultralytics
    Model:   ultralytics/assets or custom-trained on license plates
    """

    def __init__(self, model_path: str = "yolov8n.pt"):
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self.available = True
            print(f"[YOLO] Loaded model: {model_path}")
        except ImportError:
            print("[YOLO] ultralytics not installed. Falling back to OpenCV.")
            self.available = False

    def detect(self, image: np.ndarray) -> list[dict]:
        if not self.available:
            return []

        results = self.model(image, verbose=False)
        plates = []

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])

                if conf > 0.5:
                    crop = image[y1:y2, x1:x2]
                    plates.append({
                        "crop": crop,
                        "bbox": (x1, y1, x2 - x1, y2 - y1),
                        "confidence": conf
                    })

        return plates


# ─────────────────────────────────────────────
# 4. OCR ENGINE
# ─────────────────────────────────────────────

class LicensePlateOCR:
    """
    Uses EasyOCR for text recognition on detected plate regions.
    Supports 80+ languages, works well for alphanumeric plates.
    """

    def __init__(self, languages: list[str] = ["en"]):
        print("[OCR] Initializing EasyOCR reader...")
        self.reader = easyocr.Reader(languages, gpu=False)
        print("[OCR] Ready.")

    def read(self, plate_image: np.ndarray) -> list[dict]:
        """
        Run OCR on a plate crop.
        Returns list of: { text, confidence, bbox }
        """
        preprocessed = preprocess_image(plate_image)

        results = self.reader.readtext(
            preprocessed,
            detail=1,
            paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789- "
        )

        parsed = []
        for (bbox, text, conf) in results:
            text_clean = text.upper().strip().replace(" ", "")
            if len(text_clean) >= 3 and conf > 0.3:
                parsed.append({
                    "text": text_clean,
                    "confidence": round(conf, 3),
                    "bbox": bbox
                })

        return parsed


# ─────────────────────────────────────────────
# 5. PLATE TEXT VALIDATOR
# ─────────────────────────────────────────────

PLATE_PATTERNS = {
    "India":       r"^[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}$",
    "US Generic":  r"^[A-Z0-9]{5,8}$",
    "UK":          r"^[A-Z]{2}\d{2}[A-Z]{3}$",
    "Germany":     r"^[A-Z]{1,3}-[A-Z]{1,2}\d{1,4}$",
    "Generic":     r"^[A-Z0-9\-]{4,10}$",
}

def validate_plate(text: str) -> dict:
    """Check if extracted text matches known plate formats."""
    text = text.upper().replace(" ", "").replace(".", "")

    for country, pattern in PLATE_PATTERNS.items():
        if re.match(pattern, text):
            return {"valid": True, "format": country, "plate": text}

    return {"valid": False, "format": "Unknown", "plate": text}


# ─────────────────────────────────────────────
# 6. MAIN ALPR PIPELINE
# ─────────────────────────────────────────────

class ALPRSystem:
    """
    Full ALPR Pipeline:
    Image → Detect Plate → OCR → Validate → Result
    """

    def __init__(self, use_yolo: bool = False, yolo_model: str = "yolov8n.pt"):
        self.ocr = LicensePlateOCR()

        if use_yolo:
            detector = PlateDetectorYOLO(yolo_model)
            if detector.available:
                self.detector = detector
            else:
                self.detector = PlateDetectorOpenCV()
        else:
            self.detector = PlateDetectorOpenCV()

    def process_image(self, image_path: str, save_annotated: bool = True) -> list[dict]:
        """
        Process a single image and return detected plates.
        """
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not load image: {image_path}")

        print(f"\n[ALPR] Processing: {image_path}")
        start = time.time()

        # Step 1: Detect plate regions
        detections = self.detector.detect(image)
        print(f"[ALPR] Found {len(detections)} potential plate region(s)")

        results = []

        for i, det in enumerate(detections):
            crop = det["crop"]
            bbox = det["bbox"]

            # Step 2: OCR on each region
            ocr_results = self.ocr.read(crop)

            if not ocr_results:
                continue

            # Step 3: Pick best OCR result
            best = max(ocr_results, key=lambda x: x["confidence"])

            # Step 4: Validate
            validation = validate_plate(best["text"])

            result = {
                "plate_number": best["text"],
                "confidence": best["confidence"],
                "valid": validation["valid"],
                "format": validation["format"],
                "bbox": bbox,
            }

            results.append(result)
            print(f"  → Plate #{i+1}: {best['text']}  (conf: {best['confidence']:.2f}, format: {validation['format']})")

            # Annotate image
            if save_annotated:
                x, y, w, h = bbox
                color = (0, 255, 0) if validation["valid"] else (0, 165, 255)
                cv2.rectangle(image, (x, y), (x+w, y+h), color, 2)
                cv2.putText(image, best["text"], (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        elapsed = time.time() - start
        print(f"[ALPR] Done in {elapsed:.2f}s")

        # Save annotated image
        if save_annotated:
            out_path = str(Path(image_path).stem) + "_annotated.jpg"
            cv2.imwrite(out_path, image)
            print(f"[ALPR] Annotated image saved: {out_path}")

        return results

    def process_video(self, video_path: str, output_path: str = "output.avi",
                       frame_skip: int = 5) -> list[dict]:
        """
        Process a video file, analyzing every N frames.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        all_results = []
        frame_num = 0
        seen_plates = set()

        print(f"\n[ALPR] Processing video: {video_path}")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_num % frame_skip == 0:
                detections = self.detector.detect(frame)

                for det in detections:
                    ocr_results = self.ocr.read(det["crop"])
                    if not ocr_results:
                        continue

                    best = max(ocr_results, key=lambda x: x["confidence"])
                    validation = validate_plate(best["text"])
                    plate_text = best["text"]

                    x, y, ww, hh = det["bbox"]
                    color = (0, 255, 0) if validation["valid"] else (0, 165, 255)
                    cv2.rectangle(frame, (x, y), (x+ww, y+hh), color, 2)
                    cv2.putText(frame, plate_text, (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                    if plate_text not in seen_plates:
                        seen_plates.add(plate_text)
                        all_results.append({
                            "plate": plate_text,
                            "frame": frame_num,
                            "confidence": best["confidence"],
                            "valid": validation["valid"]
                        })
                        print(f"  Frame {frame_num}: {plate_text}")

            out.write(frame)
            frame_num += 1

        cap.release()
        out.release()
        print(f"[ALPR] Video saved: {output_path}")
        print(f"[ALPR] Unique plates found: {len(seen_plates)}")
        return all_results

    def process_webcam(self, camera_id: int = 0):
        """
        Live webcam ALPR — press 'q' to quit.
        """
        cap = cv2.VideoCapture(camera_id)
        print("\n[ALPR] Live webcam mode. Press 'q' to quit.")

        frame_num = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_num % 10 == 0:  # Process every 10th frame
                detections = self.detector.detect(frame)
                for det in detections:
                    ocr_results = self.ocr.read(det["crop"])
                    if not ocr_results:
                        continue
                    best = max(ocr_results, key=lambda x: x["confidence"])
                    x, y, w, h = det["bbox"]
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(frame, best["text"], (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow("ALPR - Live", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            frame_num += 1

        cap.release()
        cv2.destroyAllWindows()


# ─────────────────────────────────────────────
# 7. DEMO / ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Initialize the ALPR system
    # Set use_yolo=True if you have ultralytics installed
    alpr = ALPRSystem(use_yolo=False)

    # ── Option A: Process a single image ──
    # results = alpr.process_image("car.jpg")
    # for r in results:
    #     print(r)

    # ── Option B: Process a video ──
    # results = alpr.process_video("traffic.mp4", frame_skip=10)

    # ── Option C: Live webcam ──
    # alpr.process_webcam(camera_id=0)

    # ── Demo: Simulate on a generated test image ──
    print("\n[DEMO] Creating a synthetic test plate image...")
    test_img = np.ones((100, 300, 3), dtype=np.uint8) * 220
    cv2.rectangle(test_img, (5, 5), (295, 95), (0, 0, 0), 3)
    cv2.putText(test_img, "MH12AB1234", (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    cv2.imwrite("test_plate.jpg", test_img)

    results = alpr.process_image("test_plate.jpg")
    print("\n[RESULT SUMMARY]")
    for r in results:
        print(f"  Plate    : {r['plate_number']}")
        print(f"  Confidence: {r['confidence']}")
        print(f"  Valid    : {r['valid']}")
        print(f"  Format   : {r['format']}")

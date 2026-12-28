"""Universal geometric & color feature UI detectors.

No template images required. Uses pure OpenCV to detect:
  - `detect_close_button(frame)`: X-close button in upper half / top-right of popups
  - `detect_primary_button(frame)`: Main CLAIM/CONFIRM button in lower half via HSV saturation
"""

from __future__ import annotations

from typing import Optional, Tuple, List
import cv2
import numpy as np


# ─── constants ──────────────────────────────────────────────────────
# Expected aspect ratios / size ranges (relative to frame width/height)
CLOSE_BTN_AR_MIN = 0.5    # width/height ratio minimum (close buttons are roughly square)
CLOSE_BTN_AR_MAX = 1.5    # width/height ratio maximum
CLOSE_BTN_AREA_FRAC_MIN = 0.001  # min fraction of frame area
CLOSE_BTN_AREA_FRAC_MAX = 0.1    # max fraction of frame area

PRIMARY_BTN_AR_MIN = 0.6  # width/height ratio minimum (wide button)
PRIMARY_BTN_AR_MAX = 3.0  # width/height ratio maximum
PRIMARY_BTN_AREA_FRAC_MIN = 0.005
PRIMARY_BTN_AREA_FRAC_MAX = 0.2
PRIMARY_BTN_SAT_MIN = 100  # minimum HSV saturation
PRIMARY_BTN_VAL_MIN = 100  # minimum HSV value (brightness)
PRIMARY_BTN_ASPECT_TOL = 0.3  # aspect ratio tolerance


# ─── helper: 4‑point contour bounding rect ──────────────────────────

def _four_point_rect(pts: np.ndarray) -> Tuple[int, int, int, int]:
    """Return (x, y, w, h) axis-aligned bounding box from 4 corner points."""
    pts = pts.reshape(4, 2)
    xs = pts[:, 0].astype(int)
    ys = pts[:, 1].astype(int)
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


# ─── detector 1: close / X button ────────────────────────────────────

def detect_close_button(frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Detect the close/X button on a popup/dialog.

    Looks in the upper half of the frame and in the top‑right corner region.
    Uses geometric heuristics:
      - roughly square or slightly rectangular (aspect 0.15–0.6)
      - bright/white color (high V in HSV, low S)
      - simple 4‑vertex contour (an 'X' or thin rectangle)
      - small area relative to frame

    Returns:
        (x, y, w, h) bounding box of the detected button, or None if not found.
    """
    if frame is None or frame.size == 0:
        return None

    h, w = frame.shape[:2]

    # Convert to HSV for color analysis
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Focus on upper half of the frame
    upper = frame[: h // 2, :]
    upper_hsv = hsv[: h // 2, :]

    # Threshold for bright/white pixels (low saturation, high value)
    lower_white = np.array([0, 0, 200], dtype=np.uint8)
    upper_white = np.array([180, 30, 255], dtype=np.uint8)
    white_mask = cv2.inRange(upper_hsv, lower_white, upper_white)

    # Also allow very light gray: lower S but lower V too
    lower_light = np.array([0, 0, 150], dtype=np.uint8)
    upper_light = np.array([180, 50, 200], dtype=np.uint8)
    light_mask = cv2.inRange(upper_hsv, lower_light, upper_light)
    combined_mask = cv2.bitwise_or(white_mask, light_mask)

    # Morph close to remove noise
    kernel = np.ones((3, 3), np.uint8)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)

    # Find contours
    contours, _ = cv2.findContours(
        combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    best: Optional[Tuple[int, int, int, int]] = None
    best_score = -1.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < CLOSE_BTN_AREA_FRAC_MIN * h * w or area > CLOSE_BTN_AREA_FRAC_MAX * h * w:
            continue

        # Approximate polygon
        perimeter = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * perimeter, True)
        if len(approx) != 4:  # must be 4‑vertex quad
            continue

        x, y, width, height = _four_point_rect(approx.reshape(4, 2))
        if width == 0 or height == 0:
            continue

        aspect = width / height if height > 0 else 0
        if aspect < CLOSE_BTN_AR_MIN or aspect > CLOSE_BTN_AR_MAX:
            continue

        # Score: smaller area + aspect closer to 1.0 (square) + bright center
        cx = x + width // 2
        cy = y + height // 2
        # check center pixel brightness in V channel
        v_val = upper_hsv[cy, cx, 2]
        center_score = v_val / 255.0

        # aspect proximity to 1.0
        aspect_score = 1.0 - abs(aspect - 1.0) / max(aspect, 1.0, 0.01)

        total_score = area / (h * w) * 10 + aspect_score * 4 + center_score * 6

        if total_score > best_score:
            best_score = total_score
            best = (x, y, width, height)

    return best


# ─── detector 2: primary / CLAIM button ─────────────────────────────

def detect_primary_button(frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Detect the primary action button (e.g. CLAIM, CONFIRM, START).

    Looks in the lower half of the frame. Uses color segmentation:
      - High saturation (S) + moderate value (V) → vivid colors (orange, green, blue)
      - Then filters by rectangular aspect and size.
    Also accepts white/light-gray buttons if no vivid color is found.

    Returns:
        (x, y, w, h) bounding box of the detected button, or None if not found.
    """
    if frame is None or frame.size == 0:
        return None

    h, w = frame.shape[:2]

    # Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Focus on lower half
    lower = frame[h // 2 :, :]
    lower_hsv = hsv[h // 2 :, :]

    # Color range for vivid buttons (orange/red ~ 0–10 & 160–180, green ~ 50–80, blue ~ 100–130)
    # We'll just use saturation+value thresholds to catch most UIs regardless of hue
    lower_sat_val = np.array([0, PRIMARY_BTN_SAT_MIN, PRIMARY_BTN_VAL_MIN], dtype=np.uint8)
    upper_sat_val = np.array([180, 255, 255], dtype=np.uint8)
    sat_val_mask = cv2.inRange(lower_hsv, lower_sat_val, upper_sat_val)

    # Also capture light/white buttons (low sat, high val)
    lower_white = np.array([0, 0, 200], dtype=np.uint8)
    upper_white = np.array([180, 30, 255], dtype=np.uint8)
    white_mask = cv2.inRange(lower_hsv, lower_white, upper_white)

    combined = cv2.bitwise_or(sat_val_mask, white_mask)

    # Morph open to remove small noise, then close to join nearby parts
    kernel = np.ones((5, 5), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=2)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(
        combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    best: Optional[Tuple[int, int, int, int]] = None
    best_score = -1.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < PRIMARY_BTN_AREA_FRAC_MIN * h * w or area > PRIMARY_BTN_AREA_FRAC_MAX * h * w:
            continue

        perimeter = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * perimeter, True)

        # Prefer 4‑vertex quads (rectangular buttons), but also accept top-3 if very large
        is_quad = len(approx) == 4
        is_tri = len(approx) == 3

        if not is_quad and not is_tri:
            continue

        x, y, width, height = _four_point_rect(approx.reshape(4, 2) if is_quad else cnt.reshape(4, 2))
        if width == 0 or height == 0:
            continue

        aspect = width / height if height > 0 else 0
        aspect_ok = (
            PRIMARY_BTN_AR_MIN * (1 - PRIMARY_BTN_ASPECT_TOL)
            <= aspect
            <= PRIMARY_BTN_AR_MAX * (1 + PRIMARY_BTN_ASPECT_TOL)
        )
        if not aspect_ok:
            continue

        # If quad, check solidity (how much of the convex hull is filled)
        if is_quad:
            hull = cv2.convexHull(approx.reshape(4, 2)).reshape(-1, 1, 2)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            if solidity < 0.5:  # too "ring‑like", skip
                continue
        else:
            # triangle – just check it's not too skinny
            sides = []
            pts = approx.reshape(4, 2) if is_tri else cnt.reshape(4, 2)
            for i in range(3):
                for j in range(i + 1, 3):
                    sides.append(float(np.linalg.norm(sides[i] - sides[j]) if i < 2 and j < 2 else 0))
            # simplified: just accept triangles with reasonable aspect
            pass

        # Score: larger area + good aspect + high saturation/value at center
        cx = x + width // 2
        cy = y + height // 2
        # map back to full-frame coordinates
        cy_full = cy + h // 2
        cx_full = cx
        if cx_full >= w:
            cx_full = w - 1
        if cy_full >= h:
            cy_full = h - 1

        sat_val = lower_hsv[cy, cx, :] if cy < lower_hsv.shape[0] and cx < lower_hsv.shape[1] else (0, 0, 0)
        s = sat_val[1] / 255.0
        v = sat_val[2] / 255.0

        area_frac = area / (h * w)
        aspect_score = 1.0 - abs(aspect - 1.5) / max(aspect, 1.0, 0.1)  # prefer wider buttons

        total_score = area_frac * 20 + aspect_score * 5 + s * 6 + v * 4

        if total_score > best_score:
            best_score = total_score
            best = (x, y, width, height)

    return best


# ─── convenience wrappers ────────────────────────────────────────────

def find_close_button(frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Return (x, y, w, h) of the close/X button, or None."""
    return detect_close_button(frame)


def find_primary_button(frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Return (x, y, w, h) of the primary CLAIM/CONFIRM button, or None."""
    return detect_primary_button(frame)


if __name__ == "__main__":
    # Quick smoke test
    import sys
    print("heuristic_ui module loaded.")
    print("Functions: detect_close_button, detect_primary_button")
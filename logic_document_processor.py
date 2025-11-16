import cv2
import numpy as np
import os

# --- Helper Functions for Perspective Transform (Unchanged) ---

def order_points(pts):
    """Orders the four points: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image, pts):
    """Applies a perspective transformation to the image based on four points"""
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped

def get_corrected_image(image):
    """Detects the document contour and returns the perspective-corrected image."""
    height, width = image.shape[:2]
    # Resize image for faster contour detection (aspect ratio preserved)
    ratio = height / 500.0
    resized = cv2.resize(image, (int(width / ratio), 500))

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    # Edge detection
    edged = cv2.Canny(gray, 75, 200)

    # Find contours and sort them by size (biggest first)
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    
    screenCnt = None
    
    # Loop over the contours to find the document shape (4-point polygon)
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)

        if len(approx) == 4:
            screenCnt = approx
            break

    orig = image.copy()
    if screenCnt is None:
        return orig # Return original if correction fails
    else:
        # Apply the perspective transform using the found 4 points
        pts = screenCnt.reshape(4, 2) * ratio
        warped = four_point_transform(orig, pts)
        return warped

# --- Main Document Scanner Logic ---

def apply_document_scanner(image_path, style="Automatic Document Crop & Enhance (Adobe Scan)"):
    """
    Performs image enhancement based on the selected style.
    :param image_path: Path to the original, un-processed image.
    :param style: The enhancement type string (from the menu options).
    :return: The processed OpenCV image object (numpy array).
    """
    image = cv2.imread(image_path)
    
    if image is None:
        raise ValueError(f"Could not read image for scanning: {image_path}")

    # 1. Get the perspective corrected image (or original if correction failed)
    corrected_image = get_corrected_image(image)

    # 2. Style Logic
    if style == "Automatic Document Crop & Enhance (Adobe Scan)":
        # Style 1: High Contrast B&W (Adaptive Threshold) - Best for clean OCR
        warped_gray = cv2.cvtColor(corrected_image, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.adaptiveThreshold(
            warped_gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11, 2)
        return enhanced

    elif style == "Enhanced B&W (Default Scan)":
        # Style 2: Simple B&W (Binary Threshold + OTSU)
        gray_corrected = cv2.cvtColor(corrected_image, cv2.COLOR_BGR2GRAY)
        _, simple_bw = cv2.threshold(gray_corrected, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return simple_bw

    elif style == "Pure Grayscale":
        # Style 3: Grayscale (No Thresholding)
        return cv2.cvtColor(corrected_image, cv2.COLOR_BGR2GRAY)

    elif style == "Original Photo (No Processing)":
        # Style 4: Color Image (Only Perspective Correction applied)
        return corrected_image

    else:
        # Fallback to the best default if style is unknown
        warped_gray = cv2.cvtColor(corrected_image, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.adaptiveThreshold(warped_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        return enhanced
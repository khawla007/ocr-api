"""
Image Preprocessing Utilities

Advanced image preprocessing for optimal OCR results.
Includes noise reduction, contrast enhancement, and text extraction optimization.
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """Advanced image preprocessing for OCR optimization"""

    def __init__(self):
        self.denoising_strength = 10
        self.contrast_factor = 1.5
        self.sharpening_factor = 1.2

    def preprocess_for_ocr(self, image_bytes: bytes) -> np.ndarray:
        """
        Complete preprocessing pipeline for OCR

        Args:
            image_bytes: Raw image bytes

        Returns:
            Preprocessed image as numpy array
        """
        try:
            # Convert bytes to numpy array
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if image is None:
                raise ValueError("Unable to decode image")

            # Step 1: Resize if too large
            image = self._resize_if_needed(image)

            # Step 2: Denoise
            image = self._denoise(image)

            # Step 3: Enhance contrast
            image = self._enhance_contrast(image)

            # Step 4: Sharpen
            image = self._sharpen(image)

            # Step 5: Deskew (straighten text)
            image = self._deskew(image)

            # Step 6: Binarize for better OCR
            image = self._adaptive_binarization(image)

            return image

        except Exception as e:
            logger.error(f"Image preprocessing failed: {e}")
            # Fallback to basic processing
            nparr = np.frombuffer(image_bytes, np.uint8)
            return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    def _resize_if_needed(self, image: np.ndarray, max_width: int = 2000) -> np.ndarray:
        """Resize image if it's too large"""
        height, width = image.shape[:2]

        if width > max_width:
            ratio = max_width / width
            new_height = int(height * ratio)
            image = cv2.resize(image, (max_width, new_height), interpolation=cv2.INTER_AREA)

        return image

    def _denoise(self, image: np.ndarray) -> np.ndarray:
        """Apply denoising filters"""
        # Convert to grayscale for denoising
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Apply fastNlMeansDenoising
        denoised = cv2.fastNlMeansDenoising(gray, None, h=self.denoising_strength)

        # Convert back to 3-channel if original was color
        if len(image.shape) == 3:
            return cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)
        else:
            return denoised

    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Enhance image contrast using CLAHE"""
        if len(image.shape) == 3:
            # Convert to LAB color space
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)

            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            l = clahe.apply(l)

            # Merge back and convert to BGR
            lab = cv2.merge((l, a, b))
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            # Apply CLAHE to grayscale
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            return clahe.apply(image)

    def _sharpen(self, image: np.ndarray) -> np.ndarray:
        """Apply sharpening filter"""
        kernel = np.array([[-1, -1, -1],
                          [-1, 9, -1],
                          [-1, -1, -1]])

        sharpened = cv2.filter2D(image, -1, kernel)
        return cv2.addWeighted(image, 0.5, sharpened, 0.5, 0)

    def _deskew(self, image: np.ndarray) -> np.ndarray:
        """Deskew image to straighten text"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Find the angle to deskew
        angle = self._find_skew_angle(gray)

        if abs(angle) > 0.5:  # Only deskew if angle is significant
            return self._rotate_image(image, angle)

        return image

    def _find_skew_angle(self, gray_image: np.ndarray) -> float:
        """Find the skew angle of text in image"""
        edges = cv2.Canny(gray_image, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)

        if lines is None:
            return 0.0

        angles = []
        for rho, theta in lines[:, 0]:
            angle = theta * 180 / np.pi
            # Convert to angle from horizontal
            if angle > 90:
                angle = angle - 180
            elif angle < -90:
                angle = angle + 180
            angles.append(angle)

        if angles:
            # Return the median angle
            angles.sort()
            return angles[len(angles) // 2]

        return 0.0

    def _rotate_image(self, image: np.ndarray, angle: float) -> np.ndarray:
        """Rotate image by specified angle"""
        height, width = image.shape[:2]
        center = (width // 2, height // 2)

        # Get rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        # Calculate new bounding dimensions
        abs_cos = abs(rotation_matrix[0, 0])
        abs_sin = abs(rotation_matrix[0, 1])
        new_width = int(height * abs_sin + width * abs_cos)
        new_height = int(height * abs_cos + width * abs_sin)

        # Adjust rotation matrix for new dimensions
        rotation_matrix[0, 2] += (new_width - width) // 2
        rotation_matrix[1, 2] += (new_height - height) // 2

        # Perform rotation
        rotated = cv2.warpAffine(image, rotation_matrix, (new_width, new_height),
                               borderMode=cv2.BORDER_REPLICATE)

        return rotated

    def _adaptive_binarization(self, image: np.ndarray) -> np.ndarray:
        """Apply adaptive thresholding for better OCR"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Apply adaptive thresholding
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )

        # Apply morphological operations to clean up
        kernel = np.ones((2, 2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        # Convert back to 3-channel if needed
        if len(image.shape) == 3:
            return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        else:
            return binary

    def enhance_for_passport(self, image_bytes: bytes) -> np.ndarray:
        """
        Specialized preprocessing for passport documents

        Args:
            image_bytes: Raw image bytes

        Returns:
            Preprocessed passport image
        """
        try:
            # Start with general preprocessing
            processed = self.preprocess_for_ocr(image_bytes)

            # Additional passport-specific enhancements
            # Enhance text regions
            if len(processed.shape) == 3:
                processed = self._enhance_text_regions(processed)

            # Improve MRZ detection
            processed = self._enhance_mrz_region(processed)

            return processed

        except Exception as e:
            logger.error(f"Passport preprocessing failed: {e}")
            # Fallback to general preprocessing
            return self.preprocess_for_ocr(image_bytes)

    def _enhance_text_regions(self, image: np.ndarray) -> np.ndarray:
        """Enhance text regions for better OCR"""
        # Apply bilateral filter to smooth while preserving edges
        enhanced = cv2.bilateralFilter(image, 9, 75, 75)

        # Blend with original
        result = cv2.addWeighted(image, 0.3, enhanced, 0.7, 0)

        return result

    def _enhance_mrz_region(self, image: np.ndarray) -> np.ndarray:
        """Enhance MRZ (Machine Readable Zone) region"""
        height, width = image.shape[:2]

        # Assume MRZ is in the bottom 30% of the passport
        mrz_region = image[int(height * 0.7):height, :]

        # Apply stronger preprocessing to MRZ region
        if len(mrz_region.shape) == 3:
            mrz_gray = cv2.cvtColor(mrz_region, cv2.COLOR_BGR2GRAY)
        else:
            mrz_gray = mrz_region

        # High contrast enhancement for MRZ
        mrz_enhanced = cv2.adaptiveThreshold(
            mrz_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 15, 10
        )

        # Convert back to original format
        if len(image.shape) == 3:
            mrz_enhanced = cv2.cvtColor(mrz_enhanced, cv2.COLOR_GRAY2BGR)

        # Replace MRZ region in original image
        result = image.copy()
        result[int(height * 0.7):height, :] = mrz_enhanced

        return result


def preprocess_image(image_bytes: bytes, for_passport: bool = False) -> np.ndarray:
    """
    Convenience function for image preprocessing

    Args:
        image_bytes: Raw image bytes
        for_passport: Whether to apply passport-specific preprocessing

    Returns:
        Preprocessed image
    """
    preprocessor = ImagePreprocessor()

    if for_passport:
        return preprocessor.enhance_for_passport(image_bytes)
    else:
        return preprocessor.preprocess_for_ocr(image_bytes)


if __name__ == "__main__":
    # Test the preprocessor
    print("Image preprocessing module loaded successfully")
    print("Available functions:")
    print("- preprocess_image(image_bytes)")
    print("- preprocess_for_passport(image_bytes)")
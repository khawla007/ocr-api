"""
PaddleOCR Integration Module

Core OCR processing functionality with PaddleOCR library.
Handles image preprocessing, OCR processing, and result formatting.
"""

import cv2
import numpy as np
from PIL import Image
import io
import logging
import fitz  # PyMuPDF for PDF handling
from typing import Dict, List, Any, Optional, Tuple
from .gpu_detector import check_gpu_availability, get_optimal_device, get_optimal_batch_size

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OCRProcessor:
    """Main OCR processing class using PaddleOCR"""

    def __init__(self, use_gpu: Optional[bool] = None):
        """
        Initialize OCR processor

        Args:
            use_gpu: Force GPU/CPU usage. If None, auto-detect.
        """
        self.gpu_info = check_gpu_availability()
        self.device = use_gpu if use_gpu is not None else get_optimal_device()

        # Initialize PaddleOCR (will be loaded lazily)
        self.ocr = None
        self._ocr_loaded = False

        logger.info(f"OCR Processor initialized with device: {self.device}")
        logger.info(f"GPU Available: {self.gpu_info['available']}")

    def _load_ocr_model(self):
        """Lazy load PaddleOCR model"""
        if not self._ocr_loaded:
            try:
                # Import paddleocr only when needed
                import paddleocr

                # Determine GPU usage
                use_gpu_flag = self.device == 'gpu' and self.gpu_info['available']

                self.ocr = paddleocr.PaddleOCR(
                    use_angle_cls=True,
                    lang='en'
                )

                self._ocr_loaded = True
                logger.info(f"PaddleOCR loaded successfully on {self.device}")

            except ImportError as e:
                logger.error(f"PaddleOCR not installed: {e}")
                raise ImportError("PaddleOCR is required. Install with: pip install paddleocr")
            except Exception as e:
                logger.error(f"Failed to load PaddleOCR: {e}")
                raise RuntimeError(f"OCR model loading failed: {e}")

    def preprocess_image(self, image_bytes: bytes) -> np.ndarray:
        """
        Preprocess image for optimal OCR results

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
                raise ValueError("Invalid image format")

            # For passport images, use minimal preprocessing to preserve details
            # Just enhance contrast slightly
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Simple contrast enhancement using CLAHE
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced = clahe.apply(gray)

            # Convert back to 3-channel for PaddleOCR
            processed = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

            return processed

        except Exception as e:
            logger.error(f"Image preprocessing failed: {e}")
            # Fallback to original image processing
            nparr = np.frombuffer(image_bytes, np.uint8)
            return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    def convert_pdf_to_images(self, pdf_bytes: bytes, dpi: int = 200) -> List[bytes]:
        """
        Convert PDF pages to images

        Args:
            pdf_bytes: Raw PDF bytes
            dpi: Resolution for rendering (default 200 for good OCR quality)

        Returns:
            List of image bytes (one per page)
        """
        try:
            # Open PDF from bytes
            pdf_document = fitz.open(stream=pdf_bytes, filetype="pdf")
            image_list = []

            logger.info(f"Converting PDF with {len(pdf_document)} pages to images...")

            for page_num in range(len(pdf_document)):
                page = pdf_document[page_num]

                # Set zoom for better quality (2.0 = 200 DPI)
                zoom = dpi / 72
                mat = fitz.Matrix(zoom, zoom)

                # Render page to pixmap
                pix = page.get_pixmap(matrix=mat)

                # Convert to PIL Image and then to bytes
                img_data = pix.tobytes("png")
                image_list.append(img_data)

                logger.info(f"Converted page {page_num + 1}/{len(pdf_document)}")

            pdf_document.close()
            logger.info(f"PDF conversion complete: {len(image_list)} pages")

            return image_list

        except Exception as e:
            logger.error(f"PDF to image conversion failed: {e}")
            raise ValueError(f"Could not convert PDF to images: {e}")

    def is_pdf(self, file_bytes: bytes) -> bool:
        """
        Check if file is a PDF

        Args:
            file_bytes: Raw file bytes

        Returns:
            True if PDF, False otherwise
        """
        # PDF files start with %PDF
        return file_bytes[:4] == b'%PDF'

    def extract_text_from_file(self, file_bytes: bytes) -> Dict[str, Any]:
        """
        Extract text from image or PDF file

        Args:
            file_bytes: Raw file bytes (image or PDF)

        Returns:
            Dictionary with OCR results
        """
        # Check if file is PDF
        if self.is_pdf(file_bytes):
            logger.info("PDF file detected, converting to images...")
            image_bytes_list = self.convert_pdf_to_images(file_bytes)

            # Process all pages and combine results
            all_texts = []
            all_confidences = []
            all_text_blocks = []

            for i, img_bytes in enumerate(image_bytes_list):
                logger.info(f"Processing PDF page {i + 1}/{len(image_bytes_list)}")
                result = self.extract_text_from_image(img_bytes)

                if result.get("success"):
                    all_texts.append(result.get("full_text", ""))
                    all_confidences.extend(result.get("confidence_scores", []))
                    all_text_blocks.extend(result.get("text_blocks", []))

            # Combine results from all pages
            combined_text = "\n\n".join(all_texts)

            if all_confidences:
                avg_confidence = sum(all_confidences) / len(all_confidences)
            else:
                avg_confidence = 0.0

            return {
                "success": True,
                "text_blocks": all_text_blocks,
                "full_text": combined_text,
                "confidence_scores": all_confidences,
                "average_confidence": round(avg_confidence, 4),
                "processing_device": self.device,
                "pages_processed": len(image_bytes_list)
            }
        else:
            # Process as regular image
            return self.extract_text_from_image(file_bytes)

    def extract_text_from_image(self, image_bytes: bytes) -> Dict[str, Any]:
        """
        Extract text from image using PaddleOCR

        Args:
            image_bytes: Raw image bytes

        Returns:
            Dictionary with OCR results including text, confidence, and bounding boxes
        """
        try:
            # Ensure OCR model is loaded
            self._load_ocr_model()

            # For testing, try without preprocessing first
            # processed_image = self.preprocess_image(image_bytes)

            # Just decode the image directly
            nparr = np.frombuffer(image_bytes, np.uint8)
            processed_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if processed_image is None:
                raise ValueError("Invalid image format")

            # Perform OCR
            logger.info(f"Starting OCR on image of shape: {processed_image.shape}")
            results = self.ocr.ocr(processed_image)
            logger.info(f"OCR results: {results}")

            # Process results
            ocr_data = {
                "success": True,
                "text_blocks": [],
                "full_text": "",
                "confidence_scores": [],
                "average_confidence": 0.0,
                "processing_device": self.device
            }

            all_confidences = []
            all_texts = []

            if results and isinstance(results, list) and len(results) > 0:
                first_res = results[0]
                
                # Handle new PaddleOCR format (dict)
                if isinstance(first_res, dict):
                    logger.info("Detected new PaddleOCR result format (dict)")
                    texts = first_res.get('rec_texts', [])
                    scores = first_res.get('rec_scores', [])
                    boxes = first_res.get('dt_polys', [])
                    
                    logger.info(f"Found {len(texts)} text lines")
                    
                    for i in range(len(texts)):
                        text = texts[i]
                        confidence = scores[i] if i < len(scores) else 0.0
                        box = boxes[i] if i < len(boxes) else None
                        
                        if text and text.strip():
                            # Convert box to list of points
                            box_points = []
                            if box is not None:
                                if isinstance(box, np.ndarray):
                                    box_points = box.tolist()
                                else:
                                    box_points = box
                            
                            # Ensure we have 4 points
                            if not box_points or len(box_points) < 4:
                                box_points = [[0, 0], [0, 0], [0, 0], [0, 0]]
                            
                            text_block = {
                                "text": text,
                                "confidence": round(float(confidence), 4),
                                "bounding_box": {
                                    "top_left": [int(box_points[0][0]), int(box_points[0][1])],
                                    "top_right": [int(box_points[1][0]), int(box_points[1][1])],
                                    "bottom_right": [int(box_points[2][0]), int(box_points[2][1])],
                                    "bottom_left": [int(box_points[3][0]), int(box_points[3][1])]
                                }
                            }
                            
                            ocr_data["text_blocks"].append(text_block)
                            all_confidences.append(float(confidence))
                            all_texts.append(text)
                            
                # Handle old PaddleOCR format (list of lists)
                elif isinstance(first_res, list):
                    logger.info("Detected old PaddleOCR result format (list)")
                    logger.info(f"Processing {len(results[0])} detected text regions")
                    for line in results[0]:
                        if line and len(line) >= 2:
                            box_points = line[0]  # Bounding box coordinates
                            text_info = line[1]   # (text, confidence)

                            if text_info and len(text_info) >= 2:
                                text = text_info[0]
                                confidence = text_info[1]

                                if text.strip():  # Only include non-empty text
                                    text_block = {
                                        "text": text,
                                        "confidence": round(confidence, 4),
                                        "bounding_box": {
                                            "top_left": [int(box_points[0][0]), int(box_points[0][1])],
                                            "top_right": [int(box_points[1][0]), int(box_points[1][1])],
                                            "bottom_right": [int(box_points[2][0]), int(box_points[2][1])],
                                            "bottom_left": [int(box_points[3][0]), int(box_points[3][1])]
                                        }
                                    }

                                    ocr_data["text_blocks"].append(text_block)
                                    all_confidences.append(confidence)
                                    all_texts.append(text)

            # Calculate average confidence
            if all_confidences:
                ocr_data["average_confidence"] = round(sum(all_confidences) / len(all_confidences), 4)
                ocr_data["full_text"] = "\n".join(all_texts)
                ocr_data["confidence_scores"] = [round(c, 4) for c in all_confidences]

            return ocr_data

        except Exception as e:
            logger.error(f"OCR processing failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "text_blocks": [],
                "full_text": "",
                "confidence_scores": [],
                "average_confidence": 0.0,
                "processing_device": self.device
            }

    def process_multiple_images(self, images_bytes: List[bytes]) -> List[Dict[str, Any]]:
        """
        Process multiple images in batch

        Args:
            images_bytes: List of image bytes

        Returns:
            List of OCR results
        """
        batch_size = get_optimal_batch_size()
        results = []

        for i in range(0, len(images_bytes), batch_size):
            batch = images_bytes[i:i + batch_size]
            batch_results = []

            for image_bytes in batch:
                result = self.extract_text_from_image(image_bytes)
                batch_results.append(result)

            results.extend(batch_results)

        return results

    def extract_text_with_validation(self, image_bytes: bytes,
                                    enable_engines: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Extract text with cross-engine validation.

        Runs PaddleOCR along with other OCR engines (EasyOCR, Tesseract)
        and returns the best result based on confidence and consensus.

        Args:
            image_bytes: Raw image bytes
            enable_engines: List of engines to enable. If None, enables all available.

        Returns:
            Dictionary with best OCR result and validation metadata
        """
        try:
            # Import OCRValidator (lazy import to avoid circular dependency)
            from .ocr_validator import OCRValidator

            # Initialize validator
            validator = OCRValidator(enable_engines=enable_engines)

            # Run validation
            result = validator.validate_with_multiple_engines(image_bytes)

            return result

        except ImportError as e:
            logger.error(f"OCRValidator not available: {e}")
            # Fallback to regular OCR
            logger.warning("Falling back to PaddleOCR only")
            return self.extract_text_from_image(image_bytes)
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            # Fallback to regular OCR
            logger.warning("Falling back to PaddleOCR only")
            return self.extract_text_from_image(image_bytes)

    def get_processing_info(self) -> Dict[str, Any]:
        """Get current processing configuration and hardware info"""
        return {
            "device": self.device,
            "gpu_available": self.gpu_info["available"],
            "model_loaded": self._ocr_loaded,
            "gpu_info": self.gpu_info,
            "optimization_settings": self.gpu_info["optimization_settings"]
        }


# Global instance for reuse
_ocr_processor = None


def get_ocr_processor() -> OCRProcessor:
    """Get global OCR processor instance"""
    global _ocr_processor
    if _ocr_processor is None:
        _ocr_processor = OCRProcessor()
    return _ocr_processor


def extract_text_from_bytes(image_bytes: bytes) -> Dict[str, Any]:
    """
    Convenience function to extract text from image bytes

    Args:
        image_bytes: Raw image bytes

    Returns:
        OCR results dictionary
    """
    processor = get_ocr_processor()
    return processor.extract_text_from_image(image_bytes)


def extract_text_with_validation(image_bytes: bytes,
                                enable_engines: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Convenience function to extract text with cross-engine validation

    Args:
        image_bytes: Raw image bytes
        enable_engines: List of engines to enable

    Returns:
        OCR validation results dictionary
    """
    processor = get_ocr_processor()
    return processor.extract_text_with_validation(image_bytes, enable_engines)


if __name__ == "__main__":
    # Test the OCR processor
    try:
        processor = OCRProcessor()
        print("OCR Processor Information:")
        info = processor.get_processing_info()
        for key, value in info.items():
            print(f"{key}: {value}")

    except Exception as e:
        print(f"Error testing OCR processor: {e}")
        print("Make sure PaddleOCR is installed: pip install paddleocr")
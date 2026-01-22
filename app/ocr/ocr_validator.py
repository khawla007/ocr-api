"""
OCR Validator Module

This module provides cross-engine OCR validation by running multiple OCR engines
and selecting the best result based on confidence scores and consensus.
"""

import logging
import time
import io
from typing import Dict, List, Any, Optional, Tuple
import numpy as np

from ..utils.confidence_scoring import ConfidenceScorer
from .paddle_ocr import OCRProcessor

logger = logging.getLogger(__name__)


class OCRValidator:
    """
    Cross-engine OCR validation system.

    Runs multiple OCR engines (PaddleOCR, EasyOCR, Tesseract) in parallel,
    normalizes confidence scores, and selects the best result based on
    confidence and agreement between engines.
    """

    def __init__(self, enable_engines: Optional[List[str]] = None):
        """
        Initialize the OCR validator.

        Args:
            enable_engines: List of engines to enable. If None, enables all available engines.
                           Options: ['paddleocr', 'easyocr', 'tesseract']
        """
        self.confidence_scorer = ConfidenceScorer()
        self.enable_engines = enable_engines or ['paddleocr', 'easyocr', 'tesseract']

        # Initialize processors (will be loaded lazily)
        self.processors = {}
        self.engine_status = {}

        # Check engine availability
        self._check_engine_availability()

    def _check_engine_availability(self):
        """Check which OCR engines are available"""
        # PaddleOCR
        try:
            self.processors['paddleocr'] = OCRProcessor()
            self.engine_status['paddleocr'] = 'available'
        except Exception as e:
            logger.warning(f"PaddleOCR not available: {e}")
            self.engine_status['paddleocr'] = f'unavailable: {e}'

        # EasyOCR
        if 'easyocr' in self.enable_engines:
            try:
                import easyocr
                # Store reader class for lazy initialization
                self.processors['easyocr'] = easyocr.Reader
                self.engine_status['easyocr'] = 'available'
            except ImportError as e:
                logger.warning(f"EasyOCR not installed: {e}")
                self.engine_status['easyocr'] = 'unavailable: not installed'
            except Exception as e:
                logger.warning(f"EasyOCR not available: {e}")
                self.engine_status['easyocr'] = f'unavailable: {e}'

        # Tesseract
        if 'tesseract' in self.enable_engines:
            try:
                import pytesseract
                import cv2
                self.processors['tesseract'] = 'pytesseract'
                self.engine_status['tesseract'] = 'available'
            except ImportError as e:
                logger.warning(f"Tesseract dependencies not installed: {e}")
                self.engine_status['tesseract'] = 'unavailable: dependencies missing'
            except Exception as e:
                logger.warning(f"Tesseract not available: {e}")
                self.engine_status['tesseract'] = f'unavailable: {e}'

        logger.info(f"Engine availability: {self.engine_status}")

    def _run_paddleocr(self, image_bytes: bytes) -> Dict[str, Any]:
        """Run PaddleOCR on the image"""
        try:
            processor = self.processors['paddleocr']
            result = processor.extract_text_from_image(image_bytes)
            return result
        except Exception as e:
            logger.error(f"PaddleOCR failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'text_blocks': [],
                'full_text': '',
                'confidence_scores': [],
                'average_confidence': 0.0
            }

    def _run_easyocr(self, image_bytes: bytes) -> Dict[str, Any]:
        """Run EasyOCR on the image"""
        try:
            import cv2
            import numpy as np
            from PIL import Image
            import io

            # Initialize EasyOCR reader
            if isinstance(self.processors['easyocr'], type):
                reader = self.processors['easyocr'](['en', 'fr'])  # Support English and French
            else:
                reader = self.processors['easyocr']

            # Convert image bytes to numpy array
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if image is None:
                raise ValueError("Invalid image format")

            # Run EasyOCR
            results = reader.readtext(image)

            # Process results
            text_blocks = []
            all_texts = []
            all_confidences = []

            for (bbox, text, confidence) in results:
                if text.strip():
                    text_blocks.append({
                        'text': text,
                        'confidence': round(float(confidence), 4),
                        'bounding_box': {
                            'top_left': [int(bbox[0][0]), int(bbox[0][1])],
                            'top_right': [int(bbox[1][0]), int(bbox[1][1])],
                            'bottom_right': [int(bbox[2][0]), int(bbox[2][1])],
                            'bottom_left': [int(bbox[3][0]), int(bbox[3][1])]
                        }
                    })
                    all_texts.append(text)
                    all_confidences.append(float(confidence))

            return {
                'success': True,
                'text_blocks': text_blocks,
                'full_text': '\n'.join(all_texts),
                'confidence_scores': all_confidences,
                'average_confidence': np.mean(all_confidences) if all_confidences else 0.0
            }

        except Exception as e:
            logger.error(f"EasyOCR failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'text_blocks': [],
                'full_text': '',
                'confidence_scores': [],
                'average_confidence': 0.0
            }

    def _run_tesseract(self, image_bytes: bytes) -> Dict[str, Any]:
        """Run Tesseract OCR on the image"""
        try:
            import cv2
            import numpy as np
            import pytesseract
            from PIL import Image

            # Convert image bytes to PIL Image
            image = Image.open(io.BytesIO(image_bytes))

            # Configure Tesseract for passport/ID documents
            custom_config = r'--oem 3 --psm 6 -l eng+fra'

            # Get detailed OCR data
            data = pytesseract.image_to_data(
                image,
                config=custom_config,
                output_type=pytesseract.Output.DICT
            )

            # Process results
            text_blocks = []
            all_texts = []
            all_confidences = []

            n_boxes = len(data['text'])
            for i in range(n_boxes):
                text = data['text'][i].strip()
                confidence = int(data['conf'][i])

                if text and confidence > 0:
                    text_blocks.append({
                        'text': text,
                        'confidence': confidence,  # Tesseract uses 0-100 range
                        'bounding_box': {
                            'top_left': [data['left'][i], data['top'][i]],
                            'top_right': [data['left'][i] + data['width'][i], data['top'][i]],
                            'bottom_right': [data['left'][i] + data['width'][i], data['top'][i] + data['height'][i]],
                            'bottom_left': [data['left'][i], data['top'][i] + data['height'][i]]
                        }
                    })
                    all_texts.append(text)
                    all_confidences.append(confidence)

            # Get full text
            full_text = pytesseract.image_to_string(
                image,
                config=custom_config
            ).strip()

            return {
                'success': True,
                'text_blocks': text_blocks,
                'full_text': full_text,
                'confidence_scores': all_confidences,
                'average_confidence': np.mean(all_confidences) if all_confidences else 0.0
            }

        except Exception as e:
            logger.error(f"Tesseract failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'text_blocks': [],
                'full_text': '',
                'confidence_scores': [],
                'average_confidence': 0.0
            }

    def validate_with_multiple_engines(self, image_bytes: bytes,
                                     timeout_seconds: int = 30) -> Dict[str, Any]:
        """
        Run OCR with multiple engines and validate results.

        Args:
            image_bytes: Image data as bytes
            timeout_seconds: Maximum time to wait for all engines

        Returns:
            Validation result with best OCR result and metadata
        """
        start_time = time.time()

        # Collect available engines
        available_engines = [
            engine for engine in self.enable_engines
            if self.engine_status.get(engine) == 'available'
        ]

        if not available_engines:
            return {
                'success': False,
                'error': 'No OCR engines available',
                'validation_metadata': {
                    'engines_tried': [],
                    'engines_available': [],
                    'engine_status': self.engine_status,
                    'processing_time': 0.0
                },
                'best_result': None,
                'alternatives': []
            }

        # Run engines in parallel (collect results)
        engine_results = {}
        engine_times = {}

        for engine in available_engines:
            engine_start = time.time()

            try:
                if engine == 'paddleocr':
                    result = self._run_paddleocr(image_bytes)
                elif engine == 'easyocr':
                    result = self._run_easyocr(image_bytes)
                elif engine == 'tesseract':
                    result = self._run_tesseract(image_bytes)
                else:
                    continue

                engine_results[engine] = result
                engine_times[engine] = time.time() - engine_start

                # Check timeout
                if time.time() - start_time > timeout_seconds:
                    logger.warning(f"Timeout reached, stopping after {engine}")
                    break

            except Exception as e:
                logger.error(f"Engine {engine} failed: {e}")
                engine_results[engine] = {
                    'success': False,
                    'error': str(e),
                    'text_blocks': [],
                    'full_text': '',
                    'confidence_scores': [],
                    'average_confidence': 0.0
                }
                engine_times[engine] = time.time() - engine_start

        # Normalize confidence scores
        normalized_results = []
        for engine, result in engine_results.items():
            if result.get('success', False):
                normalized = self.confidence_scorer.normalize_ocr_result(result, engine)
                normalized_results.append(normalized)

        # Find consensus
        consensus_info = self.confidence_scorer.find_consensus_results(normalized_results)

        # Rank results by confidence
        ranked_results = self.confidence_scorer.rank_results_by_confidence(normalized_results)

        # Select best result
        best_result = consensus_info['best_result'] if consensus_info['best_result'] else None

        # Prepare validation metadata
        validation_metadata = {
            'engines_tried': available_engines,
            'engines_available': available_engines,
            'engine_status': self.engine_status,
            'engine_times': engine_times,
            'total_processing_time': time.time() - start_time,
            'consensus_info': consensus_info,
            'total_engines_run': len(engine_results),
            'successful_engines': len([r for r in engine_results.values() if r.get('success', False)])
        }

        # Prepare final result
        final_result = {
            'success': best_result is not None,
            'best_result': best_result,
            'alternatives': ranked_results[1:] if len(ranked_results) > 1 else [],
            'validation_metadata': validation_metadata,
            'all_engine_results': engine_results  # Include raw results for debugging
        }

        # Add consensus information to top-level
        final_result.update({
            'has_consensus': consensus_info['has_consensus'],
            'agreement_level': consensus_info['agreement_level'],
            'engines_agree': consensus_info['engines_agree']
        })

        return final_result

    def get_engine_status(self) -> Dict[str, str]:
        """Get the status of all OCR engines"""
        return self.engine_status.copy()

    def get_available_engines(self) -> List[str]:
        """Get list of available OCR engines"""
        return [
            engine for engine, status in self.engine_status.items()
            if status == 'available'
        ]
import cv2
import numpy as np
from passporteye import read_mrz
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

class PassportEyeProcessor:
    """Processor for passport MRZ detection using PassportEye"""

    def __init__(self):
        self.mrz_parser = read_mrz

    def extract_mrz(self, image_bytes: bytes) -> Dict[str, Any]:
        """
        Extract MRZ data from passport image

        Args:
            image_bytes: Raw image bytes

        Returns:
            Dictionary with MRZ extraction results
        """
        try:
            # Convert bytes to numpy array
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if image is None:
                return {
                    'success': False,
                    'error': 'Invalid image format',
                    'mrz_text': '',
                    'fields': {}
                }

            # Extract MRZ using PassportEye
            mrz_result = self.mrz_parser(image)

            if mrz_result is None:
                return {
                    'success': False,
                    'error': 'No MRZ detected',
                    'mrz_text': '',
                    'fields': {}
                }

            # Parse MRZ fields safely
            try:
                fields = {
                    'document_number': getattr(mrz_result, 'number', ''),
                    'expiration_date': getattr(mrz_result, 'expiration_date', ''),
                    'date_of_birth': getattr(mrz_result, 'birth_date', ''),
                    'nationality': getattr(mrz_result, 'nationality', ''),
                    'sex': getattr(mrz_result, 'sex', ''),
                    'names': getattr(mrz_result, 'names', ''),
                    'surname': getattr(mrz_result, 'surname', ''),
                    'country_code': getattr(mrz_result, 'country', '')
                }

                mrz_text = mrz_result.to_str() if hasattr(mrz_result, 'to_str') else str(mrz_result)

                return {
                    'success': True,
                    'mrz_text': mrz_text,
                    'fields': fields,
                    'confidence': 0.95  # MRZ typically high confidence
                }
            except Exception as field_error:
                logger.error(f"Error parsing MRZ fields: {field_error}")
                return {
                    'success': False,
                    'error': f'MRZ detected but field parsing failed: {str(field_error)}',
                    'mrz_text': '',
                    'fields': {}
                }

        except Exception as e:
            logger.error(f"MRZ extraction failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'mrz_text': '',
                'fields': {}
            }
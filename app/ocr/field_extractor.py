import logging
from typing import Dict, Any, Optional
from .paddle_ocr import OCRProcessor
from .passport_eye_processor import PassportEyeProcessor
from ..utils.mrz_parser import parse_passport_date, normalize_name, validate_country_code
from ..utils.field_validator import FieldValidator

logger = logging.getLogger(__name__)

class FieldExtractor:
    """Combines OCR and MRZ data for field extraction"""

    def __init__(self):
        self.ocr_processor = OCRProcessor()
        self.mrz_processor = PassportEyeProcessor()
        self.validator = FieldValidator()

    def combine_results(self, ocr_data: Dict[str, Any], mrz_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Combine OCR and MRZ extraction results

        Args:
            ocr_data: Results from PaddleOCR
            mrz_data: Results from PassportEye MRZ

        Returns:
            Combined and validated field data
        """
        result = {
            'success': True,
            'fields': {},
            'confidence_scores': {},
            'sources': {}
        }

        # Prioritize MRZ for structured fields
        if mrz_data.get('success', False):
            mrz_fields = mrz_data.get('fields', {})

            # Document number
            if 'document_number' in mrz_fields:
                valid, cleaned = self.validator.validate_passport_number(mrz_fields['document_number'])
                if valid:
                    result['fields']['passport_number'] = cleaned
                    result['confidence_scores']['passport_number'] = 0.95
                    result['sources']['passport_number'] = 'mrz'

            # Names
            if 'surname' in mrz_fields or 'names' in mrz_fields:
                surname = normalize_name(mrz_fields.get('surname', ''))
                names = normalize_name(mrz_fields.get('names', ''))

                if surname and names:
                    full_name = f"{names} {surname}"
                    valid, cleaned = self.validator.validate_name(full_name)
                    if valid:
                        result['fields']['full_name'] = cleaned
                        result['confidence_scores']['full_name'] = 0.90
                        result['sources']['full_name'] = 'mrz'

            # Dates
            for field_name in ['date_of_birth', 'expiration_date']:
                if field_name in mrz_fields:
                    parsed_date = parse_passport_date(mrz_fields[field_name])
                    if parsed_date:
                        valid, cleaned = self.validator.validate_date(parsed_date)
                        if valid:
                            result['fields'][field_name] = cleaned
                            result['confidence_scores'][field_name] = 0.95
                            result['sources'][field_name] = 'mrz'

            # Country codes
            for field_name in ['nationality', 'country_code']:
                if field_name in mrz_fields:
                    valid_code = validate_country_code(mrz_fields[field_name])
                    if valid_code:
                        result['fields'][field_name] = valid_code
                        result['confidence_scores'][field_name] = 0.98
                        result['sources'][field_name] = 'mrz'

        # Fall back to OCR for missing fields
        self._fallback_to_ocr(result, ocr_data)

        return result

    def _fallback_to_ocr(self, result: Dict[str, Any], ocr_data: Dict[str, Any]):
        """Fill missing fields using OCR data"""
        if not ocr_data.get('success', False):
            return

        text_blocks = ocr_data.get('text_blocks', [])

        # If no full name from MRZ, try OCR
        if 'full_name' not in result['fields']:
            # Look for name patterns in OCR text
            for block in text_blocks:
                text = block.get('text', '')
                confidence = block.get('confidence', 0)

                if self._looks_like_name(text):
                    valid, cleaned = self.validator.validate_name(text)
                    if valid and confidence > 0.7:
                        result['fields']['full_name'] = cleaned
                        result['confidence_scores']['full_name'] = confidence
                        result['sources']['full_name'] = 'ocr'
                        break

    def _looks_like_name(self, text: str) -> bool:
        """Simple heuristic to detect if text looks like a name"""
        if not text or len(text) < 3:
            return False

        # Skip if contains too many numbers
        if sum(c.isdigit() for c in text) > 2:
            return False

        # Skip if too many special characters
        if not sum(c.isalpha() or c.isspace() for c in text) / len(text) > 0.8:
            return False

        return True
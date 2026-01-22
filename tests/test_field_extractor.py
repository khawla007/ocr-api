import pytest
from app.ocr.field_extractor import FieldExtractor
from app.ocr.paddle_ocr import OCRProcessor
from app.ocr.passport_eye_processor import PassportEyeProcessor

def test_combined_field_extraction():
    extractor = FieldExtractor()

    # Mock OCR and MRZ results
    ocr_result = {
        'success': True,
        'text_blocks': [
            {'text': 'John Doe', 'confidence': 0.85},
            {'text': '12/34/5678', 'confidence': 0.92}
        ]
    }

    mrz_result = {
        'success': True,
        'fields': {
            'document_number': 'P12345678',
            'surname': 'DOE',
            'names': 'JOHN',
            'date_of_birth': '19900101',
            'expiration_date': '20300101'
        }
    }

    extracted_fields = extractor.combine_results(ocr_result, mrz_result)

    assert extracted_fields['fields']['full_name'] == 'John Doe'
    assert extracted_fields['fields']['passport_number'] == 'P12345678'
    assert extracted_fields['fields']['date_of_birth'] == '1990-01-01'
    assert extracted_fields['fields']['expiration_date'] == '2030-01-01'
    assert extracted_fields['sources']['full_name'] == 'mrz'
    assert extracted_fields['sources']['passport_number'] == 'mrz'
    assert extracted_fields['confidence_scores']['passport_number'] == 0.95
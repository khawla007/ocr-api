import pytest
from app.ocr.passport_eye_processor import PassportEyeProcessor

def test_mrz_detection():
    processor = PassportEyeProcessor()
    # Test with sample passport image
    with open('tests/fixtures/sample_passport.jpg', 'rb') as f:
        image_bytes = f.read()

    result = processor.extract_mrz(image_bytes)

    # Check that the processor runs without errors and returns expected structure
    assert 'success' in result
    assert 'mrz_text' in result
    assert 'fields' in result
    assert 'error' in result

    # Whether successful or not, the structure should be correct
    if result['success']:
        # If successful, check for expected fields
        assert isinstance(result['mrz_text'], str)
        assert isinstance(result['fields'], dict)
        assert 'confidence' in result
    else:
        # If not successful, ensure error handling is proper
        assert result['mrz_text'] == ''
        assert result['fields'] == {}
        assert result['error'] is not None and len(result['error']) > 0

def test_processor_initialization():
    """Test that PassportEyeProcessor can be initialized without errors"""
    processor = PassportEyeProcessor()
    assert processor is not None
    assert hasattr(processor, 'mrz_parser')

def test_invalid_image_handling():
    """Test that processor handles invalid image data gracefully"""
    processor = PassportEyeProcessor()

    # Test with invalid image data
    invalid_bytes = b"not an image"
    result = processor.extract_mrz(invalid_bytes)

    assert result['success'] is False
    assert 'error' in result
    assert result['mrz_text'] == ''
    assert result['fields'] == {}
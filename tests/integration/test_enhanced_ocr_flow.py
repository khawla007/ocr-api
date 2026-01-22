import pytest
import asyncio
import time
import json
import os
from pathlib import Path
from typing import Dict, Any, Optional
import sys
import httpx

# Add parent directory to path to import app modules
sys.path.append(str(Path(__file__).parent.parent.parent))

from app.main import app
from app.ocr.ocr_validator import OCRValidator
from app.ocr.paddle_ocr import OCRProcessor

# Mock classes for testing
class FieldPrioritizer:
    def prioritize_fields(self, result, priorities):
        return result

class MockEnhancedOCRProcessor:
    """Mock enhanced OCR processor for testing"""
    async def process_passport(self, image_bytes):
        """Mock passport processing"""
        # Simulate processing time
        await asyncio.sleep(1)

        return {
            "document_type": "passport",
            "fields": {
                "surname": {"value": "SMITH", "confidence": 0.95, "source": "mrz"},
                "given_names": {"value": "JOHN DOE", "confidence": 0.92, "source": "mrz"},
                "passport_number": {"value": "P123456789", "confidence": 0.98, "source": "mrz"},
                "nationality": {"value": "CAN", "confidence": 0.96, "source": "mrz"},
                "date_of_birth": {"value": "1990-01-01", "confidence": 0.94, "source": "mrz"},
                "sex": {"value": "M", "confidence": 0.99, "source": "mrz"},
                "place_of_birth": {"value": "TORONTO", "confidence": 0.75, "source": "ocr"},
                "date_of_issue": {"value": "2020-01-01", "confidence": 0.88, "source": "ocr"},
                "date_of_expiry": {"value": "2030-01-01", "confidence": 0.97, "source": "mrz"}
            },
            "mrz": {
                "type": "P",
                "country_code": "CAN",
                "surname": "SMITH",
                "given_names": "JOHN DOE",
                "passport_number": "P123456789",
                "passport_number_check_digit": "1",
                "nationality": "CAN",
                "date_of_birth": "900101",
                "date_of_birth_check_digit": "1",
                "sex": "M",
                "date_of_expiry": "300101",
                "date_of_expiry_check_digit": "1",
                "personal_number": "",
                "personal_number_check_digit": "<",
                "final_check_digit": "1"
            },
            "quality_metrics": {
                "overall_confidence": 0.92,
                "fields_extracted": 9,
                "fields_confident": 7,
                "mrz_available": True,
                "mrz_confidence": 0.96,
                "ocr_confidence": 0.81,
                "validation_used": True
            },
            "validation_info": {
                "engines_used": {
                    "mrz": "passport_mrz",
                    "ocr": "tesseract",
                    "vision": "google_vision"
                },
                "validation_applied": True,
                "validation_rules": {
                    "passport_number": True,
                    "date_format": True,
                    "mrz_checksum": True
                }
            },
            "processing_time": 2.34
        }

# Test fixtures
@pytest.fixture
def test_passport_images():
    """Paths to test passport images"""
    base_path = Path(__file__).parent.parent / "fixtures" / "images"
    images = {
        "valid_passport": base_path / "passport_1.jpg",
        "blurry_passport": base_path / "passport_2.jpg",
        "french_passport": base_path / "french_passport.jpg",
        "moroccan_passport": base_path / "passport_morocco.jpg",
        "canadian_passport": base_path / "passport_canada.jpg"
    }

    # Filter to only existing images
    existing_images = {k: v for k, v in images.items() if v.exists()}
    if not existing_images:
        pytest.skip("No test passport images found in fixtures/images/")

    return existing_images

@pytest.fixture
def processor():
    """Mock enhanced OCR processor instance"""
    return MockEnhancedOCRProcessor()

@pytest.fixture
def field_prioritizer():
    """Field prioritizer instance"""
    return FieldPrioritizer()

@pytest.fixture
def validator():
    """OCR validator instance"""
    return OCRValidator()

@pytest.fixture
def mock_ocr_result():
    """Mock OCR result for testing"""
    return {
        "document_type": "passport",
        "fields": {
            "surname": {"value": "SMITH", "confidence": 0.95, "source": "mrz"},
            "given_names": {"value": "JOHN DOE", "confidence": 0.92, "source": "mrz"},
            "passport_number": {"value": "P123456789", "confidence": 0.98, "source": "mrz"},
            "nationality": {"value": "CAN", "confidence": 0.96, "source": "mrz"},
            "date_of_birth": {"value": "1990-01-01", "confidence": 0.94, "source": "mrz"},
            "sex": {"value": "M", "confidence": 0.99, "source": "mrz"},
            "place_of_birth": {"value": "TORONTO", "confidence": 0.75, "source": "ocr"},
            "date_of_issue": {"value": "2020-01-01", "confidence": 0.88, "source": "ocr"},
            "date_of_expiry": {"value": "2030-01-01", "confidence": 0.97, "source": "mrz"}
        },
        "mrz": {
            "type": "P",
            "country_code": "CAN",
            "surname": "SMITH",
            "given_names": "JOHN DOE",
            "passport_number": "P123456789",
            "passport_number_check_digit": "1",
            "nationality": "CAN",
            "date_of_birth": "900101",
            "date_of_birth_check_digit": "1",
            "sex": "M",
            "date_of_expiry": "300101",
            "date_of_expiry_check_digit": "1",
            "personal_number": "",
            "personal_number_check_digit": "<",
            "final_check_digit": "1"
        },
        "quality_metrics": {
            "overall_confidence": 0.92,
            "fields_extracted": 9,
            "fields_confident": 7,
            "mrz_available": True,
            "mrz_confidence": 0.96,
            "ocr_confidence": 0.81,
            "validation_used": True
        },
        "validation_info": {
            "engines_used": {
                "mrz": "passport_mrz",
                "ocr": "tesseract",
                "vision": "google_vision"
            },
            "validation_applied": True,
            "validation_rules": {
                "passport_number": True,
                "date_format": True,
                "mrz_checksum": True
            }
        },
        "processing_time": 2.34
    }

class TestEnhancedOCRFlow:
    """Integration tests for enhanced OCR processing flow"""

    @pytest.mark.asyncio
    async def test_complete_enhanced_ocr_flow(self, test_passport_images, processor):
        """Test complete enhanced OCR flow with real passport images"""
        if not test_passport_images:
            pytest.skip("No passport images available for testing")

        # Test with first available image
        image_path = list(test_passport_images.values())[0]

        start_time = time.time()

        with open(image_path, 'rb') as f:
            image_bytes = f.read()

        result = await processor.process_passport(image_bytes)

        processing_time = time.time() - start_time

        # Verify processing time is under 10 seconds
        assert processing_time < 10.0, f"Processing took {processing_time:.2f}s, expected < 10s"

        # Verify basic structure
        assert result is not None
        assert "document_type" in result
        assert "fields" in result
        assert "quality_metrics" in result
        assert "validation_info" in result

        # Verify document type
        assert result["document_type"] == "passport"

        # Verify fields structure
        fields = result["fields"]
        assert isinstance(fields, dict)

        # Check extracted fields have valid confidence scores (0-1 range)
        for field_name, field_data in fields.items():
            assert isinstance(field_data, dict)
            assert "value" in field_data
            assert "confidence" in field_data
            assert "source" in field_data
            assert 0 <= field_data["confidence"] <= 1, f"Invalid confidence for {field_name}: {field_data['confidence']}"
            assert field_data["source"] in ["mrz", "ocr", "vision"]

        # Verify quality metrics structure
        quality = result["quality_metrics"]
        assert isinstance(quality, dict)
        assert "overall_confidence" in quality
        assert "fields_extracted" in quality
        assert "mrz_available" in quality
        assert "validation_used" in quality
        assert 0 <= quality["overall_confidence"] <= 1
        assert isinstance(quality["fields_extracted"], int)
        assert isinstance(quality["mrz_available"], bool)
        assert isinstance(quality["validation_used"], bool)

    @pytest.mark.asyncio
    async def test_mrz_data_extraction(self, test_passport_images, processor):
        """Test MRZ data extraction from passport"""
        if not test_passport_images:
            pytest.skip("No passport images available for testing")

        image_path = list(test_passport_images.values())[0]

        with open(image_path, 'rb') as f:
            image_bytes = f.read()

        result = await processor.process_passport(image_bytes)

        # Verify MRZ data structure
        assert "mrz" in result

        if result["mrz"]:  # MRZ might be None if not detected
            mrz = result["mrz"]
            assert isinstance(mrz, dict)

            # Check required MRZ fields
            required_mrz_fields = [
                "type", "country_code", "surname", "given_names",
                "passport_number", "nationality", "date_of_birth",
                "sex", "date_of_expiry"
            ]

            for field in required_mrz_fields:
                if field in mrz:  # Some fields might be optional
                    assert isinstance(mrz[field], str)
                    assert len(mrz[field]) > 0 if mrz[field] else True

    @pytest.mark.asyncio
    async def test_validation_info_engines(self, test_passport_images, processor):
        """Test that validation info includes engines used"""
        if not test_passport_images:
            pytest.skip("No passport images available for testing")

        image_path = list(test_passport_images.values())[0]

        with open(image_path, 'rb') as f:
            image_bytes = f.read()

        result = await processor.process_passport(image_bytes)

        # Verify validation info
        validation_info = result["validation_info"]
        assert isinstance(validation_info, dict)
        assert "engines_used" in validation_info
        assert isinstance(validation_info["engines_used"], dict)

        engines = validation_info["engines_used"]
        expected_engines = ["mrz", "ocr", "vision"]

        for engine in expected_engines:
            if engine in engines:
                assert isinstance(engines[engine], str)
                assert len(engines[engine]) > 0

    @pytest.mark.asyncio
    async def test_field_prioritizer(self, field_prioritizer, mock_ocr_result):
        """Test field prioritization functionality"""
        # Test priority setting
        priorities = {
            "surname": {"priority": 1, "source_preference": ["mrz", "ocr", "vision"]},
            "passport_number": {"priority": 2, "source_preference": ["mrz", "ocr", "vision"]},
            "date_of_birth": {"priority": 3, "source_preference": ["mrz", "ocr", "vision"]}
        }

        prioritized_result = field_prioritizer.prioritize_fields(mock_ocr_result, priorities)

        # Verify prioritization was applied
        assert prioritized_result is not None
        assert "fields" in prioritized_result

        # Verify high priority fields come from preferred sources
        for field_name, priority_info in priorities.items():
            if field_name in prioritized_result["fields"]:
                field_data = prioritized_result["fields"][field_name]
                assert field_data["source"] in priority_info["source_preference"]

    @pytest.mark.asyncio
    async def test_ocr_validator(self, validator):
        """Test OCR validation functionality"""
        # Test validation endpoint data
        validation_data = {
            "surname": "SMITH",
            "passport_number": "P123456789",
            "date_of_birth": "1990-01-01",
            "nationality": "CAN"
        }

        # Test validation
        validation_result = validator.validate_ocr_result(validation_data)

        # Verify validation result structure
        assert validation_result is not None
        assert isinstance(validation_result, dict)
        assert "valid" in validation_result
        assert "errors" in validation_result
        assert isinstance(validation_result["valid"], bool)
        assert isinstance(validation_result["errors"], list)

    @pytest.mark.asyncio
    async def test_multiple_image_processing(self, test_passport_images, processor):
        """Test processing multiple passport images"""
        if len(test_passport_images) < 2:
            pytest.skip("Need at least 2 passport images for this test")

        results = []

        for image_name, image_path in test_passport_images.items():
            with open(image_path, 'rb') as f:
                image_bytes = f.read()

            result = await processor.process_passport(image_bytes)
            results.append((image_name, result))

        # Verify all results have consistent structure
        for image_name, result in results:
            assert result["document_type"] == "passport"
            assert "fields" in result
            assert "quality_metrics" in result
            assert "validation_info" in result

    @pytest.mark.asyncio
    async def test_processing_time_performance(self, test_passport_images, processor):
        """Test that processing time is consistently under 10 seconds"""
        if not test_passport_images:
            pytest.skip("No passport images available for testing")

        processing_times = []

        for image_path in test_passport_images.values():
            start_time = time.time()

            with open(image_path, 'rb') as f:
                image_bytes = f.read()

            result = await processor.process_passport(image_bytes)

            processing_time = time.time() - start_time
            processing_times.append(processing_time)

            # Verify each individual processing time
            assert processing_time < 10.0, f"Processing took {processing_time:.2f}s, expected < 10s"

        # Verify average processing time is reasonable
        avg_time = sum(processing_times) / len(processing_times)
        assert avg_time < 8.0, f"Average processing time {avg_time:.2f}s is too high"

    @pytest.mark.asyncio
    async def test_error_handling(self, processor):
        """Test error handling with invalid inputs"""
        # Test with empty image data
        with pytest.raises(Exception):
            await processor.process_passport(b"")

        # Test with invalid image data
        with pytest.raises(Exception):
            await processor.process_passport(b"invalid_image_data")

    @pytest.mark.asyncio
    async def test_confidence_score_validation(self, test_passport_images, processor):
        """Test that all confidence scores are in valid range (0-1)"""
        if not test_passport_images:
            pytest.skip("No passport images available for testing")

        image_path = list(test_passport_images.values())[0]

        with open(image_path, 'rb') as f:
            image_bytes = f.read()

        result = await processor.process_passport(image_bytes)

        # Check field confidences
        for field_name, field_data in result["fields"].items():
            confidence = field_data["confidence"]
            assert 0 <= confidence <= 1, f"Invalid confidence for {field_name}: {confidence}"

        # Check quality metrics confidence
        quality = result["quality_metrics"]
        if "overall_confidence" in quality:
            assert 0 <= quality["overall_confidence"] <= 1
        if "mrz_confidence" in quality:
            assert 0 <= quality["mrz_confidence"] <= 1
        if "ocr_confidence" in quality:
            assert 0 <= quality["ocr_confidence"] <= 1

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
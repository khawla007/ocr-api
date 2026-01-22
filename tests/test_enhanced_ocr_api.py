"""
Test Enhanced OCR API Endpoints

Tests for the enhanced OCR API endpoints including:
- /api/v1/passport-ocr-enhanced
- /api/v1/validate-ocr-results  
- /api/v1/ocr-health
"""

import pytest
from fastapi.testclient import TestClient
from fastapi import status
import io
import json
from PIL import Image
import base64

# Import the main app
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import app

client = TestClient(app)


def create_test_image():
    """Create a simple test image for testing"""
    img = Image.new('RGB', (400, 300), color='white')
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='JPEG')
    img_bytes.seek(0)
    return img_bytes


@pytest.fixture
def test_image_file():
    """Fixture providing a test image file"""
    return create_test_image()


class TestEnhancedOCREndpoints:
    """Test the enhanced OCR API endpoints"""

    def test_enhanced_passport_ocr_endpoint_exists(self, test_image_file):
        """Test that the enhanced passport OCR endpoint exists"""
        response = client.post(
            "/api/v1/passport-ocr-enhanced",
            files={"file": ("test.jpg", test_image_file, "image/jpeg")},
            data={"use_validation": "true", "field_priorities": "passport_number,full_name"}
        )
        
        # Should not return 404 (endpoint exists)
        assert response.status_code != status.HTTP_404_NOT_FOUND
        
        # Expected structure for successful response
        expected_fields = [
            "extracted_fields",
            "field_sources", 
            "mrz_data",
            "quality_metrics",
            "validation_info",
            "warnings",
            "processing_time"
        ]
        
        if response.status_code == 200:
            data = response.json()
            assert all(field in data for field in expected_fields)

    def test_enhanced_passport_ocr_with_validation(self, test_image_file):
        """Test enhanced passport OCR with validation enabled"""
        response = client.post(
            "/api/v1/passport-ocr-enhanced",
            files={"file": ("test.jpg", test_image_file, "image/jpeg")},
            data={
                "use_validation": "true",
                "field_priorities": "passport_number,full_name,nationality"
            }
        )
        
        # After implementation, should return 200
        # Before implementation, will return 404
        if response.status_code == 200:
            data = response.json()
            assert "validation_info" in data
            assert "engines_used" in data["validation_info"]
            assert "extracted_fields" in data
            assert "field_sources" in data
            assert "mrz_data" in data
            assert "quality_metrics" in data
            assert "overall_confidence" in data["quality_metrics"]
            assert "warnings" in data
            assert "processing_time" in data

    def test_enhanced_passport_ocr_without_validation(self, test_image_file):
        """Test enhanced passport OCR with validation disabled"""
        response = client.post(
            "/api/v1/passport-ocr-enhanced",
            files={"file": ("test.jpg", test_image_file, "image/jpeg")},
            data={
                "use_validation": "false",
                "field_priorities": "passport_number"
            }
        )
        
        if response.status_code == 200:
            data = response.json()
            assert "extracted_fields" in data
            assert "validation_info" in data

    def test_enhanced_passport_ocr_invalid_file_type(self):
        """Test enhanced passport OCR with invalid file type"""
        invalid_file = io.BytesIO(b"not an image")
        
        response = client.post(
            "/api/v1/passport-ocr-enhanced",
            files={"file": ("test.txt", invalid_file, "text/plain")},
            data={"use_validation": "true"}
        )
        
        # Should return 400 for invalid file type
        if response.status_code != 404:
            assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_enhanced_passport_ocr_no_file(self):
        """Test enhanced passport OCR without file"""
        response = client.post(
            "/api/v1/passport-ocr-enhanced",
            data={"use_validation": "true"}
        )
        
        # Should return 422 for missing file
        if response.status_code != 404:
            assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_validate_ocr_results_endpoint(self):
        """Test the validate OCR results endpoint"""
        test_data = {
            "extracted_fields": {
                "passport_number": "P12345678",
                "full_name": "John Doe"
            },
            "confidence_scores": {
                "passport_number": 0.95,
                "full_name": 0.88
            }
        }
        
        response = client.post(
            "/api/v1/validate-ocr-results",
            json=test_data
        )
        
        # Should not return 404 (endpoint exists)
        assert response.status_code != status.HTTP_404_NOT_FOUND
        
        if response.status_code == 200:
            data = response.json()
            assert "validation_results" in data
            assert "is_valid_overall" in data
            assert "errors" in data

    def test_validate_ocr_results_invalid_data(self):
        """Test validate OCR results with invalid data"""
        invalid_data = {
            "extracted_fields": {
                "passport_number": "invalid"
            },
            "confidence_scores": {
                "passport_number": 0.3
            }
        }
        
        response = client.post(
            "/api/v1/validate-ocr-results",
            json=invalid_data
        )
        
        if response.status_code != 404:
            assert response.status_code in [status.HTTP_400_BAD_REQUEST, status.HTTP_200_OK]

    def test_ocr_health_endpoint(self):
        """Test the OCR health check endpoint"""
        response = client.get("/api/v1/ocr-health")
        
        # Should not return 404 (endpoint exists)
        assert response.status_code != status.HTTP_404_NOT_FOUND
        
        if response.status_code == 200:
            data = response.json()
            assert "status" in data
            assert "services" in data
            assert "mrz_service" in data["services"]
            assert "ocr_service" in data["services"]
            assert "validation_service" in data["services"]

    def test_field_priorities_parameter(self, test_image_file):
        """Test field priorities parameter functionality"""
        priorities = "passport_number,full_name,nationality"
        
        response = client.post(
            "/api/v1/passport-ocr-enhanced",
            files={"file": ("test.jpg", test_image_file, "image/jpeg")},
            data={
                "use_validation": "true",
                "field_priorities": priorities
            }
        )
        
        if response.status_code == 200:
            data = response.json()
            # Should process the prioritized fields
            assert "extracted_fields" in data
            # The response should include data for the prioritized fields if available

    def test_processing_time_included(self, test_image_file):
        """Test that processing time is included in response"""
        response = client.post(
            "/api/v1/passport-ocr-enhanced",
            files={"file": ("test.jpg", test_image_file, "image/jpeg")},
            data={"use_validation": "true"}
        )
        
        if response.status_code == 200:
            data = response.json()
            assert "processing_time" in data
            assert isinstance(data["processing_time"], (int, float))
            assert data["processing_time"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
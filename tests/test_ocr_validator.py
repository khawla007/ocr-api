"""
Tests for OCR Validator module

Tests cross-engine OCR validation functionality.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from typing import Dict, Any

from app.ocr.ocr_validator import OCRValidator
from app.utils.confidence_scoring import ConfidenceScorer


class TestConfidenceScorer:
    """Test the ConfidenceScorer class"""

    def test_normalize_confidence_paddleocr(self):
        """Test normalizing PaddleOCR confidence scores (0-1 range)"""
        scorer = ConfidenceScorer()

        # Test typical values
        assert scorer.normalize_confidence(0.85, 'paddleocr') == 0.85
        assert scorer.normalize_confidence(0.0, 'paddleocr') == 0.0
        assert scorer.normalize_confidence(1.0, 'paddleocr') == 1.0

        # Test edge cases (clamping)
        assert scorer.normalize_confidence(-0.1, 'paddleocr') == 0.0
        assert scorer.normalize_confidence(1.1, 'paddleocr') == 1.0

    def test_normalize_confidence_tesseract(self):
        """Test normalizing Tesseract confidence scores (0-100 range)"""
        scorer = ConfidenceScorer()

        # Test typical values
        assert scorer.normalize_confidence(85, 'tesseract') == 0.85
        assert scorer.normalize_confidence(50, 'tesseract') == 0.5
        assert scorer.normalize_confidence(100, 'tesseract') == 1.0
        assert scorer.normalize_confidence(0, 'tesseract') == 0.0

        # Test edge cases (clamping)
        assert scorer.normalize_confidence(-10, 'tesseract') == 0.0
        assert scorer.normalize_confidence(150, 'tesseract') == 1.0

    def test_normalize_confidence_invalid_engine(self):
        """Test error handling for invalid engine names"""
        scorer = ConfidenceScorer()

        with pytest.raises(ValueError, match="Unsupported OCR engine"):
            scorer.normalize_confidence(0.5, 'invalid_engine')

    def test_normalize_ocr_result(self):
        """Test normalizing a complete OCR result"""
        scorer = ConfidenceScorer()

        # Tesseract result (0-100 range)
        result = {
            'average_confidence': 80,
            'confidence_scores': [90, 70, 85],
            'text_blocks': [
                {'text': 'Hello', 'confidence': 90},
                {'text': 'World', 'confidence': 70}
            ]
        }

        normalized = scorer.normalize_ocr_result(result, 'tesseract')

        # Check normalized values
        assert normalized['average_confidence'] == 0.8
        assert normalized['confidence_scores'] == [0.9, 0.7, 0.85]
        assert normalized['text_blocks'][0]['confidence'] == 0.9
        assert normalized['text_blocks'][1]['confidence'] == 0.7
        assert normalized['engine'] == 'tesseract'
        assert normalized['confidence_normalized'] is True

    def test_calculate_text_similarity(self):
        """Test text similarity calculation"""
        scorer = ConfidenceScorer()

        # Identical texts
        assert scorer._calculate_text_similarity('hello world', 'hello world') == 1.0

        # Completely different texts
        assert scorer._calculate_text_similarity('hello', 'world') < 0.5

        # Similar texts
        similarity = scorer._calculate_text_similarity('hello world', 'hello there')
        assert 0 < similarity < 1

        # Empty texts
        assert scorer._calculate_text_similarity('', '') == 1.0
        assert scorer._calculate_text_similarity('hello', '') == 0.0
        assert scorer._calculate_text_similarity('', 'world') == 0.0

    def test_find_consensus_results(self):
        """Test consensus finding among multiple results"""
        scorer = ConfidenceScorer()

        # Results with consensus
        results = [
            {
                'engine': 'paddleocr',
                'average_confidence': 0.9,
                'full_text': 'PASSPORT\nJohn Doe\n123456789'
            },
            {
                'engine': 'easyocr',
                'average_confidence': 0.85,
                'full_text': 'PASSPORT\nJohn Doe\n123456789'
            },
            {
                'engine': 'tesseract',
                'average_confidence': 0.88,
                'full_text': 'PASSPORT\nJohn Doe\n123456789'
            }
        ]

        consensus = scorer.find_consensus_results(results)

        assert consensus['has_consensus'] is True
        assert consensus['agreement_level'] > 0.8
        assert consensus['consensus_text'] == 'PASSPORT\nJohn Doe\n123456789'
        assert len(consensus['engines_agree']) == 3

    def test_find_consensus_no_agreement(self):
        """Test consensus finding with no agreement"""
        scorer = ConfidenceScorer()

        # Results with no consensus
        results = [
            {
                'engine': 'paddleocr',
                'average_confidence': 0.9,
                'full_text': 'PASSPORT\nJohn Doe\n123456789'
            },
            {
                'engine': 'easyocr',
                'average_confidence': 0.85,
                'full_text': 'Completely different text'
            }
        ]

        consensus = scorer.find_consensus_results(results, text_similarity_threshold=0.8)

        assert consensus['has_consensus'] is False
        assert consensus['agreement_level'] < 0.8
        assert consensus['best_result']['engine'] == 'paddleocr'  # Highest confidence


class TestOCRValidator:
    """Test the OCRValidator class"""

    def test_init_default_engines(self):
        """Test validator initialization with default engines"""
        validator = OCRValidator()

        assert 'paddleocr' in validator.enable_engines
        assert 'easyocr' in validator.enable_engines
        assert 'tesseract' in validator.enable_engines

    def test_init_custom_engines(self):
        """Test validator initialization with custom engine list"""
        validator = OCRValidator(enable_engines=['paddleocr', 'tesseract'])

        assert validator.enable_engines == ['paddleocr', 'tesseract']

    @patch('app.ocr.ocr_validator.OCRProcessor')
    def test_check_engine_availability_paddleocr(self, mock_processor):
        """Test PaddleOCR availability check"""
        # Mock successful PaddleOCR initialization
        mock_processor.return_value = Mock()

        validator = OCRValidator()

        assert 'paddleocr' in validator.processors
        assert validator.engine_status['paddleocr'] == 'available'

    def test_check_engine_availability_easyocr(self):
        """Test EasyOCR availability check (unavailable environment)"""
        validator = OCRValidator(enable_engines=['paddleocr', 'easyocr'])

        # EasyOCR should be marked as unavailable since it's not installed
        assert validator.engine_status.get('easyocr', '').startswith('unavailable')

    def test_mock_paddleocr_result(self):
        """Test running PaddleOCR with mocked result"""
        validator = OCRValidator(enable_engines=['paddleocr'])

        # Mock the processor
        mock_processor = Mock()
        mock_result = {
            'success': True,
            'text_blocks': [
                {'text': 'PASSPORT', 'confidence': 0.95},
                {'text': 'John Doe', 'confidence': 0.90}
            ],
            'full_text': 'PASSPORT\nJohn Doe',
            'confidence_scores': [0.95, 0.90],
            'average_confidence': 0.925
        }
        mock_processor.extract_text_from_image.return_value = mock_result
        validator.processors['paddleocr'] = mock_processor

        # Create test image bytes
        test_image = b'\x89PNG\r\n\x1a\n...'  # Minimal PNG header

        result = validator._run_paddleocr(test_image)

        assert result['success'] is True
        assert result['full_text'] == 'PASSPORT\nJohn Doe'
        assert result['average_confidence'] == 0.925

    def test_cross_engine_validation(self):
        """Test the complete cross-engine validation workflow"""
        validator = OCRValidator(enable_engines=['paddleocr'])

        # Mock PaddleOCR processor
        mock_processor = Mock()
        mock_result = {
            'success': True,
            'text_blocks': [
                {'text': 'PASSPORT', 'confidence': 0.95},
                {'text': 'John Doe', 'confidence': 0.90},
                {'text': 'USA', 'confidence': 0.85}
            ],
            'full_text': 'PASSPORT\nJohn Doe\nUSA',
            'confidence_scores': [0.95, 0.90, 0.85],
            'average_confidence': 0.9
        }
        mock_processor.extract_text_from_image.return_value = mock_result
        validator.processors['paddleocr'] = mock_processor

        # Create test image bytes
        test_image = b'\x89PNG\r\n\x1a\n...'  # Minimal PNG header

        # Run validation
        result = validator.validate_with_multiple_engines(test_image)

        # Verify structure
        assert 'success' in result
        assert 'best_result' in result
        assert 'validation_metadata' in result
        assert 'has_consensus' in result
        assert 'agreement_level' in result

        # With only one engine, consensus logic still works
        assert result['success'] is True
        assert result['best_result']['full_text'] == 'PASSPORT\nJohn Doe\nUSA'
        assert result['validation_metadata']['engines_tried'] == ['paddleocr']
        assert result['validation_metadata']['total_engines_run'] == 1
        assert result['validation_metadata']['successful_engines'] == 1

    def test_get_available_engines(self):
        """Test getting list of available engines"""
        validator = OCRValidator(enable_engines=['paddleocr'])

        # Mock PaddleOCR as available
        validator.engine_status['paddleocr'] = 'available'
        validator.engine_status['easyocr'] = 'unavailable: not installed'

        available = validator.get_available_engines()

        assert 'paddleocr' in available
        assert 'easyocr' not in available

    def test_get_engine_status(self):
        """Test getting engine status dictionary"""
        validator = OCRValidator()

        status = validator.get_engine_status()

        assert isinstance(status, dict)
        assert 'paddleocr' in status
        assert len(status) == 3  # All three engines should be present

    def test_normalize_tesseract_result_integration(self):
        """Test integration of confidence scoring with Tesseract results"""
        # Create a mock Tesseract result
        tesseract_result = {
            'success': True,
            'text_blocks': [
                {'text': 'PASSEPORT', 'confidence': 95},  # Tesseract uses 0-100
                {'text': 'John Doe', 'confidence': 88}
            ],
            'full_text': 'PASSEPORT\nJohn Doe',
            'confidence_scores': [95, 88],
            'average_confidence': 91.5
        }

        # Normalize using the scorer
        scorer = ConfidenceScorer()
        normalized = scorer.normalize_ocr_result(tesseract_result, 'tesseract')

        # Verify normalization
        assert normalized['average_confidence'] == 0.915
        assert normalized['confidence_scores'] == [0.95, 0.88]
        assert normalized['text_blocks'][0]['confidence'] == 0.95
        assert normalized['engine'] == 'tesseract'
        assert normalized['confidence_normalized'] is True

    def test_consensus_with_different_confidence_ranges(self):
        """Test consensus finding with engines using different confidence ranges"""
        scorer = ConfidenceScorer()

        # Mock results from different engines with different confidence ranges
        results = [
            {
                'engine': 'paddleocr',
                'average_confidence': 0.9,  # 0-1 range
                'full_text': 'PASSPORT\nJohn Doe\nA12345678'
            },
            {
                'engine': 'easyocr',
                'average_confidence': 0.88,  # 0-1 range
                'full_text': 'PASSPORT\nJohn Doe\nA12345678'
            },
            {
                'engine': 'tesseract',
                'average_confidence': 92,  # 0-100 range
                'full_text': 'PASSPORT\nJohn Doe\nA12345678'
            }
        ]

        # Normalize all results first
        normalized_results = []
        for result in results:
            if result['engine'] == 'tesseract':
                normalized = scorer.normalize_ocr_result(result, 'tesseract')
            else:
                normalized = scorer.normalize_ocr_result(result, result['engine'])
            normalized_results.append(normalized)

        # Find consensus
        consensus = scorer.find_consensus_results(normalized_results)

        # Verify consensus detection
        assert consensus['has_consensus'] is True
        assert consensus['agreement_level'] >= 0.8
        assert len(consensus['engines_agree']) == 3
        assert consensus['consensus_text'] == 'PASSPORT\nJohn Doe\nA12345678'
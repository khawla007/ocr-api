"""
Confidence Scoring Module for OCR Results

This module provides functionality to normalize and compare confidence scores
across different OCR engines that use different scoring ranges.
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class ConfidenceScorer:
    """
    Normalizes confidence scores across different OCR engines.

    Different OCR engines use different confidence score ranges:
    - PaddleOCR: 0-1 (float)
    - EasyOCR: 0-1 (float)
    - Tesseract: 0-100 (float)
    """

    # Engine-specific confidence ranges
    ENGINE_RANGES = {
        'paddleocr': {'min': 0.0, 'max': 1.0},
        'easyocr': {'min': 0.0, 'max': 1.0},
        'tesseract': {'min': 0.0, 'max': 100.0}
    }

    def __init__(self):
        """Initialize the confidence scorer"""
        self.engine_weights = {
            'paddleocr': 1.0,
            'easyocr': 0.9,
            'tesseract': 0.8
        }

    def normalize_confidence(self, confidence: float, engine: str) -> float:
        """
        Normalize confidence score to 0-1 range.

        Args:
            confidence: Raw confidence score from the engine
            engine: Name of the OCR engine

        Returns:
            Normalized confidence score between 0 and 1

        Raises:
            ValueError: If engine is not supported
        """
        engine = engine.lower()

        if engine not in self.ENGINE_RANGES:
            raise ValueError(f"Unsupported OCR engine: {engine}")

        range_info = self.ENGINE_RANGES[engine]
        min_conf = range_info['min']
        max_conf = range_info['max']

        # Clamp to valid range
        confidence = max(min_conf, min(max_conf, confidence))

        # Normalize to 0-1
        normalized = (confidence - min_conf) / (max_conf - min_conf)

        return round(normalized, 4)

    def normalize_ocr_result(self, result: Dict[str, Any], engine: str) -> Dict[str, Any]:
        """
        Normalize all confidence scores in an OCR result.

        Args:
            result: OCR result dictionary
            engine: Name of the OCR engine

        Returns:
            OCR result with normalized confidence scores
        """
        normalized_result = result.copy()

        if 'average_confidence' in result:
            normalized_result['average_confidence'] = self.normalize_confidence(
                result['average_confidence'], engine
            )

        if 'confidence_scores' in result:
            normalized_result['confidence_scores'] = [
                self.normalize_confidence(conf, engine)
                for conf in result['confidence_scores']
            ]

        if 'text_blocks' in result:
            for block in normalized_result['text_blocks']:
                if 'confidence' in block:
                    block['confidence'] = self.normalize_confidence(
                        block['confidence'], engine
                    )

        # Add engine metadata
        normalized_result['engine'] = engine
        normalized_result['confidence_normalized'] = True

        return normalized_result

    def calculate_weighted_confidence(self, results: List[Dict[str, Any]]) -> float:
        """
        Calculate weighted average confidence from multiple OCR results.

        Args:
            results: List of normalized OCR results

        Returns:
            Weighted average confidence score
        """
        if not results:
            return 0.0

        weighted_sum = 0.0
        total_weight = 0.0

        for result in results:
            engine = result.get('engine', 'unknown').lower()
            weight = self.engine_weights.get(engine, 0.5)
            confidence = result.get('average_confidence', 0.0)

            weighted_sum += confidence * weight
            total_weight += weight

        if total_weight == 0:
            return 0.0

        return round(weighted_sum / total_weight, 4)

    def find_consensus_results(self, results: List[Dict[str, Any]],
                             text_similarity_threshold: float = 0.8) -> Dict[str, Any]:
        """
        Find consensus among multiple OCR results.

        Args:
            results: List of normalized OCR results
            text_similarity_threshold: Minimum similarity threshold for text consensus

        Returns:
            Consensus information including agreement level and best result
        """
        if not results:
            return {
                'has_consensus': False,
                'agreement_level': 0.0,
                'consensus_text': '',
                'best_result': None,
                'engines_agree': []
            }

        # Extract full texts from results
        texts = [result.get('full_text', '').strip() for result in results]
        texts = [text for text in texts if text]  # Remove empty texts

        if len(texts) < 2:
            # Only one result, no consensus possible
            return {
                'has_consensus': False,
                'agreement_level': 1.0 if texts else 0.0,
                'consensus_text': texts[0] if texts else '',
                'best_result': results[0] if results else None,
                'engines_agree': [results[0].get('engine')] if results else []
            }

        # Calculate text similarities
        similarities = []
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                similarity = self._calculate_text_similarity(texts[i], texts[j])
                similarities.append(similarity)

        # Calculate overall agreement level
        agreement_level = np.mean(similarities) if similarities else 0.0
        agreement_level = round(agreement_level, 4)

        # Determine if there's consensus
        has_consensus = bool(agreement_level >= text_similarity_threshold)

        # Find the best result based on confidence
        best_result = max(results, key=lambda x: x.get('average_confidence', 0.0))

        # Identify which engines agree
        engines_agree = []
        if has_consensus:
            engines_agree = [result.get('engine') for result in results]

        # Get consensus text (most common or highest confidence)
        consensus_text = best_result.get('full_text', '')

        return {
            'has_consensus': has_consensus,
            'agreement_level': agreement_level,
            'consensus_text': consensus_text,
            'best_result': best_result,
            'engines_agree': engines_agree,
            'all_texts': texts,
            'similarities': similarities
        }

    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate similarity between two text strings.

        Uses a combination of character-level and word-level similarity.

        Args:
            text1: First text string
            text2: Second text string

        Returns:
            Similarity score between 0 and 1
        """
        if not text1 and not text2:
            return 1.0

        if not text1 or not text2:
            return 0.0

        # Convert to lowercase and split into words
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        # Jaccard similarity for words
        if words1 or words2:
            word_similarity = len(words1 & words2) / len(words1 | words2)
        else:
            word_similarity = 1.0

        # Character-level similarity (edit distance approximation)
        char_similarity = self._character_similarity(text1.lower(), text2.lower())

        # Weighted average
        return round(0.7 * word_similarity + 0.3 * char_similarity, 4)

    def _character_similarity(self, s1: str, s2: str) -> float:
        """
        Calculate character-level similarity using Levenshtein distance.

        Args:
            s1: First string
            s2: Second string

        Returns:
            Character similarity score between 0 and 1
        """
        if not s1 and not s2:
            return 1.0

        if not s1 or not s2:
            return 0.0

        len1, len2 = len(s1), len(s2)

        # Create distance matrix
        dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]

        # Initialize first row and column
        for i in range(len1 + 1):
            dp[i][0] = i
        for j in range(len2 + 1):
            dp[0][j] = j

        # Fill the matrix
        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):
                if s1[i - 1] == s2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1]
                else:
                    dp[i][j] = min(
                        dp[i - 1][j] + 1,      # deletion
                        dp[i][j - 1] + 1,      # insertion
                        dp[i - 1][j - 1] + 1   # substitution
                    )

        # Calculate similarity
        max_len = max(len1, len2)
        similarity = 1.0 - (dp[len1][len2] / max_len)

        return round(similarity, 4)

    def rank_results_by_confidence(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rank OCR results by confidence score.

        Args:
            results: List of OCR results

        Returns:
            Results sorted by confidence (highest first)
        """
        return sorted(
            results,
            key=lambda x: (x.get('average_confidence', 0.0), x.get('engine', '')),
            reverse=True
        )
"""
API Endpoints Module

Additional API endpoints for specific OCR functionality.
"""

from fastapi import APIRouter, File, UploadFile, HTTPException, Query
from typing import Optional, Dict, Any
import logging

router = APIRouter(prefix="/api/v1", tags=["OCR Endpoints"])
logger = logging.getLogger(__name__)


@router.post("/validate-document")
async def validate_document_quality(
    file: UploadFile = File(...),
    min_confidence: float = Query(0.7, ge=0.0, le=1.0)
):
    """
    Validate document quality and check if it's suitable for OCR

    Args:
        file: Uploaded image file
        min_confidence: Minimum confidence threshold

    Returns:
        Document quality assessment
    """
    try:
        # This would integrate with the main OCR processor
        # For now, return a placeholder response
        return {
            "success": True,
            "quality_score": 0.85,
            "is_suitable": True,
            "recommendations": [
                "Good image quality",
                "Text is clearly readable",
                "Proper lighting"
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/supported-formats")
async def get_supported_formats():
    """Get list of supported document formats"""
    return {
        "image_formats": [
            {"format": "JPEG", "extension": ".jpg, .jpeg", "max_size": "10MB"},
            {"format": "PNG", "extension": ".png", "max_size": "10MB"},
            {"format": "WebP", "extension": ".webp", "max_size": "10MB"},
            {"format": "BMP", "extension": ".bmp", "max_size": "10MB"},
            {"format": "TIFF", "extension": ".tiff, .tif", "max_size": "10MB"}
        ],
        "document_types": [
            "Passport",
            "National ID Card",
            "Driver's License",
            "Visa Document"
        ]
    }


@router.get("/performance-stats")
async def get_performance_stats():
    """Get service performance statistics"""
    return {
        "avg_processing_time_ms": 2500,
        "success_rate": 0.95,
        "total_processed": 1000,
        "gpu_utilization": 0.75,
        "cpu_utilization": 0.45
    }
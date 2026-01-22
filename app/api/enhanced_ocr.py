"""
Enhanced OCR API Endpoints

This module provides enhanced OCR endpoints with validation, field prioritization,
and comprehensive result processing for passport documents.
"""

import logging
import time
from typing import Dict, Any, List, Optional
from fastapi import APIRouter, File, UploadFile, HTTPException, Query, Form
from pydantic import BaseModel, Field
import asyncio

# Import OCR modules
from app.ocr.paddle_ocr import OCRProcessor
from app.ocr.passport_eye_processor import PassportEyeProcessor
from app.ocr.field_extractor import FieldExtractor
from app.ocr.ocr_validator import OCRValidator
from app.utils.field_validator import FieldValidator
from app.utils.confidence_scoring import ConfidenceScorer

logger = logging.getLogger(__name__)

# Create router
enhanced_ocr_router = APIRouter(prefix="/api/v1", tags=["Enhanced OCR"])


# Pydantic models for request/response
class EnhancedPassportOCRRequest(BaseModel):
    """Request model for enhanced passport OCR"""
    use_validation: bool = Field(default=True, description="Enable multi-engine validation")
    field_priorities: str = Field(default="passport_number,full_name,nationality", 
                                description="Comma-separated list of fields to prioritize")


class OCRValidationRequest(BaseModel):
    """Request model for OCR result validation"""
    extracted_fields: Dict[str, str] = Field(description="Extracted field values")
    confidence_scores: Dict[str, float] = Field(description="Confidence scores for each field")
    field_sources: Optional[Dict[str, str]] = Field(default=None, description="Source of each field (mrz/ocr)")


class FieldExtractionResult(BaseModel):
    """Model for individual field extraction result"""
    value: str
    confidence: float
    source: str
    is_valid: bool
    validation_errors: List[str] = []


class MRZData(BaseModel):
    """Model for MRZ extraction results"""
    success: bool
    raw_fields: Dict[str, str] = {}
    confidence: float = 0.0
    error: Optional[str] = None


class QualityMetrics(BaseModel):
    """Model for quality metrics"""
    overall_confidence: float
    field_count: int
    valid_fields: int
    consensus_level: Optional[float] = None


class ValidationInfo(BaseModel):
    """Model for validation information"""
    engines_used: List[str]
    validation_time_ms: float
    cross_validation_passed: bool = False
    warnings: List[str] = []


class EnhancedPassportOCRResponse(BaseModel):
    """Response model for enhanced passport OCR"""
    success: bool
    message: str
    extracted_fields: Dict[str, FieldExtractionResult]
    field_sources: Dict[str, str]
    mrz_data: MRZData
    quality_metrics: QualityMetrics
    validation_info: ValidationInfo
    warnings: List[str]
    processing_time: float


class ValidationResult(BaseModel):
    """Model for individual field validation result"""
    field_name: str
    is_valid: bool
    confidence_score: float
    errors: List[str] = []
    suggestions: List[str] = []


class OCRValidationResponse(BaseModel):
    """Response model for OCR result validation"""
    success: bool
    validation_results: Dict[str, ValidationResult]
    is_valid_overall: bool
    errors: List[str]
    suggestions: List[str]


class OCRHealthResponse(BaseModel):
    """Response model for OCR health check"""
    status: str
    services: Dict[str, Dict[str, Any]]
    uptime: float
    version: str


# Global instances for performance
_ocr_processor: Optional[OCRProcessor] = None
_mrz_processor: Optional[PassportEyeProcessor] = None
_field_extractor: Optional[FieldExtractor] = None
_ocr_validator: Optional[OCRValidator] = None
_field_validator: Optional[FieldValidator] = None
_confidence_scorer: Optional[ConfidenceScorer] = None


def get_ocr_processor() -> OCRProcessor:
    """Get or create OCR processor instance"""
    global _ocr_processor
    if _ocr_processor is None:
        _ocr_processor = OCRProcessor()
    return _ocr_processor


def get_mrz_processor() -> PassportEyeProcessor:
    """Get or create MRZ processor instance"""
    global _mrz_processor
    if _mrz_processor is None:
        _mrz_processor = PassportEyeProcessor()
    return _mrz_processor


def get_field_extractor() -> FieldExtractor:
    """Get or create field extractor instance"""
    global _field_extractor
    if _field_extractor is None:
        _field_extractor = FieldExtractor()
    return _field_extractor


def get_ocr_validator() -> OCRValidator:
    """Get or create OCR validator instance"""
    global _ocr_validator
    if _ocr_validator is None:
        _ocr_validator = OCRValidator()
    return _ocr_validator


def get_field_validator() -> FieldValidator:
    """Get or create field validator instance"""
    global _field_validator
    if _field_validator is None:
        _field_validator = FieldValidator()
    return _field_validator


def get_confidence_scorer() -> ConfidenceScorer:
    """Get or create confidence scorer instance"""
    global _confidence_scorer
    if _confidence_scorer is None:
        _confidence_scorer = ConfidenceScorer()
    return _confidence_scorer


def parse_field_priorities(priorities_str: str) -> List[str]:
    """Parse comma-separated field priorities"""
    if not priorities_str:
        return []
    return [field.strip() for field in priorities_str.split(',') if field.strip()]


def calculate_overall_confidence(field_results: Dict[str, FieldExtractionResult]) -> float:
    """Calculate overall confidence from field results"""
    if not field_results:
        return 0.0
    
    confidences = [result.confidence for result in field_results.values()]
    return sum(confidences) / len(confidences)


@enhanced_ocr_router.post("/passport-ocr-enhanced", response_model=EnhancedPassportOCRResponse)
async def enhanced_passport_ocr(
    file: UploadFile = File(..., description="Passport image file"),
    use_validation: bool = Form(True, description="Enable multi-engine validation"),
    field_priorities: str = Form("passport_number,full_name,nationality", description="Field priorities")
):
    """
    Enhanced passport OCR with MRZ extraction, validation, and field prioritization.
    
    This endpoint provides comprehensive passport processing with:
    - MRZ extraction using PassportEye
    - Enhanced OCR with optional multi-engine validation
    - Field validation and confidence scoring
    - Source tracking (MRZ vs OCR)
    - Quality metrics and warnings
    
    Args:
        file: Passport image file
        use_validation: Enable cross-engine validation
        field_priorities: Comma-separated fields to prioritize
        
    Returns:
        Enhanced OCR results with comprehensive metadata
    """
    start_time = time.time()
    
    try:
        # Validate file
        if not file.content_type or not file.content_type.startswith('image/'):
            raise HTTPException(
                status_code=400,
                detail="Invalid file type. Please upload an image file."
            )
        
        # Read file content
        file_content = await file.read()
        if not file_content:
            raise HTTPException(
                status_code=400,
                detail="Empty file uploaded"
            )
        
        # Parse field priorities
        priorities = parse_field_priorities(field_priorities)
        
        # Initialize processors
        ocr_processor = get_ocr_processor()
        mrz_processor = get_mrz_processor()
        field_extractor = get_field_extractor()
        field_validator = get_field_validator()
        
        # Step 1: Extract MRZ data
        logger.info("Extracting MRZ data...")
        mrz_result = mrz_processor.extract_mrz(file_content)
        
        # Step 2: Run OCR with optional validation
        logger.info("Running OCR extraction...")
        if use_validation:
            # Use multi-engine validation
            ocr_validator = get_ocr_validator()
            ocr_result = ocr_validator.validate_with_multiple_engines(file_content)
            
            # Get best result
            if ocr_result.get('success') and ocr_result.get('best_result'):
                ocr_data = ocr_result['best_result']
                validation_engines = ocr_result['validation_metadata']['engines_tried']
                validation_time = ocr_result['validation_metadata']['total_processing_time']
                cross_validation_passed = ocr_result.get('has_consensus', False)
            else:
                # Fallback to single engine
                ocr_data = ocr_processor.extract_text_from_image(file_content)
                validation_engines = ['paddleocr']
                validation_time = 0.0
                cross_validation_passed = False
        else:
            # Single engine OCR
            ocr_data = ocr_processor.extract_text_from_image(file_content)
            validation_engines = ['paddleocr']
            validation_time = 0.0
            cross_validation_passed = False
        
        if not ocr_data.get('success', False):
            raise HTTPException(
                status_code=500,
                detail=f"OCR processing failed: {ocr_data.get('error', 'Unknown error')}"
            )
        
        # Step 3: Combine MRZ and OCR results
        logger.info("Combining MRZ and OCR results...")
        combined_result = field_extractor.combine_results(ocr_data, mrz_result)
        
        # Step 4: Validate extracted fields
        logger.info("Validating extracted fields...")
        extracted_fields = {}
        field_sources = {}
        warnings = []
        
        # Process each extracted field
        for field_name, field_value in combined_result.get('fields', {}).items():
            if field_value:
                # Validate field
                is_valid, validation_errors = field_validator.validate_field_by_name(
                    field_name, field_value
                )
                
                # Convert validation_errors to list format
                if validation_errors:
                    validation_errors = [validation_errors]
                else:
                    validation_errors = []
                
                # Get confidence score
                confidence = combined_result.get('confidence_scores', {}).get(field_name, 0.0)
                
                # Get source
                source = combined_result.get('sources', {}).get(field_name, 'ocr')
                
                # Check if field is in priorities
                priority_boost = 1.2 if field_name in priorities else 1.0
                adjusted_confidence = min(confidence * priority_boost, 1.0)
                
                # Add warnings for low confidence
                if adjusted_confidence < 0.7:
                    warnings.append(f"Low confidence for {field_name}: {adjusted_confidence:.2f}")
                
                extracted_fields[field_name] = FieldExtractionResult(
                    value=field_value,
                    confidence=adjusted_confidence,
                    source=source,
                    is_valid=is_valid,
                    validation_errors=validation_errors or []
                )
                
                field_sources[field_name] = source
        
        # Step 5: Calculate quality metrics
        total_fields = len(extracted_fields)
        valid_fields = len([f for f in extracted_fields.values() if f.is_valid])
        overall_confidence = calculate_overall_confidence(extracted_fields)
        
        quality_metrics = QualityMetrics(
            overall_confidence=overall_confidence,
            field_count=total_fields,
            valid_fields=valid_fields,
            consensus_level=ocr_result.get('agreement_level') if use_validation else None
        )
        
        # Step 6: Prepare validation info
        validation_info = ValidationInfo(
            engines_used=validation_engines,
            validation_time_ms=validation_time * 1000,
            cross_validation_passed=cross_validation_passed,
            warnings=[]
        )
        
        # Add validation warnings
        if not cross_validation_passed and use_validation:
            validation_info.warnings.append("Low consensus between OCR engines")
        
        if valid_fields < total_fields * 0.5:
            warnings.append("Less than 50% of fields passed validation")
        
        # Step 7: Prepare MRZ data
        mrz_data = MRZData(
            success=mrz_result.get('success', False),
            raw_fields=mrz_result.get('fields', {}),
            confidence=mrz_result.get('confidence', 0.0),
            error=mrz_result.get('error')
        )
        
        # Calculate total processing time
        processing_time = time.time() - start_time
        
        logger.info(f"Enhanced OCR completed in {processing_time:.2f}s")
        
        return EnhancedPassportOCRResponse(
            success=True,
            message="Passport processed successfully with enhanced OCR",
            extracted_fields=extracted_fields,
            field_sources=field_sources,
            mrz_data=mrz_data,
            quality_metrics=quality_metrics,
            validation_info=validation_info,
            warnings=warnings,
            processing_time=processing_time
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Enhanced passport OCR failed: {e}")
        processing_time = time.time() - start_time
        raise HTTPException(
            status_code=500,
            detail=f"Internal error during enhanced processing: {str(e)}"
        )


@enhanced_ocr_router.post("/validate-ocr-results", response_model=OCRValidationResponse)
async def validate_ocr_results(request: OCRValidationRequest):
    """
    Validate OCR extraction results using field validation rules.
    
    This endpoint performs comprehensive validation of extracted OCR fields,
    checking format, consistency, and providing suggestions for improvement.
    
    Args:
        request: OCR validation request with extracted fields and confidence scores
        
    Returns:
        Detailed validation results with errors and suggestions
    """
    try:
        field_validator = get_field_validator()
        confidence_scorer = get_confidence_scorer()
        
        validation_results = {}
        all_errors = []
        all_suggestions = []
        
        # Validate each field
        for field_name, field_value in request.extracted_fields.items():
            confidence = request.confidence_scores.get(field_name, 0.0)
            source = request.field_sources.get(field_name, 'unknown') if request.field_sources else 'unknown'
            
            # Perform field-specific validation
            is_valid, validation_errors = field_validator.validate_field_by_name(
                field_name, field_value
            )
            
            # Convert validation_errors to list format
            if validation_errors:
                validation_errors = [validation_errors]
            else:
                validation_errors = []
            
            # Generate suggestions based on errors
            suggestions = []
            if validation_errors:
                if "format" in str(validation_errors).lower():
                    suggestions.append(f"Check {field_name} format requirements")
                if "invalid" in str(validation_errors).lower():
                    suggestions.append(f"Verify {field_name} value accuracy")
                if confidence < 0.7:
                    suggestions.append(f"Low confidence for {field_name}, consider manual review")
            
            validation_results[field_name] = ValidationResult(
                field_name=field_name,
                is_valid=is_valid,
                confidence_score=confidence,
                errors=validation_errors or [],
                suggestions=suggestions
            )
            
            all_errors.extend(validation_errors or [])
            all_suggestions.extend(suggestions)
        
        # Determine overall validity
        valid_fields = len([r for r in validation_results.values() if r.is_valid])
        total_fields = len(validation_results)
        is_valid_overall = valid_fields == total_fields and total_fields > 0
        
        return OCRValidationResponse(
            success=True,
            validation_results=validation_results,
            is_valid_overall=is_valid_overall,
            errors=all_errors,
            suggestions=list(set(all_suggestions))  # Remove duplicates
        )
        
    except Exception as e:
        logger.error(f"OCR validation failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Validation failed: {str(e)}"
        )


@enhanced_ocr_router.get("/ocr-health", response_model=OCRHealthResponse)
async def ocr_health_check():
    """
    Comprehensive health check for OCR services.
    
    Returns detailed status information for all OCR components including
    MRZ processing, OCR engines, validation services, and field extraction.
    
    Returns:
        Comprehensive health status of all OCR services
    """
    try:
        # Check service status
        services = {}
        
        # MRZ Service
        try:
            mrz_processor = get_mrz_processor()
            services['mrz_service'] = {
                'status': 'healthy',
                'processor': 'PassportEye',
                'version': '0.3.0+'
            }
        except Exception as e:
            services['mrz_service'] = {
                'status': 'unhealthy',
                'error': str(e)
            }
        
        # OCR Service
        try:
            ocr_processor = get_ocr_processor()
            processor_info = ocr_processor.get_processing_info()
            services['ocr_service'] = {
                'status': 'healthy',
                'processor': 'PaddleOCR',
                'device': processor_info.get('device', 'unknown'),
                'version': processor_info.get('version', 'unknown')
            }
        except Exception as e:
            services['ocr_service'] = {
                'status': 'unhealthy',
                'error': str(e)
            }
        
        # Validation Service
        try:
            ocr_validator = get_ocr_validator()
            engine_status = ocr_validator.get_engine_status()
            available_engines = ocr_validator.get_available_engines()
            
            services['validation_service'] = {
                'status': 'healthy',
                'engines_available': available_engines,
                'engine_status': engine_status
            }
        except Exception as e:
            services['validation_service'] = {
                'status': 'unhealthy',
                'error': str(e)
            }
        
        # Field Extraction Service
        try:
            field_extractor = get_field_extractor()
            services['field_extraction'] = {
                'status': 'healthy',
                'components': ['OCRProcessor', 'PassportEyeProcessor', 'FieldValidator']
            }
        except Exception as e:
            services['field_extraction'] = {
                'status': 'unhealthy',
                'error': str(e)
            }
        
        # Determine overall status
        all_healthy = all(service['status'] == 'healthy' for service in services.values())
        overall_status = 'healthy' if all_healthy else 'degraded'
        
        return OCRHealthResponse(
            status=overall_status,
            services=services,
            uptime=time.time(),  # Simple uptime indicator
            version="1.0.0"
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return OCRHealthResponse(
            status='unhealthy',
            services={},
            uptime=0.0,
            version='1.0.0'
        )


class SmartMergeRequest(BaseModel):
    """Request model for smart merge OCR"""
    use_validation: bool = Field(default=True, description="Enable multi-engine validation")


class MergedPassportData(BaseModel):
    """Model for merged passport field"""
    value: str
    confidence: float
    source_image: int
    source_method: str  # 'mrz' or 'ocr'


class SmartMergeResponse(BaseModel):
    """Response model for smart merge OCR"""
    success: bool
    message: str
    merged_data: Dict[str, MergedPassportData]
    quality_metrics: Dict[str, Any]
    all_results: List[Dict[str, Any]]  # Include individual results for debugging
    warnings: List[str]
    processing_time: float


def smart_merge_fields(all_results: List[Dict[str, Any]]) -> Dict[str, MergedPassportData]:
    """
    Intelligently merge fields from multiple images based on confidence scores.
    
    Strategy:
    1. Prefer MRZ data over OCR (higher confidence)
    2. For same field from multiple sources, pick highest confidence
    3. Track source image and method for each field
    """
    merged = {}
    
    for img_idx, result in enumerate(all_results):
        if not result.get('success'):
            continue
            
        fields = result.get('fields', {})
        confidence_scores = result.get('confidence_scores', {})
        sources = result.get('sources', {})
        
        for field_name, field_value in fields.items():
            if not field_value:
                continue
                
            confidence = confidence_scores.get(field_name, 0.0)
            source_method = sources.get(field_name, 'ocr')
            
            # Boost MRZ confidence
            if source_method == 'mrz':
                confidence = min(confidence * 1.1, 1.0)
            
            # Merge logic: keep highest confidence value for each field
            if field_name not in merged:
                merged[field_name] = MergedPassportData(
                    value=field_value,
                    confidence=confidence,
                    source_image=img_idx,
                    source_method=source_method
                )
            else:
                # Replace if this has higher confidence
                if confidence > merged[field_name].confidence:
                    merged[field_name] = MergedPassportData(
                        value=field_value,
                        confidence=confidence,
                        source_image=img_idx,
                        source_method=source_method
                    )
    
    return merged


@enhanced_ocr_router.post("/smart-merge-passport", response_model=SmartMergeResponse)
async def smart_merge_passport_ocr(
    files: List[UploadFile] = File(..., description="Multiple passport images"),
    use_validation: bool = Form(True, description="Enable multi-engine validation")
):
    """
    Smart merge passport OCR from multiple images.
    
    Processes all uploaded images with both OCR and MRZ extraction,
    then intelligently merges the results to produce the best possible
    passport data. No assumptions about front/back - extracts all available
    data from all images and picks the best values based on confidence.
    
    Features:
    - Processes all images independently
    - Uses both PaddleOCR and PassportEye (MRZ)
    - Merges results based on confidence scores
    - Prefers MRZ data when available
    - Tracks source image and method for each field
    
    Args:
        files: Multiple passport images (1-2 images)
        use_validation: Enable cross-engine validation
        
    Returns:
        Merged passport data with best fields from all images
    """
    start_time = time.time()
    
    try:
        # Validate file count
        if len(files) > 2:
            raise HTTPException(
                status_code=400,
                detail="Maximum 2 images allowed for smart merge"
            )
        
        if len(files) == 0:
            raise HTTPException(
                status_code=400,
                detail="At least one image required"
            )
        
        # Initialize processors
        ocr_processor = get_ocr_processor()
        mrz_processor = get_mrz_processor()
        from app.ocr.passport_parser import PassportParser
        passport_parser = PassportParser()

        # Process each image
        all_results = []
        warnings = []

        for img_idx, file in enumerate(files):
            logger.info(f"Processing image {img_idx + 1}/{len(files)}")

            # Validate file - accept both images and PDFs
            if not file.content_type:
                warnings.append(f"Image {img_idx + 1}: Missing content type, skipping")
                continue

            is_valid_type = (
                file.content_type.startswith('image/') or
                file.content_type == 'application/pdf'
            )

            if not is_valid_type:
                warnings.append(f"Image {img_idx + 1}: Invalid file type {file.content_type}, skipping")
                continue

            # Read file content
            file_content = await file.read()
            if not file_content:
                warnings.append(f"Image {img_idx + 1}: Empty file, skipping")
                continue

            try:
                # Step 1: Run OCR (handles both images and PDFs)
                if use_validation:
                    # For PDFs, skip validation as it might be slow with multiple engines
                    if ocr_processor.is_pdf(file_content):
                        logger.info(f"Image {img_idx + 1}: PDF detected, using direct OCR without validation")
                        ocr_data = ocr_processor.extract_text_from_file(file_content)
                    else:
                        ocr_validator = get_ocr_validator()
                        ocr_result = ocr_validator.validate_with_multiple_engines(file_content)

                        if ocr_result.get('success') and ocr_result.get('best_result'):
                            ocr_data = ocr_result['best_result']
                        else:
                            ocr_data = ocr_processor.extract_text_from_file(file_content)
                else:
                    ocr_data = ocr_processor.extract_text_from_file(file_content)

                if not ocr_data.get('success', False):
                    warnings.append(f"Image {img_idx + 1}: OCR processing failed")
                    continue

                # Step 2: Use PassportParser to extract ALL fields from OCR text
                ocr_text = ocr_data.get('full_text', '')
                ocr_confidence = ocr_data.get('average_confidence', 0.0)

                logger.info(f"Image {img_idx + 1}: Extracting passport fields from OCR text...")
                passport_result = passport_parser.extract_passport_fields(ocr_text, ocr_confidence)

                # Convert passport_result to the format expected by smart_merge_fields
                combined_result = {
                    'success': passport_result.get('success', False),
                    'fields': passport_result.get('fields', {}),
                    'confidence_scores': {},
                    'sources': {},
                    'image_index': img_idx,
                    'mrz_available': passport_result.get('mrz_data', {}).get('found', False),
                    'extraction_method': passport_result.get('extraction_method', 'unknown')
                }

                # Build confidence_scores and sources from fields
                # MRZ fields get high confidence, OCR fields get OCR confidence
                mrz_found = passport_result.get('mrz_data', {}).get('found', False)

                for field_name, field_value in passport_result.get('fields', {}).items():
                    if field_value:
                        # Determine confidence based on whether MRZ was used
                        if mrz_found and field_name in ['document_number', 'passport_number', 'full_name', 'given_names', 'surname', 'date_of_birth', 'date_of_expiry', 'nationality', 'sex']:
                            combined_result['confidence_scores'][field_name] = 0.95
                            combined_result['sources'][field_name] = 'mrz'
                        else:
                            # Use OCR confidence with a small boost
                            combined_result['confidence_scores'][field_name] = min(ocr_confidence * 1.1, 0.9)
                            combined_result['sources'][field_name] = 'ocr'

                all_results.append(combined_result)
                logger.info(f"Image {img_idx + 1}: Extracted {len(combined_result['fields'])} fields")

            except Exception as e:
                logger.error(f"Error processing image {img_idx + 1}: {e}")
                warnings.append(f"Image {img_idx + 1}: {str(e)}")

        # Check if we got any results
        if not all_results:
            raise HTTPException(
                status_code=500,
                detail="Failed to process any images. Check image quality and format."
            )

        # Smart merge all results
        logger.info(f"Merging results from {len(all_results)} images...")
        merged_data = smart_merge_fields(all_results)
        
        # Calculate quality metrics
        total_confidence = sum(field.confidence for field in merged_data.values())
        avg_confidence = total_confidence / len(merged_data) if merged_data else 0.0
        
        quality_metrics = {
            'overall_confidence': avg_confidence,
            'total_fields': len(merged_data),
            'images_processed': len(all_results),
            'mrz_found': any(r.get('mrz_available', False) for r in all_results),
            'field_sources': {
                'mrz': sum(1 for f in merged_data.values() if f.source_method == 'mrz'),
                'ocr': sum(1 for f in merged_data.values() if f.source_method == 'ocr')
            }
        }
        
        # Add warnings for low confidence
        for field_name, field_data in merged_data.items():
            if field_data.confidence < 0.7:
                warnings.append(f"Low confidence for {field_name}: {field_data.confidence:.2f}")
        
        # Convert merged_data to dict format for response
        merged_dict = {
            field_name: {
                'value': field.value,
                'confidence': field.confidence,
                'source_image': field.source_image,
                'source_method': field.source_method
            }
            for field_name, field in merged_data.items()
        }
        
        processing_time = time.time() - start_time
        
        logger.info(f"Smart merge completed in {processing_time:.2f}s with {len(merged_data)} fields")
        
        return SmartMergeResponse(
            success=True,
            message=f"Successfully merged data from {len(all_results)} image(s)",
            merged_data=merged_dict,
            quality_metrics=quality_metrics,
            all_results=all_results,
            warnings=warnings,
            processing_time=processing_time
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Smart merge failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Smart merge failed: {str(e)}"
        )
"""
FastAPI OCR Service

Main FastAPI application for OCR processing services.
Provides endpoints for document OCR processing with GPU/CPU optimization.
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Dict, Any, List, Optional
import logging
import asyncio
import uuid
from datetime import datetime

# Import OCR modules
from app.ocr.paddle_ocr import get_ocr_processor, OCRProcessor
from app.ocr.passport_parser import extract_passport_data, PassportParser
from app.ocr.gpu_detector import check_gpu_availability

# Import enhanced OCR router
from app.api.enhanced_ocr import enhanced_ocr_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="OCR Processing Service",
    description="High-performance OCR service with PaddleOCR and GPU optimization",
    version="1.0.0"
)

# CORS middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",  # Next.js development server
        "http://localhost:3001",  # Alternative port
        "http://127.0.0.1:3000",
        "*"  # Allow all origins during development
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

# Include enhanced OCR router
app.include_router(enhanced_ocr_router)


# Pydantic models for request/response
class OCRResponse(BaseModel):
    success: bool
    message: str
    data: Optional[Dict[str, Any]] = None
    processing_time_ms: Optional[int] = None
    confidence_score: Optional[float] = None


class PassportOCRResponse(BaseModel):
    success: bool
    message: str
    passport_data: Optional[Dict[str, Any]] = None
    ocr_text: Optional[str] = None
    mrz_data: Optional[Dict[str, Any]] = None
    confidence_score: Optional[float] = None
    processing_time_ms: Optional[int] = None
    warnings: Optional[List[str]] = None


class HealthResponse(BaseModel):
    status: str
    service_name: str
    version: str
    gpu_available: bool
    processing_device: str
    gpu_info: Optional[Dict[str, Any]] = None
    timestamp: str


# Global variables
_ocr_processor: Optional[OCRProcessor] = None
_passport_parser: Optional[PassportParser] = None


def get_ocr_processor_instance() -> OCRProcessor:
    """Get or create OCR processor instance"""
    global _ocr_processor
    if _ocr_processor is None:
        _ocr_processor = OCRProcessor()
    return _ocr_processor


def get_passport_parser_instance() -> PassportParser:
    """Get or create passport parser instance"""
    global _passport_parser
    if _passport_parser is None:
        _passport_parser = PassportParser()
    return _passport_parser


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "service": "OCR Processing Service",
        "status": "running",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        gpu_info = check_gpu_availability()
        processor_info = get_ocr_processor_instance().get_processing_info()

        return HealthResponse(
            status="healthy",
            service_name="OCR Processing Service",
            version="1.0.0",
            gpu_available=gpu_info["available"],
            processing_device=processor_info["device"],
            gpu_info=gpu_info if gpu_info["available"] else None,
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status="unhealthy",
            service_name="OCR Processing Service",
            version="1.0.0",
            gpu_available=False,
            processing_device="cpu",
            timestamp=datetime.now().isoformat()
        )


@app.post("/ocr/process", response_model=OCRResponse)
async def process_document(file: UploadFile = File(...)):
    """
    Process any document and extract text using OCR

    Args:
        file: Uploaded image file

    Returns:
        OCR processing results
    """
    start_time = datetime.now()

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

        # Process with OCR
        processor = get_ocr_processor_instance()
        ocr_result = processor.extract_text_from_image(file_content)

        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds() * 1000

        if ocr_result["success"]:
            return OCRResponse(
                success=True,
                message="Document processed successfully",
                data=ocr_result,
                processing_time_ms=int(processing_time),
                confidence_score=ocr_result["average_confidence"]
            )
        else:
            return OCRResponse(
                success=False,
                message=f"OCR processing failed: {ocr_result.get('error', 'Unknown error')}",
                processing_time_ms=int(processing_time)
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Document processing failed: {e}")
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        return OCRResponse(
            success=False,
            message=f"Internal error during processing: {str(e)}",
            processing_time_ms=int(processing_time)
        )


@app.post("/ocr/passport", response_model=PassportOCRResponse)
async def process_passport(file: UploadFile = File(...)):
    """
    Process passport document and extract structured data

    Args:
        file: Uploaded passport image

    Returns:
        Structured passport data extraction results
    """
    start_time = datetime.now()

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

        # Process with OCR
        processor = get_ocr_processor_instance()
        ocr_result = processor.extract_text_from_image(file_content)

        if not ocr_result["success"]:
            processing_time = (datetime.now() - start_time).total_seconds() * 1000
            return PassportOCRResponse(
                success=False,
                message=f"OCR processing failed: {ocr_result.get('error', 'Unknown error')}",
                processing_time_ms=int(processing_time)
            )

        # Extract passport fields
        parser = get_passport_parser_instance()
        passport_result = parser.extract_passport_fields(
            ocr_result["full_text"],
            ocr_result["average_confidence"]
        )

        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds() * 1000

        return PassportOCRResponse(
            success=passport_result["success"],
            message="Passport processed successfully",
            passport_data=passport_result["fields"] if passport_result["success"] else None,
            ocr_text=ocr_result["full_text"],
            mrz_data=passport_result.get("mrz_data"),
            confidence_score=passport_result.get("confidence_score"),
            processing_time_ms=int(processing_time),
            warnings=passport_result.get("warnings", [])
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Passport processing failed: {e}")
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        return PassportOCRResponse(
            success=False,
            message=f"Internal error during processing: {str(e)}",
            processing_time_ms=int(processing_time)
        )


@app.post("/ocr/batch")
async def process_batch(files: List[UploadFile] = File(...)):
    """
    Process multiple documents in batch

    Args:
        files: List of uploaded image files

    Returns:
        Batch processing results
    """
    if len(files) > 10:
        raise HTTPException(
            status_code=400,
            detail="Maximum 10 files allowed per batch"
        )

    start_time = datetime.now()
    results = []

    try:
        processor = get_ocr_processor_instance()

        for file in files:
            try:
                # Validate file
                if not file.content_type or not file.content_type.startswith('image/'):
                    results.append({
                        "filename": file.filename,
                        "success": False,
                        "error": "Invalid file type"
                    })
                    continue

                # Read file content
                file_content = await file.read()
                if not file_content:
                    results.append({
                        "filename": file.filename,
                        "success": False,
                        "error": "Empty file"
                    })
                    continue

                # Process with OCR
                ocr_result = processor.extract_text_from_image(file_content)

                results.append({
                    "filename": file.filename,
                    "success": ocr_result["success"],
                    "data": ocr_result if ocr_result["success"] else None,
                    "error": ocr_result.get("error") if not ocr_result["success"] else None
                })

            except Exception as e:
                results.append({
                    "filename": file.filename,
                    "success": False,
                    "error": str(e)
                })

        processing_time = (datetime.now() - start_time).total_seconds() * 1000

        return {
            "success": True,
            "message": f"Processed {len(files)} files",
            "results": results,
            "processing_time_ms": int(processing_time)
        }

    except Exception as e:
        logger.error(f"Batch processing failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Batch processing failed: {str(e)}"
        )


@app.get("/info")
async def get_service_info():
    """Get detailed service information"""
    try:
        gpu_info = check_gpu_availability()
        processor_info = get_ocr_processor_instance().get_processing_info()

        return {
            "service": "OCR Processing Service",
            "version": "1.0.0",
            "gpu_info": gpu_info,
            "processor_info": processor_info,
            "supported_formats": ["JPEG", "PNG", "WEBP", "BMP", "TIFF"],
            "max_file_size": "10MB",
            "endpoints": {
                "health": "/health",
                "process_document": "/ocr/process",
                "process_passport": "/ocr/passport",
                "process_batch": "/ocr/batch",
                "service_info": "/info",
                "docs": "/docs"
            }
        }

    except Exception as e:
        logger.error(f"Service info failed: {e}")
        return {
            "service": "OCR Processing Service",
            "status": "error",
            "error": str(e)
        }


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": exc.detail,
            "status_code": exc.status_code
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "detail": str(exc)
        }
    )


if __name__ == "__main__":
    import uvicorn

    # Check GPU availability on startup
    gpu_info = check_gpu_availability()
    logger.info("=== OCR Service Starting ===")
    logger.info(f"GPU Available: {gpu_info['available']}")
    logger.info(f"Device: {gpu_info['device']}")
    logger.info(f"GPU Info: {gpu_info}")

    # Run the server
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
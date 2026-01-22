# OCR Processing Service

A high-performance OCR microservice built with FastAPI and PaddleOCR, optimized for passport and document processing with automatic GPU/CPU optimization.

## Features

- 🚀 **High Performance**: PaddleOCR with GPU acceleration support
- 📄 **Document Processing**: Support for passports, IDs, and various document types
- 🔍 **Field Extraction**: Specialized passport field parsing with MRZ detection
- ⚡ **Hardware Optimization**: Automatic GPU/CPU detection and optimization
- 🐳 **Docker Support**: Complete containerization with Docker and docker-compose
- 🔒 **Secure Processing**: Built-in file validation and error handling
- 📊 **Monitoring**: Health checks and performance metrics

## Architecture

```
Next.js Frontend ←→ Python OCR Service (FastAPI) ←→ PaddleOCR
                                         ↓
                                    Redis Queue
```

## Quick Start

### Prerequisites

- Python 3.9+
- Docker & Docker Compose (for containerized deployment)
- CUDA-compatible GPU (optional, for GPU acceleration)

### Installation

#### Local Development

1. **Clone and setup:**
   ```bash
   cd ocr-service

   # Create virtual environment
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate

   # Install dependencies
   pip install -r requirements.txt
   ```

2. **Run the service:**
   ```bash
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```

#### Docker Deployment

1. **Build and run with docker-compose:**
   ```bash
   docker-compose up -d
   ```

2. **Access the service:**
   - OCR Service: http://localhost:8000
   - API Documentation: http://localhost:8000/docs
   - Health Check: http://localhost:8000/health

## API Endpoints

### Core OCR Processing

- `POST /ocr/process` - General document OCR processing
- `POST /ocr/passport` - Specialized passport processing
- `POST /ocr/batch` - Batch processing (max 10 files)

### Service Management

- `GET /health` - Health check and system status
- `GET /info` - Service information and capabilities
- `GET /docs` - Interactive API documentation (Swagger)

### Additional Endpoints

- `POST /api/v1/validate-document` - Document quality validation
- `GET /api/v1/supported-formats` - Supported file formats
- `GET /api/v1/performance-stats` - Performance statistics

## Usage Examples

### Process a Passport

```bash
curl -X POST "http://localhost:8000/ocr/passport" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@passport.jpg"
```

**Response:**
```json
{
  "success": true,
  "message": "Passport processed successfully",
  "passport_data": {
    "document_number": "A12345678",
    "full_name": "JOHN DOE",
    "date_of_birth": "1990-01-15",
    "date_of_expiry": "2030-01-15",
    "nationality": "USA",
    "sex": "M"
  },
  "mrz_data": {
    "found": true,
    "document_number": "A12345678",
    "date_of_birth": "19900115",
    "date_of_expiry": "20300115"
  },
  "confidence_score": 0.9543,
  "processing_time_ms": 2340,
  "warnings": []
}
```

### General Document OCR

```bash
curl -X POST "http://localhost:8000/ocr/process" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@document.jpg"
```

## Frontend Integration

### TypeScript Client

```typescript
class OCRClient {
  private baseURL = 'http://localhost:8000';

  async processPassport(file: File): Promise<PassportOCRResult> {
    const formData = new FormData();
    formData.append('file', file);

    const response = await fetch(`${this.baseURL}/ocr/passport`, {
      method: 'POST',
      body: formData
    });

    return response.json();
  }

  async processDocument(file: File): Promise<OCRResult> {
    const formData = new FormData();
    formData.append('file', file);

    const response = await fetch(`${this.baseURL}/ocr/process`, {
      method: 'POST',
      body: formData
    });

    return response.json();
  }
}
```

### React Component Integration

```typescript
import { OCRClient } from './lib/ocr-client';

const DocumentUpload = () => {
  const ocrClient = new OCRClient();

  const handleFileUpload = async (file: File) => {
    try {
      const result = await ocrClient.processPassport(file);
      if (result.success) {
        console.log('Passport data:', result.passport_data);
      }
    } catch (error) {
      console.error('OCR processing failed:', error);
    }
  };

  return (
    <input
      type="file"
      accept="image/*"
      onChange={(e) => e.target.files?.[0] && handleFileUpload(e.target.files[0])}
    />
  );
};
```

## Configuration

### GPU Acceleration

The service automatically detects and uses GPU when available:

```python
# GPU detection happens automatically
gpu_info = check_gpu_availability()
if gpu_info["available"]:
    # Use GPU acceleration
    use_gpu = True
```

### Environment Variables

- `CUDA_VISIBLE_DEVICES`: GPU device selection (default: "0")
- `PYTHONPATH`: Python path (default: "/app")
- `LOG_LEVEL`: Logging level (default: "INFO")

## Performance Optimization

### Hardware Requirements

**Minimum:**
- CPU: 2 cores
- RAM: 4GB
- Storage: 10GB

**Recommended (GPU):**
- GPU: CUDA-compatible (NVIDIA)
- GPU RAM: 4GB+
- CPU: 4 cores
- RAM: 8GB

### Optimization Settings

The service automatically optimizes based on available hardware:

- **GPU Mode**: Batch size = 8, Single thread
- **CPU Mode**: Batch size = 4, Multi-threaded

## Monitoring

### Health Check

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "service_name": "OCR Processing Service",
  "version": "1.0.0",
  "gpu_available": true,
  "processing_device": "gpu",
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### Service Info

```bash
curl http://localhost:8000/info
```

## Troubleshooting

### Common Issues

1. **GPU not detected:**
   - Check CUDA installation: `nvidia-smi`
   - Verify PaddlePaddle GPU support
   - Set `CUDA_VISIBLE_DEVICES=0`

2. **Memory issues:**
   - Reduce batch size in configuration
   - Monitor memory usage with `docker stats`

3. **Slow processing:**
   - Enable GPU acceleration
   - Optimize image preprocessing
   - Check system resources

### Logs

```bash
# Docker logs
docker-compose logs -f ocr-service

# Local development logs
tail -f logs/ocr-service.log
```

## Development

### Project Structure

```
ocr-service/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI application
│   ├── ocr/
│   │   ├── paddle_ocr.py      # PaddleOCR integration
│   │   ├── passport_parser.py # Field extraction
│   │   └── gpu_detector.py    # Hardware optimization
│   ├── api/
│   │   └── endpoints.py       # Additional API endpoints
│   └── utils/
│       └── image_preprocessing.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

### Running Tests

```bash
# Run all tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=app
```

## License

This project is licensed under the MIT License.

## Support

For issues and questions:
- Create an issue in the repository
- Check the API documentation at `/docs`
- Review health status at `/health`
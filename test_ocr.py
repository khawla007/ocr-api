#!/usr/bin/env python3
"""
OCR Service Test Script

Test the OCR service with sample passport documents.
This script helps verify that the OCR service is working correctly.
"""

import requests
import os
import time
import json
from pathlib import Path

# Configuration
OCR_SERVICE_URL = "http://localhost:8000"
SAMPLE_PASSPORTS_DIR = "/home/khawla/Documents/atlys/Passports"

def test_health_check():
    """Test the health check endpoint"""
    print("🔍 Testing health check...")
    try:
        response = requests.get(f"{OCR_SERVICE_URL}/health", timeout=10)
        if response.status_code == 200:
            health_data = response.json()
            print(f"✅ Health check passed")
            print(f"   Status: {health_data.get('status')}")
            print(f"   GPU Available: {health_data.get('gpu_available')}")
            print(f"   Device: {health_data.get('processing_device')}")
            return True
        else:
            print(f"❌ Health check failed: HTTP {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ Health check failed: {e}")
        return False

def test_service_info():
    """Test the service info endpoint"""
    print("\n📊 Testing service info...")
    try:
        response = requests.get(f"{OCR_SERVICE_URL}/info", timeout=10)
        if response.status_code == 200:
            info_data = response.json()
            print(f"✅ Service info retrieved")
            print(f"   Service: {info_data.get('service')}")
            print(f"   Version: {info_data.get('version')}")
            print(f"   Supported formats: {len(info_data.get('supported_formats', []))}")
            return True
        else:
            print(f"❌ Service info failed: HTTP {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ Service info failed: {e}")
        return False

def test_passport_processing(image_path: str) -> dict:
    """Test passport processing with a single image"""
    filename = Path(image_path).name
    print(f"\n📄 Processing passport: {filename}")

    try:
        # Check if file exists
        if not os.path.exists(image_path):
            print(f"❌ File not found: {image_path}")
            return {"success": False, "error": "File not found"}

        # Prepare file for upload
        with open(image_path, 'rb') as f:
            files = {'file': (filename, f, 'image/jpeg')}

            start_time = time.time()
            response = requests.post(
                f"{OCR_SERVICE_URL}/ocr/passport",
                files=files,
                timeout=60
            )
            processing_time = int((time.time() - start_time) * 1000)

        if response.status_code == 200:
            result = response.json()
            print(f"✅ Passport processed successfully")
            print(f"   Processing time: {processing_time}ms")
            print(f"   Success: {result.get('success')}")
            print(f"   Confidence: {result.get('confidence_score', 0):.4f}")

            if result.get('passport_data'):
                passport_fields = result['passport_data']
                print(f"   Document Number: {passport_fields.get('document_number', 'N/A')}")
                print(f"   Name: {passport_fields.get('full_name', 'N/A')}")
                print(f"   Nationality: {passport_fields.get('nationality', 'N/A')}")
                print(f"   DOB: {passport_fields.get('date_of_birth', 'N/A')}")
                print(f"   Expiry: {passport_fields.get('date_of_expiry', 'N/A')}")

            if result.get('mrz_data', {}).get('found'):
                print(f"   MRZ Found: ✅")
                mrz = result['mrz_data']
                print(f"   MRZ Document Number: {mrz.get('document_number', 'N/A')}")
            else:
                print(f"   MRZ Found: ❌")

            if result.get('warnings'):
                print(f"   Warnings: {len(result['warnings'])}")
                for warning in result['warnings']:
                    print(f"     ⚠️  {warning}")

            return {
                "success": True,
                "processing_time": processing_time,
                "confidence": result.get('confidence_score', 0),
                "passport_data": result.get('passport_data', {}),
                "mrz_found": result.get('mrz_data', {}).get('found', False)
            }
        else:
            error_data = response.json() if response.content else {}
            print(f"❌ Passport processing failed: HTTP {response.status_code}")
            print(f"   Error: {error_data.get('error', 'Unknown error')}")
            return {
                "success": False,
                "error": error_data.get('error', 'HTTP error'),
                "status_code": response.status_code
            }

    except requests.exceptions.Timeout:
        print(f"❌ Request timeout (60s)")
        return {"success": False, "error": "Request timeout"}
    except requests.exceptions.RequestException as e:
        print(f"❌ Request failed: {e}")
        return {"success": False, "error": str(e)}
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return {"success": False, "error": str(e)}

def test_document_processing(image_path: str) -> dict:
    """Test general document processing"""
    filename = Path(image_path).name
    print(f"\n📄 Processing document: {filename}")

    try:
        # Check if file exists
        if not os.path.exists(image_path):
            print(f"❌ File not found: {image_path}")
            return {"success": False, "error": "File not found"}

        # Prepare file for upload
        with open(image_path, 'rb') as f:
            files = {'file': (filename, f, 'image/jpeg')}

            start_time = time.time()
            response = requests.post(
                f"{OCR_SERVICE_URL}/ocr/process",
                files=files,
                timeout=60
            )
            processing_time = int((time.time() - start_time) * 1000)

        if response.status_code == 200:
            result = response.json()
            print(f"✅ Document processed successfully")
            print(f"   Processing time: {processing_time}ms")
            print(f"   Success: {result.get('success')}")
            print(f"   Confidence: {result.get('data', {}).get('average_confidence', 0):.4f}")
            print(f"   Text blocks: {len(result.get('data', {}).get('text_blocks', []))}")
            print(f"   Device: {result.get('data', {}).get('processing_device', 'N/A')}")

            return {
                "success": True,
                "processing_time": processing_time,
                "confidence": result.get('data', {}).get('average_confidence', 0),
                "text_blocks": len(result.get('data', {}).get('text_blocks', []))
            }
        else:
            error_data = response.json() if response.content else {}
            print(f"❌ Document processing failed: HTTP {response.status_code}")
            print(f"   Error: {error_data.get('error', 'Unknown error')}")
            return {
                "success": False,
                "error": error_data.get('error', 'HTTP error'),
                "status_code": response.status_code
            }

    except requests.exceptions.Timeout:
        print(f"❌ Request timeout (60s)")
        return {"success": False, "error": "Request timeout"}
    except requests.exceptions.RequestException as e:
        print(f"❌ Request failed: {e}")
        return {"success": False, "error": str(e)}
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return {"success": False, "error": str(e)}

def main():
    """Main test function"""
    print("🚀 OCR Service Test Suite")
    print("=" * 50)

    # Test basic connectivity
    if not test_health_check():
        print("\n❌ OCR service is not running. Please start the service first.")
        print("   Run: uvicorn app.main:app --reload --host 0.0.0.0 --port 8000")
        return

    test_service_info()

    # Find sample passport files
    sample_dir = Path(SAMPLE_PASSPORTS_DIR)
    if not sample_dir.exists():
        print(f"\n❌ Sample passports directory not found: {SAMPLE_PASSPORTS_DIR}")
        return

    image_files = list(sample_dir.glob("*.jpg")) + list(sample_dir.glob("*.jpeg")) + list(sample_dir.glob("*.png"))

    if not image_files:
        print(f"\n❌ No image files found in {SAMPLE_PASSPORTS_DIR}")
        return

    print(f"\n📁 Found {len(image_files)} sample images")

    # Test each file
    results = []
    for image_path in image_files:
        # Test passport processing
        passport_result = test_passport_processing(str(image_path))

        # Also test general document processing
        document_result = test_document_processing(str(image_path))

        results.append({
            "filename": image_path.name,
            "passport": passport_result,
            "document": document_result
        })

    # Print summary
    print("\n" + "=" * 50)
    print("📊 TEST SUMMARY")
    print("=" * 50)

    successful_passport = sum(1 for r in results if r["passport"]["success"])
    successful_document = sum(1 for r in results if r["document"]["success"])

    print(f"Total files tested: {len(results)}")
    print(f"Passport processing: {successful_passport}/{len(results)} ✅")
    print(f"Document processing: {successful_document}/{len(results)} ✅")

    if successful_passport > 0:
        avg_confidence = sum(r["passport"]["confidence"] for r in results if r["passport"]["success"]) / successful_passport
        avg_time = sum(r["passport"]["processing_time"] for r in results if r["passport"]["success"]) / successful_passport
        mrz_found = sum(1 for r in results if r["passport"]["success"] and r["passport"]["mrz_found"])

        print(f"Average passport confidence: {avg_confidence:.4f}")
        print(f"Average passport processing time: {avg_time:.0f}ms")
        print(f"MRZ detection rate: {mrz_found}/{successful_passport} ({mrz_found/successful_passport*100:.1f}%)")

    if successful_document > 0:
        avg_confidence = sum(r["document"]["confidence"] for r in results if r["document"]["success"]) / successful_document
        avg_time = sum(r["document"]["processing_time"] for r in results if r["document"]["success"]) / successful_document
        total_blocks = sum(r["document"]["text_blocks"] for r in results if r["document"]["success"])

        print(f"Average document confidence: {avg_confidence:.4f}")
        print(f"Average document processing time: {avg_time:.0f}ms")
        print(f"Total text blocks extracted: {total_blocks}")

    # Print detailed results
    print("\n📋 DETAILED RESULTS:")
    for result in results:
        print(f"\n🖼️  {result['filename']}")

        if result['passport']["success"]:
            p = result['passport']
            print(f"   Passport: ✅ (Confidence: {p['confidence']:.4f}, Time: {p['processing_time']}ms)")
        else:
            print(f"   Passport: ❌ ({result['passport']['error']})")

        if result['document']["success"]:
            d = result['document']
            print(f"   Document: ✅ (Confidence: {d['confidence']:.4f}, Time: {d['processing_time']}ms)")
        else:
            print(f"   Document: ❌ ({result['document']['error']})")

    # Save results to file
    output_file = "test_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n💾 Detailed results saved to: {output_file}")

if __name__ == "__main__":
    main()
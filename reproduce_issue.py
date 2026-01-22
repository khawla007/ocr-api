
import requests
import json
import os

OCR_SERVICE_URL = "http://localhost:8000"
SAMPLE_DIR = "/home/khawla/Documents/atlys/Passports"

def test_ocr_debug(filename):
    filepath = os.path.join(SAMPLE_DIR, filename)
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return

    print(f"\nProcessing {filename}...")
    with open(filepath, 'rb') as f:
        files = {'file': (filename, f, 'image/jpeg')}
        response = requests.post(f"{OCR_SERVICE_URL}/ocr/passport", files=files)
        
    if response.status_code == 200:
        result = response.json()
        print("Success!")
        print(f"OCR Text Preview (first 500 chars):\n{result.get('ocr_text', '')[:500]}")
        print("\nExtracted Fields:")
        print(json.dumps(result.get('passport_data', {}), indent=2))
        print("\nWarnings:")
        print(result.get('warnings', []))
    else:
        print(f"Failed: {response.status_code}")
        print(response.text)

if __name__ == "__main__":
    # Test with the front passport that had missing fields
    test_ocr_debug("harman-front-passport.jpg")
    # Test with the back passport that had no fields
    test_ocr_debug("backside-sample-passport.jpg")

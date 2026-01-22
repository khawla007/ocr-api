import sys
import os
import logging

# Add the current directory to sys.path to make imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.ocr.passport_parser import PassportParser

def test_country_mapping():
    parser = PassportParser()
    
    test_cases = [
        ("IND", "India"),
        ("USA", "United States"),
        ("GBR", "United Kingdom"),
        ("ZAF", "South Africa"),
        ("BRA", "Brazil"),
        ("NLD", "Netherlands"),
        ("JPN", "Japan"),
        ("XYZ", "XYZ") # Invalid code
    ]
    
    print("Testing Country Code Mapping:")
    print("-" * 30)
    
    for code, expected in test_cases:
        # Test parse_address mapping
        details = parser.parse_address("", code)
        mapped_country = details["country"]
        
        status = "✅" if mapped_country == expected else "❌"
        print(f"Code: {code} -> Mapped: {mapped_country} | Expected: {expected} {status}")

if __name__ == "__main__":
    test_country_mapping()

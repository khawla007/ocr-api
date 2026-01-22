import sys
import os
import logging

# Add the current directory to sys.path to make imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.ocr.passport_parser import PassportParser

def test_address_parsing():
    parser = PassportParser()
    
    # Test cases based on user report
    test_cases = [
        # Case 1: PIN attached to City
        ("H.No 123, Jalandhar 144001, Punjab", "IND"),
        # Case 2: PIN separated by space
        ("Model Town, Jalandhar - 144001, Punjab", "IND"),
        # Case 3: State not detected (maybe case issue?)
        ("House 55, Sector 10, Chandigarh, India", "IND"),
        # Case 4: Newline separation
        ("123 Street\nJalandhar 144001\nPunjab", "IND"),
        # Case 5: PIN at the end
        ("Mumbai, Maharashtra 400001", "IND"),
        # Case 6: Space in PIN
        ("Jalandhar 144 001", "IND"),
        # Case 7: State missing and space in PIN
        ("H.No 123, Jalandhar 144 001", "IND")
    ]
    
    print("Testing Address Parsing:")
    print("-" * 30)
    
    for addr, code in test_cases:
        details = parser.parse_address(addr, code)
        print(f"Input: {addr.replace(chr(10), ' ')}")
        print(f"Parsed: {details}")
        print("-" * 20)

if __name__ == "__main__":
    test_address_parsing()

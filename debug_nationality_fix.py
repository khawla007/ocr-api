import sys
import os
import logging

# Add the current directory to sys.path to make imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.ocr.passport_parser import PassportParser

def test_nationality_priority():
    parser = PassportParser()
    
    # Case 1: Visual Nationality "INDIAN", MRZ "IND" (maps to "India")
    # Expected: "INDIAN" (Visual priority)
    ocr_text_1 = """
    PASSPORT
    Nationality: INDIAN
    P<IND<<HARMAN<PREET<<<<<<<<<<<<<<<<<<<<<<<<<
    Z8082486<9IND9202058M34120531070381043424<50
    """
    
    result_1 = parser.extract_passport_fields(ocr_text_1)
    nat_1 = result_1["fields"]["nationality"]
    country_1 = result_1["fields"]["country"]
    
    print(f"Test 1 (Visual: INDIAN, MRZ: IND):")
    print(f"  Nationality: {nat_1} (Expected: INDIAN)")
    print(f"  Country: {country_1} (Expected: India)")
    print("-" * 20)

    # Case 2: Visual Nationality Missing, MRZ "IND"
    # Expected: "INDIAN" (Fallback to mapped MRZ using nationality_map)
    ocr_text_2 = """
    PASSPORT
    P<IND<<HARMAN<PREET<<<<<<<<<<<<<<<<<<<<<<<<<
    Z8082486<9IND9202058M34120531070381043424<50
    """
    
    result_2 = parser.extract_passport_fields(ocr_text_2)
    nat_2 = result_2["fields"]["nationality"]
    country_2 = result_2["fields"]["country"]
    
    print(f"Test 2 (Visual: Missing, MRZ: IND):")
    print(f"  Nationality: {nat_2} (Expected: INDIAN)")
    print(f"  Country: {country_2} (Expected: India)")
    print("-" * 20)

if __name__ == "__main__":
    test_nationality_priority()

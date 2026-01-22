import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.ocr.passport_parser import PassportParser

# Test with Canadian passport text where label is unreadable
test_text = """PASSPORT
CANADA
Type: P
Passport No: AY268383
Surname: RAFIQ
Given names: ARSAL
Nationality: CANADIAN
Date of birth: 29 SEPT 16
Sex: M
Place of birth: DUBAI ARE
Dxte xf xssxx/Date de dalivn
25 MAY 23
Date of expiry/Date d'expiration
25 MAY 28
Issuing Authority: ABU DHABI"""

parser = PassportParser()
result = parser.extract_passport_fields(test_text, 0.9)

print("=" * 60)
print("SMART POSITION-BASED EXTRACTION TEST")
print("=" * 60)
print(f"Date of Birth:  {result['fields'].get('date_of_birth')}")
print(f"Date of Issue:  {result['fields'].get('date_of_issue')} ← SMART")
print(f"Date of Expiry: {result['fields'].get('date_of_expiry')}")
print("=" * 60)

if result['fields'].get('date_of_issue'):
    print("✅ SUCCESS: Smart extraction worked!")
else:
    print("❌ FAILED: Could not extract Date of Issue")

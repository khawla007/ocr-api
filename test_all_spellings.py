import sys
import os
import re

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from app.ocr.passport_parser import PassportParser

# Test all the spelling mistakes user mentioned
test_cases = [
    ("Dote of issue\n25 MAY 23", "Dote of issue"),
    ("Date of\n25 MAY 23", "Date of (Issue missing)"),
    ("oate of issue\n25 MAY 23", "oate of issue"),
    ("Date of istue\n25 MAY 23", "Date of istue"),
    ("Date of lssue\n25 MAY 23", "Date of lssue"),
    ("Date of Issue\n25 FEB 2021", "Date of Issue (correct)"),
]

parser = PassportParser()

print("Testing all spelling variations:")
print("=" * 60)

for text, description in test_cases:
    doi = parser.extract_field(text, "date_of_issue")
    status = "✅ PASS" if doi else "❌ FAIL"
    print(f"{status} | {description:30s} | Extracted: {doi}")

print("=" * 60)

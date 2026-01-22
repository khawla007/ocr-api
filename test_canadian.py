import sys
import os
import re

# Add the current directory to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.ocr.passport_parser import PassportParser

# Actual text from Canadian passport
text = """Date of istue/Date de dalivn
25 MAY /MAI 23"""

parser = PassportParser()
doi = parser.extract_field(text, "date_of_issue")
print(f"Extracted Date of Issue: {doi}")

if doi:
    normalized = parser.normalize_date(doi)
    print(f"Normalized: {normalized}")
else:
    print("FAILED - Date not extracted")
    
# Let's also test the patterns manually
patterns = [
    r"(?:Date\s*of\s*Issue|Issue\s*Date)[/:]?\s*(\d{1,2}[\s.]+[A-Z]{3}(?:/[A-Z]{3})?[\s.]+\d{4})",
    r"(?:Date\s*of\s*[Il]ssue|[Il]ssue\s*Date)[/:]?\s*(\d{1,2}[\s.]+[A-Z]{3}(?:/[A-Z]{3})?[\s.]+\d{4})",
    r"(?:Date\s*of\s*Issue|Issue\s*Date)[/:]?\s*(?:\n.*?){0,4}?(\d{1,2}[\s.]+[A-Z]{3}(?:/[A-Z]{3})?[\s.]+\d{4})",
    r"(?:Date\s*of\s*[Il]ssue|[Il]ssue\s*Date)[/:]?\s*(?:\n.*?){0,4}?(\d{1,2}[\s.]+[A-Z]{3}(?:/[A-Z]{3})?[\s.]+\d{4})",
]

print("\nTesting patterns manually:")
for i, pattern in enumerate(patterns, 1):
    match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
    if match:
        print(f"Pattern {i} MATCHED: {match.group(1)}")
    else:
        print(f"Pattern {i} FAILED")

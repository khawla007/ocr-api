import sys
import os

# Add the current directory to sys.path to make imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.ocr.passport_parser import PassportParser

parser = PassportParser()

# Text from the log
log_text = """
/Issuing Authority
f/ Date of Issue
MOFA, DEPARTMENT OF PASSPORT
25 FEB 2021
ag4 wet/ Hoider's Signaturs
"""

print("Testing log text extraction...")
doi = parser.extract_field(log_text, "date_of_issue")
print(f"Extracted Date of Issue: {doi}")

if doi:
    norm = parser.normalize_date(doi)
    print(f"Normalized: {norm}")
else:
    print("FAILED to extract Date of Issue")

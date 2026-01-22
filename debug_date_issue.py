import sys
import os
import json

# Add the current directory to sys.path to make imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.ocr.passport_parser import PassportParser

parser = PassportParser()

# Test Case 1: Dot separated date
test_text_dot = """
Date of Issue: 12.05.2022
"""
doi_dot = parser.extract_field(test_text_dot, "date_of_issue")
print(f"Extracted String (Dot): {doi_dot}")
normalized_dot = parser.normalize_date(doi_dot) if doi_dot else None
print(f"Normalized Date (Dot): {normalized_dot}")

# Test Case 2: Space separated date
test_text_space = """
Date of Issue: 12 05 2022
"""
doi_space = parser.extract_field(test_text_space, "date_of_issue")
print(f"Extracted String (Space): {doi_space}")
normalized_space = parser.normalize_date(doi_space) if doi_space else None
print(f"Normalized Date (Space): {normalized_space}")

# Test Case 3: Month name with dot
test_text_month_dot = """
Date of Issue: 12.MAY.2022
"""
doi_month_dot = parser.extract_field(test_text_month_dot, "date_of_issue")
print(f"Extracted String (Month Dot): {doi_month_dot}")
normalized_month_dot = parser.normalize_date(doi_month_dot) if doi_month_dot else None
print(f"Normalized Date (Month Dot): {normalized_month_dot}")

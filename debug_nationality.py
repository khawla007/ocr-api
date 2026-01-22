import sys
import os
import json

# Add the current directory to sys.path to make imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.ocr.passport_parser import PassportParser

ocr_text = """a/VISA
*
DEPARTED
2202 BE 05
D2-918
HTEG
TURIUA / REPUBLIC OF INDIA
2T$4 / Type
cpls / Code
/ Nationality
 ./ Passport No.
P
IND
HRA/INDIAN
Z8082486
34419/Surname
/ Given Name()
HARMAN PREET
/ Date of Birth
R / Sex
05/02/1992
M
 Fen / Place of Birth
JALANDHAR,PUNJAB
 pe/ Place of Issue
SHIMLA
/Date of Issue
/ Date of Expiry
06/12/2024
05/12/2034
P<IND<<HARMAN<PREET<<<<<<<<<<<<<<<<<<<<<<<<<
Z8082486<9IND9202058M34120531070381043424<50"""

parser = PassportParser()
# Test visual extraction only first
visual_nat = parser.extract_field(ocr_text, "nationality")
print(f"Visual Nationality: {visual_nat}")

# Test full extraction (including MRZ priority)
result = parser.extract_passport_fields(ocr_text)
print(f"Final Nationality: {result['fields']['nationality']}")

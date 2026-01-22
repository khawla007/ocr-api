import re
import time

text = """The Ministry of Foreign Affairs, Government of Nepal
requires whom it may concern to allow the holder
without let or hindrance and to afford him or her every
Signature of the I
Yon
Passport
protection, which he or she may stand in need of.
snen
nareannn
419 NEPAL
4 >ossporNo.
/ Country Code
year/Type
12126543
REG/
NPL
P
Passport
/ Surname
DHAKAL
/ Given Names
KIRAN
4/ Nationality
NEPALESE
arafd / Citizenship No.
M/ Date of Birth
441034-580
24 JUN 1995
3-4rar/ Place of Birth
/ Sex
PLNPL
GORKHA
M
/Issuing Authority
f/ Date of Issue
MOFA, DEPARTMENT OF PASSPORT
25 FEB 2021
ag4 wet/ Hoider's Signaturs
 a f/ Date of Expiry
24 FEB 2031
P<NPLDHAKAL<<KIRAN<<<<<<<<<<<<<<<<<<<<<<<<<<
12126543<8NPL9506240M3102248441034580<<<<<36"""

# The regex that likely caused the crash
pattern = r"(?:Date\s*of\s*Issue|Issue\s*Date|DUZENLEM[AE]\s*TARIHI)[/:]?\s*(?:\n.*?){0,4}?(\d{1,2}[\s.]+[A-Z]{3}(?:/[A-Z]{3})?[\s.]+\d{4})"

print("Starting regex match...")
start_time = time.time()
try:
    match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
    end_time = time.time()
    print(f"Match finished in {end_time - start_time:.4f} seconds")
    if match:
        print(f"Found: {match.group(1)}")
    else:
        print("Not found")
except Exception as e:
    print(f"Error: {e}")

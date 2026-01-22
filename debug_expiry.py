import re

text = """PASSPORT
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

# Test expiry patterns
expiry_patterns = [
    r"Date\s*of\s*Expir(?:y|ation)",
    r"Expir(?:y|ation)\s*Date",
    r"Date\s*d['\"]?expiration",
    r"Expiry",
]

print("Testing Expiry Patterns:")
for i, pattern in enumerate(expiry_patterns, 1):
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        print(f"✅ Pattern {i} MATCHED at position {match.start()}: '{match.group()}'")
    else:
        print(f"❌ Pattern {i} FAILED")

# Test if we can find dates
print("\nTesting Date Patterns:")
date_patterns = [
    r"(\d{1,2}[\s./-]+[A-Z]{3,4}(?:/[A-Z]{3,4})?[\s./-]+\d{2,4})",
    r"(\d{2}\s*[-/.\s]\s*\d{2}\s*[-/.\s]\s*\d{2,4})",
]

for i, pattern in enumerate(date_patterns, 1):
    matches = list(re.finditer(pattern, text, re.IGNORECASE))
    print(f"Pattern {i} found {len(matches)} dates:")
    for match in matches:
        print(f"  - {match.group(1)}")

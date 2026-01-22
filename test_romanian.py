import re

text = """22 MAR/MAR 21
PRAHOVA
10. Data ex
dri/Date of erpiry/Date d'expiration
11. Semnatura
onatuna/Signat
22 MAR/MAR 31"""

# Test current expiry patterns
expiry_patterns = [
    r"Date\s*of\s*Expir(?:y|ation)",
    r"Expir(?:y|ation)\s*Date",
    r"Date\s*d['\"]?expiration",
    r"Expiry",
    r"Sphatysre",
    r"Expires",
    r"Validade",
    r"Valable",
]

print("Testing Expiry Patterns:")
found = False
for i, pattern in enumerate(expiry_patterns, 1):
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        print(f"✅ Pattern {i} MATCHED: '{match.group()}' at position {match.start()}")
        found = True
        break
    else:
        print(f"❌ Pattern {i} FAILED")

if not found:
    print("\n⚠️  Need to add pattern for 'erpiry' (OCR error)")
    # Test with flexible pattern
    flexible = r"[eE][rxp][pir][iry]+"
    match = re.search(flexible, text, re.IGNORECASE)
    if match:
        print(f"✅ Flexible pattern works: '{match.group()}'")

# Test if we can find dates
print("\nTesting Date Extraction:")
date_patterns = [
    r"(\d{1,2}[\s./-]+[A-Z]{3,4}(?:/[A-Z]{3,4})?[\s./-]+\d{2,4})",
    r"(\d{1,2}[\s/.-]+\d{1,2}[\s/.-]+\d{2,4})",
]

for i, pattern in enumerate(date_patterns, 1):
    matches = list(re.finditer(pattern, text, re.IGNORECASE))
    if matches:
        print(f"Pattern {i} found {len(matches)} dates:")
        for match in matches:
            print(f"  - {match.group(1)}")

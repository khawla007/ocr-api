import re

text = """Date de de
CONSULAT DU MAROC A DUBAI
19/10/2022
pn
Sphatysre/Ly
19/10/2027"""

# Find expiry position
expiry_patterns = [
    r"Date\s*of\s*Expir(?:y|ation)",
    r"Expir(?:y|ation)\s*Date",
    r"Date\s*d['\"]?expiration",
    r"Expiry",
]

expiry_pos = -1
for pattern in expiry_patterns:
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        expiry_pos = match.start()
        print(f"✅ Found expiry at position {expiry_pos}: '{match.group()}'")
        break

if expiry_pos < 0:
    print("❌ Expiry not found, trying alternative patterns...")
    # Try French/Spanish patterns
    alt_patterns = [r"Sphatysre", r"pn", r"19/10/2027"]
    for pattern in alt_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            expiry_pos = match.start()
            print(f"✅ Found expiry marker at {expiry_pos}: '{match.group()}'")
            break

if expiry_pos > 0:
    text_before = text[:expiry_pos]
    print(f"\nText before expiry:\n{text_before}")
    
    # Find dates
    date_patterns = [
        r"(\d{1,2}[\s./-]+[A-Z]{3,4}(?:/[A-Z]{3,4})?[\s./-]+\d{2,4})",
        r"(\d{1,2}[\s/.-]+\d{1,2}[\s/.-]+\d{2,4})",  # DD/MM/YYYY or DD-MM-YYYY
    ]
    
    for i, pattern in enumerate(date_patterns, 1):
        matches = list(re.finditer(pattern, text_before))
        if matches:
            print(f"\nPattern {i} found {len(matches)} dates:")
            for match in matches:
                print(f"  - {match.group(1)}")
            print(f"→ Last date (Issue): {matches[-1].group(1)}")

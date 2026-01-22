import re

class SafeParser:
    def __init__(self):
        self.patterns = {
            "date_of_issue": [
                r"(?:Date\s*of\s*Issue|Issue\s*Date|DUZENLEM[AE]\s*TARIHI)[/:]?",
                r"(?:Date\s*of\s*[Il]ssue|[Il]ssue\s*Date)[/:]?",
            ]
        }
        self.date_pattern = r"(\d{1,2}[\s.]+[A-Z]{3}(?:/[A-Z]{3})?[\s.]+\d{4}|\d{2}\s*[-/.\s]\s*\d{2}\s*[-/.\s]\s*\d{4})"

    def extract_field_multiline(self, text: str, field_name: str, lookahead_lines: int = 4) -> str:
        if field_name not in self.patterns:
            return None
            
        label_patterns = self.patterns[field_name]
        
        for label_pattern in label_patterns:
            # Find all matches for the label
            matches = list(re.finditer(label_pattern, text, re.IGNORECASE | re.MULTILINE))
            
            for match in matches:
                start_idx = match.end()
                # Extract a window of text after the label
                # Estimate 100 chars per line
                window_size = lookahead_lines * 100
                window = text[start_idx:start_idx + window_size]
                
                # Try to find a date in this window
                date_match = re.search(self.date_pattern, window)
                if date_match:
                    return date_match.group(1).strip()
                    
        return None

text = """
/Issuing Authority
f/ Date of Issue
MOFA, DEPARTMENT OF PASSPORT
25 FEB 2021
ag4 wet/ Hoider's Signaturs
"""

parser = SafeParser()
doi = parser.extract_field_multiline(text, "date_of_issue")
print(f"Extracted Date: {doi}")

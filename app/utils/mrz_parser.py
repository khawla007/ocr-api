import re
from datetime import datetime
from typing import Optional, Dict, Any

def parse_passport_date(date_str: str) -> Optional[str]:
    """
    Parse passport date format to ISO 8601

    Args:
        date_str: Date string in YYMMDD or YYYYMMDD format

    Returns:
        ISO 8601 date string or None
    """
    if not date_str:
        return None

    # Handle both YYMMDD (6 digits) and YYYYMMDD (8 digits) formats
    if len(date_str) == 6:
        # YYMMDD format
        year = int(date_str[:2])
        month = int(date_str[2:4])
        day = int(date_str[4:6])

        # Determine century - assume 1900s for years > current year, else 2000s
        current_year = datetime.now().year % 100
        century = 1900 if year > current_year else 2000
        full_year = century + year
    elif len(date_str) == 8:
        # YYYYMMDD format
        year = int(date_str[:4])
        month = int(date_str[4:6])
        day = int(date_str[6:8])
        full_year = year
    else:
        return None

    try:
        # Validate date
        datetime(full_year, month, day)

        return f"{full_year:04d}-{month:02d}-{day:02d}"
    except ValueError:
        return None

def validate_country_code(code: str) -> Optional[str]:
    """Validate and normalize 3-letter country code"""
    if not code or len(code) != 3:
        return None
    return code.upper()

def normalize_name(name: str) -> str:
    """Normalize name format from MRZ (usually all caps, < separators)"""
    if not name:
        return ""

    # Replace MRZ separators with spaces
    normalized = re.sub(r'[<]+', ' ', name)

    # Convert to title case while preserving accent marks
    normalized = normalized.title()

    # Clean up extra spaces
    normalized = ' '.join(normalized.split())

    return normalized
import re
from typing import Dict, Any, Optional, Tuple, List

class FieldValidator:
    """Validate passport field values"""

    @staticmethod
    def validate_passport_number(number: str) -> Tuple[bool, str]:
        """Validate passport number format"""
        if not number or len(number) < 6:
            return False, "Invalid passport number length"

        # Remove spaces and convert to uppercase
        cleaned = re.sub(r'\s+', '', number).upper()

        # Basic alphanumeric check
        if not re.match(r'^[A-Z0-9<]+$', cleaned):
            return False, "Passport number contains invalid characters"

        return True, cleaned

    @staticmethod
    def validate_date(date_str: str) -> Tuple[bool, str]:
        """Validate date format (YYYY-MM-DD)"""
        if not date_str:
            return False, "Empty date"

        try:
            from datetime import datetime
            datetime.strptime(date_str, '%Y-%m-%d')
            return True, date_str
        except ValueError:
            return False, "Invalid date format"

    @staticmethod
    def validate_name(name: str) -> Tuple[bool, str]:
        """Validate person name"""
        if not name or len(name.strip()) < 2:
            return False, "Name too short"

        # Clean and normalize
        cleaned = ' '.join(name.split())

        if len(cleaned) > 100:
            return False, "Name too long"

        return True, cleaned

    @staticmethod
    def validate_pin_code(pin: str) -> Tuple[bool, str]:
        """Validate PIN/Postal code format"""
        if not pin:
            return True, ""  # PIN is optional
        
        cleaned = re.sub(r'\s+', '', pin)
        
        # Indian PIN: 6 digits
        if re.match(r'^\d{6}$', cleaned):
            return True, cleaned
        
        # US ZIP: 5 digits or 5+4 format
        if re.match(r'^\d{5}(-\d{4})?$', cleaned):
            return True, cleaned
        
        # UK Postal code format
        if re.match(r'^[A-Z]{1,2}\d[A-Z\d]? ?\d[A-Z]{2}$', cleaned.upper()):
            return True, cleaned.upper()
        
        # Canadian postal code format
        if re.match(r'^[A-Z]\d[A-Z] ?\d[A-Z]\d$', cleaned.upper()):
            return True, cleaned.upper()
        
        return False, "Invalid postal code format"

    @staticmethod
    def validate_email(email: str) -> Tuple[bool, str]:
        """Validate email address"""
        if not email:
            return True, ""  # Email is optional in some contexts
        
        email = email.strip()
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        
        if re.match(pattern, email):
            return True, email.lower()
        
        return False, "Invalid email format"

    @staticmethod
    def validate_phone(phone: str) -> Tuple[bool, str]:
        """Validate phone number"""
        if not phone:
            return True, ""  # Phone is optional in some contexts
        
        # Remove all non-digit characters
        digits = re.sub(r'[^\d+]', '', phone)
        
        # Check if has reasonable number of digits (7-15)
        if 7 <= len(digits) <= 15:
            return True, digits
        
        return False, "Invalid phone number"

    @staticmethod
    def validate_gender(gender: str) -> Tuple[bool, str]:
        """Validate gender value"""
        if not gender:
            return False, "Gender is required"
        
        gender_upper = gender.strip().upper()
        
        # Accept M, F, X and full words
        if gender_upper in ['M', 'F', 'X', 'MALE', 'FEMALE', 'OTHER']:
            # Normalize to single letter
            if gender_upper == 'MALE':
                return True, 'M'
            elif gender_upper == 'FEMALE':
                return True, 'F'
            elif gender_upper == 'OTHER':
                return True, 'X'
            return True, gender_upper
        
        return False, "Invalid gender value"

    @staticmethod
    def validate_place_of_birth(place: str) -> Tuple[bool, str]:
        """Validate place of birth"""
        if not place or len(place.strip()) < 2:
            return False, "Place of birth too short"
        
        cleaned = ' '.join(place.split())
        
        if len(cleaned) > 100:
            return False, "Place of birth too long"
        
        # Check if it contains at least some letters
        if not re.search(r'[A-Za-z]', cleaned):
            return False, "Place of birth must contain letters"
        
        return True, cleaned

    @staticmethod
    def validate_field_by_name(field_name: str, value: str) -> Tuple[bool, Optional[str]]:
        """Validate field based on its name"""
        field_name_lower = field_name.lower()
        
        if 'passport_number' in field_name_lower or 'document_number' in field_name_lower:
            return FieldValidator.validate_passport_number(value)
        elif 'email' in field_name_lower:
            return FieldValidator.validate_email(value)
        elif 'phone' in field_name_lower or 'mobile' in field_name_lower:
            return FieldValidator.validate_phone(value)
        elif 'name' in field_name_lower:
            return FieldValidator.validate_name(value)
        elif 'gender' in field_name_lower or 'sex' in field_name_lower:
            return FieldValidator.validate_gender(value)
        elif 'place_of_birth' in field_name_lower or 'birth_place' in field_name_lower:
            return FieldValidator.validate_place_of_birth(value)
        elif 'pin' in field_name_lower or 'postal' in field_name_lower or 'zip' in field_name_lower:
            return FieldValidator.validate_pin_code(value)
        elif 'date' in field_name_lower or 'birth' in field_name_lower or 'expiry' in field_name_lower or 'expiration' in field_name_lower:
            return FieldValidator.validate_date(value)
        elif 'country' in field_name_lower or 'nationality' in field_name_lower:
            # Accept both 3-letter codes and full names
            if not value:
                return False, "Country/nationality is required"
            
            value_clean = value.strip()
            
            # If it's a 3-letter code, validate format
            if len(value_clean) == 3 and value_clean.isalpha():
                return True, value_clean.upper()
            # If it's a full name, just check it's not empty
            elif len(value_clean) >= 2:
                return True, value_clean
            else:
                return False, "Invalid country/nationality format"
        else:
            # Generic validation for unknown fields
            if not value or not value.strip():
                return False, "Empty field value"
            return True, value.strip()
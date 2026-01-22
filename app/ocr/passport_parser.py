"""
Passport Field Extraction Parser

Specialized parser for extracting structured data from passport OCR results.
Handles MRZ (Machine Readable Zone) parsing and passport field extraction.
"""

import re
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List, Tuple
import pycountry

# Configure logger
logger = logging.getLogger(__name__)


class PassportParser:
    """Specialized parser for passport documents"""

    def __init__(self):
        # Regular expressions for passport fields
        self.patterns = {
            # Passport number patterns
            "passport_number": [
                r"Passport\s*(?:No|Number|#)[:\s]*([A-Z0-9]{6,9})",
                r"Document\s*(?:No|Number|Num)[:\s]*([A-Z0-9]{6,9})",
                r"P\s*<\s*([A-Z]{3})\s*<\s*([A-Z0-9]{7,9})",  # MRZ format
            ],

            # Name patterns - Relaxed to handle missing colons/OCR noise
            "surname": [
                r"(?:Surname|Last\s*Name)[/:]?\s*([A-Z\s-]+)",
                r"Surname[/]Last\s*Name[:\s]*([A-Z\s-]+)",
                r"Family\s*Name[:\s]*([A-Z\s-]+)",
                r"[0-9]*[|/]\s*Surname[:\s]*([A-Z\s-]+)", # Handle noise like 34419/Surname
            ],
            "given_names": [
                r"(?:Given|First)\s*Names?[/:]?\s*([A-Z\s-]+)",
                r"Given\s*Names?[:\s]*([A-Z\s-]+)",
                r"Forename[s]?[:\s]*([A-Z\s-]+)",
                r"[|/]\s*Given\s*Names?[:\s(]*([A-Z\s-]+)", # Handle / Given Name()
            ],
            # Also add full_name pattern for cases where OCR returns "Name: JOHN DOE"
            "full_name": [
                r"Name[:\s]*([A-Z][A-Z\s]+)",  # Match "Name: JOHN DOE"
                r"Full\s*Name[:\s]*([A-Z][A-Z\s]+)",
                r"(?:Given\s*Names?|First\s*Name)\s*[:/]?\s*([A-Z\s-]+)",
            ],

            # Date patterns
            "date_of_birth": [
                r"(?:Date\s*of\s*Birth|DOB)[/:]?\s*(\d{2}[-/.\s]\d{2}[-/.\s]\d{4})",
                r"Birth\s*Date[:\s]*(\d{2}[-/.\s]\d{2}[-/.\s]\d{4})",
                r"Born[:\s]*(\d{2}[-/.\s]\d{2}[-/.\s]\d{4})",
                r"[|/]\s*Date\s*of\s*Birth[:\s]*(\d{2}[-/.\s]\d{2}[-/.\s]\d{4})",
            ],
            "date_of_issue": [
                # ULTRA-FLEXIBLE patterns to handle ALL OCR spelling mistakes
                # Handles: "Date", "Dote", "oate", "Oate", "Date", etc.
                # Handles: "Issue", "istue", "lssue", "1ssue", "isue", etc.

                # Pattern 1: Very flexible - any word starting with D/d/O/o followed by "ate" or similar
                # Then "of" or "o" or "ot", then any word starting with I/i/L/l/1 and containing "ss" or "st"
                r"[DdOo0][aoAO0][tT][eE]?\s*[oO0][fFtT]?\s*[IilL1][sS5][sS5tT]?[uU]?[eE][/:]?\s*(\d{1,2}[\s./-]+[A-Z]{3}(?:/[A-Z]{3})?[\s./-]+\d{2,4})",

                # Pattern 2: Multi-line version of above
                r"[DdOo0][aoAO0][tT][eE]?\s*[oO0][fFtT]?\s*[IilL1][sS5][sS5tT]?[uU]?[eE][/:]?\s*(?:\n.*?){0,4}?(\d{1,2}[\s./-]+[A-Z]{3}(?:/[A-Z]{3})?[\s./-]+\d{2,4})",

                # Pattern 3: Numeric dates - same flexibility
                r"[DdOo0][aoAO0][tT][eE]?\s*[oO0][fFtT]?\s*[IilL1][sS5][sS5tT]?[uU]?[eE][/:]?\s*(\d{2}\s*[-/.\s]\s*\d{2}\s*[-/.\s]\s*\d{4})",

                # Pattern 4: Multi-line numeric
                r"[DdOo0][aoAO0][tT][eE]?\s*[oO0][fFtT]?\s*[IilL1][sS5][sS5tT]?[uU]?[eE][/:]?\s*(?:\n.*?){0,4}?(\d{2}\s*[-/.\s]\s*\d{2}\s*[-/.\s]\s*\d{4})",

                # Pattern 5: Just "Issue Date" or variations
                r"[IilL1][sS5][sS5tT]?[uU]?[eE]\s*[DdOo0][aoAO0][tT][eE][/:]?\s*(\d{1,2}[\s./-]+[A-Z]{3}(?:/[A-Z]{3})?[\s./-]+\d{2,4})",

                # Pattern 6: Turkish passports
                r"DUZENLEM[AE]\s*TARIHI[/:]?\s*(\d{1,2}[\s.]+[A-Z]{3}(?:/[A-Z]{3})?[\s.]+\d{4})",

                # Pattern 7: Fallback - look for date pattern near common words
                r"(?:delivrance|dalivn|delivery|emision|issuance|grant)[/:]?\s*(?:\n.*?){0,3}?(\d{1,2}[\s./-]+[A-Z]{3}(?:/[A-Z]{3})?[\s./-]+\d{2,4})",

                # Pattern 8: Just "Issued" or similar
                r"(?:Issued|Granted|Made)[/:]?\s*(?:\n.*?){0,2}?(\d{1,2}[\s./-]+[A-Z]{3}(?:/[A-Z]{3})?[\s./-]+\d{2,4})",

                # Pattern 9: Generic date after DOB and before Expiry (use smart extraction logic)
                r"(?:Issued|Date\s*of\s*Issue|Issue\s*Date)[^\n]*?(\d{1,2}[\s./-]+\w{3,}[\s./-]+\d{2,4}|\d{2}[\s./-]\d{2}[\s./-]\d{4})",
            ],
            "date_of_expiry": [
                r"(?:Date\s*of\s*Expir(?:y|ation)|Expires?)[/:]?\s*(\d{2}[-/.\s]\d{2}[-/.\s]\d{4})",
                r"[|/]\s*Date\s*of\s*Expiry[:\s]*(\d{2}[-/.\s]\d{2}[-/.\s]\d{4})",
            ],

            # Place of birth
            "place_of_birth": [
                # More flexible: match until next label or end
                r"Place\s*of\s*Birth[^\n]*\n([A-Z\s]+?)(?=\n\s*[A-Z]|$)",
                r"Place\s*of\s*Birth[:\s]*([A-Za-z\s,-]+?)(?=\n|  |$)", # Non-greedy, stop at newline or double space
                r"Born\s*at[:\s]*([A-Za-z\s,-]+?)(?=\n|  |$)",
                r"[|/]\s*Place\s*of\s*Birth[:\s]*([A-Za-z\s,-]+?)(?=\n|  |$)",
            ],

            # Nationality patterns - more flexible to handle OCR variations
            "nationality": [
                # FIRST: Handle bilingual format - value on next line after label
                # Match "Nationality..." then newline then capture uppercase letters
                r"Nationality[^\n]*\n([A-Z]+)(?:/[A-Z]+)?",
                # Standard patterns with colon/space on same line
                r"Nationality[:\s]+([A-Z]{4,})",
                r"National[:\s]+([A-Z]{4,})", # Without "ity", require at least 4 chars
                r"Citizen(?:ship)?[:\s]+([A-Z]{4,})",
                # Handle label with / then newline
                r"Nationality/[^\n]*\n\s*([A-Z]{3,})",
                # Last resort: case-insensitive with better bounds
                r"(?i)nationality[:\s]*\n\s*([A-Z]{3,})",
            ],

            # Issuing authority
            "issuing_authority": [
                r"Issuing\s*Authority[:\s]*([A-Za-z\s,-]+)",
                r"Authority[:\s]*([A-Za-z\s,-]+)",
            ],

            # Sex/Gender
            "sex": [
                r"Sex[:\s]*([MF])",
                r"Gender[:\s]*([MF])",
                r"[|/]\s*Sex[:\s]*([MF])",
            ],

            # Back-side fields - use line-based extraction to stop at next label
            "father_name": [
                # Match label at start of line, capture until end of same line only
                r"Father['']?s\s*Name[:\s]*\n*([A-Z ]+?)(?=\n|$)",
                r"Father[:\s]*\n*([A-Z ]+?)(?=\n|$)",
                r"Name\s*of\s*Father\s*/\s*Legal\s*Guardian[:\s]*\n?(?:[A-Z0-9]+\n)?([A-Z ]+?)(?=\n|$)",
                r"Name\s*of\s*Father[:\s]*\n?(?:[A-Z0-9]+\n)?([A-Z ]+?)(?=\n|$)",
            ],
            "mother_name": [
                r"Mother['']?s\s*Name[:\s]*\n*([A-Z ]+?)(?=\n|$)",
                r"Mother[:\s]*\n*([A-Z ]+?)(?=\n|$)",
                r"Name\s*of\s*Mother[:\s]*\n?(?:[A-Z0-9]+\n)?([A-Z ]+?)(?=\n|$)",
            ],
            "address": [
                # Stop at next section label like "Emergency Contact"
                r"(?:Permanent\s*)?Address[:\s]*\n*([A-Za-z0-9\s,.-]+?)(?=\n\s*(?:Emergency|Telephone|PIN|$))",
                r"Address\s+of\s+Holder[:\s]*\n*([A-Za-z0-9\s,.-]+?)(?=\n\s*(?:Emergency|Telephone|PIN|$))",
                r"[Aa]dd(?:res)?s?[:\s]*\n*([A-Za-z0-9\s,.-]+?)(?=\n\s*(?:Emergency|Telephone|PIN|$))",
                # Handle multi-line with line limit
                r"(?:\d{1,4}[,\s]*)?[A-Za-z0-9\s,.-]+(?:\n[A-Za-z0-9\s,.-]+){0,3}(?=\n\s*(?:Emergency|Telephone|PIN|$|\n\n))",
            ],
            "pin_code": [
                r"PIN[:\s]*([0-9]{6})",
                r"Pin\s*Code[:\s]*([0-9]{6})",
                r"([0-9]{6})\s*$", # Pin code at end of line
            ]
        }

        # MRZ (Machine Readable Zone) pattern
        self.mrz_pattern = re.compile(
            r"P[A-Z<]{3}<[A-Z<]{3}<<\n[A-Z0-9<]{9}[A-Z0-9<]\n\d{6}[MF]\d{7}[A-Z0-9<]\n[A-Z0-9<]{14}",
            re.MULTILINE
        )
        
        # Indian States and UTs for address parsing
        self.indian_states = [
            "ANDHRA PRADESH", "ARUNACHAL PRADESH", "ASSAM", "BIHAR", "CHHATTISGARH",
            "GOA", "GUJARAT", "HARYANA", "HIMACHAL PRADESH", "JHARKHAND",
            "KARNATAKA", "KERALA", "MADHYA PRADESH", "MAHARASHTRA", "MANIPUR",
            "MEGHALAYA", "MIZORAM", "NAGALAND", "ODISHA", "PUNJAB",
            "RAJASTHAN", "SIKKIM", "TAMIL NADU", "TELANGANA", "TRIPURA",
            "UTTAR PRADESH", "UTTARAKHAND", "WEST BENGAL", "DELHI", "CHANDIGARH",
            "JAMMU AND KASHMIR", "LADAKH", "PUDUCHERRY", "ANDAMAN AND NICOBAR",
            "DADRA AND NAGAR HAVELI", "DAMAN AND DIU", "LAKSHADWEEP"
        ]

        # Dynamic nationality mapping - using pycountry for all countries
        self.nationality_map = self._build_nationality_map()

    def _build_nationality_map(self) -> Dict[str, str]:
        """
        Build dynamic nationality mapping using pycountry and common demonym patterns.
        This supports all countries recognized by ISO 3166-1 alpha-3.
        """
        nationality_map = {}
        
        # Common demonym patterns and their mappings
        # Format: country_name_suffix -> demonym_suffix
        demonym_patterns = {
            '': 'AN',           # Canada -> Canadian
            'LAND': 'ER',       # Finland -> Finn, Thailand -> Thai, Poland -> Pole
            'IA': 'AN',         # India -> Indian, Russia -> Russian
            'A': 'N',           # China -> Chinese, Japan -> Japanese
            'STAN': 'I',        # Pakistan -> Pakistani
            'O': 'ESE',         # Morocco -> Moroccan
            'E': 'ESE',         # Ukraine -> Ukrainian
            'US': 'AN',         # Cyprus -> Cypriot (exception)
            'IS': 'IS',         # Philippines -> Filipino
            'AF': 'AN',         # Iraq -> Iraqi
            'SA': 'I',          # Russia -> Russian (exception)
            'CA': 'CAN',        # America -> American (exception)
            'ER': 'IAN',        # Nigeria -> Nigerian
        }
        
        # Exception mappings for specific countries
        exceptions = {
            'USA': 'AMERICAN',
            'UK': 'BRITISH',
            'GBR': 'BRITISH',
            'PHL': 'FILIPINO',
            'GRC': 'GREEK',
            'SGP': 'SINGAPOREAN',
            'MYS': 'MALAYSIAN',
            'IND': 'INDIAN',
            'PAK': 'PAKISTANI',
            'BGD': 'BANGLADESHI',
            'NPL': 'NEPALESE',
            'LKA': 'SRI LANKAN',
            'ARE': 'EMIRATI',
            'ISR': 'ISRAELI',
            'IRQ': 'IRAQI',
            'KWT': 'KUWAITI',
            'OMN': 'OMANI',
            'QAT': 'QATARI',
            'SAU': 'SAUDI',
            'TUR': 'TURKISH',
            'CHE': 'SWISS',
            'NLD': 'DUTCH',
            'THA': 'THAI',
            'VNM': 'VIETNAMESE',
            'LAO': 'LAOTIAN',
            'KHM': 'CAMBODIAN',
            'MMR': 'MYANMAR',
            'HKG': 'HONG KONGER',
            'NZL': 'NEW ZEALANDER',
            'ZAF': 'SOUTH AFRICAN',
            'FJI': 'FIJIAN',
        }
        
        # Build map for all countries using pycountry
        for country in pycountry.countries:
            code = country.alpha_3
            name = country.name.upper()
            
            # Use exception mapping if available
            if code in exceptions:
                nationality_map[code] = exceptions[code]
            else:
                # Build demonym using common patterns
                demonym = self._build_demonym(name, demonym_patterns)
                nationality_map[code] = demonym
        
        logger.info(f"Built nationality map for {len(nationality_map)} countries")
        return nationality_map
    
    def _build_demonym(self, country_name: str, patterns: Dict[str, str]) -> str:
        """Build demonym from country name using pattern matching"""
        country_name = country_name.upper()
        
        # Apply patterns in order of specificity
        for suffix, replacement in patterns.items():
            if country_name.endswith(suffix):
                # Remove suffix and add replacement
                base = country_name[:-len(suffix)] if suffix else country_name
                demonym = base + replacement
                
                # Handle special cases
                if demonym.endswith('IIAN'):
                    demonym = demonym[:-4] + 'AN'
                elif demonym.endswith('IANIAN'):
                    demonym = demonym[:-4]
                elif demonym.endswith('ESESE'):
                    demonym = demonym[:-2]
                
                return demonym
        
        # Fallback: country name + 'AN'
        return country_name + 'AN'

    def _clean_city_name(self, text: str) -> str:
        """Remove PIN codes and special chars from city name"""
        # Remove 6 digit PIN (with optional space)
        text = re.sub(r'\d{3}\s?\d{3}', '', text)
        # Remove the word "PIN" (case insensitive)
        text = re.sub(r'\bPIN\b', '', text, flags=re.IGNORECASE)
        # Remove trailing/leading special chars
        text = re.sub(r'^[\s,.-]+|[\s,.-]+$', '', text)
        return self._title_case(text)

    def normalize_date(self, date_str: str) -> Optional[str]:
        """
        Normalize date string to YYYY-MM-DD format

        Args:
            date_str: Date string in various formats

        Returns:
            Normalized date string or None if invalid
        """
        try:
            # Month name mappings (English and common abbreviations in multiple languages)
            month_map = {
                # English
                'JAN': '01', 'FEB': '02', 'MAR': '03', 'APR': '04', 'MAY': '05', 'JUN': '06',
                'JUL': '07', 'AUG': '08', 'SEP': '09', 'OCT': '10', 'NOV': '11', 'DEC': '12',
                # Turkish (Türkçe)
                'OCA': '01', 'SUB': '02', 'MAR': '03', 'NIS': '04', 'MAY': '05', 'HAZ': '06',
                'TEM': '07', 'AGU': '08', 'EYL': '09', 'EKI': '10', 'KAS': '11', 'ARA': '12',
                # French (Français)
                'JANV': '01', 'FEVR': '02', 'FÉVR': '02', 'MARS': '03', 'AVR': '04', 'MAI': '05',
                'JUIN': '06', 'JUIL': '07', 'AOUT': '08', 'AOÛT': '08', 'SEPT': '09', 'OCT': '10',
                'NOV': '11', 'DEC': '12', 'DÉC': '12',
                # Spanish (Español)
                'ENE': '01', 'FEB': '02', 'FEBR': '02', 'MAR': '03', 'ABR': '04', 'MAY': '05',
                'JUN': '06', 'JUL': '07', 'AGO': '08', 'SET': '09', 'SEPT': '09', 'OCT': '10',
                'NOV': '11', 'DIC': '12',
                # German (Deutsch)
                'JÄN': '01', 'JAN': '01', 'FEB': '02', 'MÄR': '03', 'MRZ': '03', 'APR': '04',
                'MAI': '05', 'JUN': '06', 'JUL': '07', 'AUG': '08', 'SEP': '09', 'OKT': '10',
                'NOV': '11', 'DEZ': '12',
                # Italian (Italiano)
                'GEN': '01', 'FEB': '02', 'MAR': '03', 'APR': '04', 'MAG': '05', 'GIU': '06',
                'LUG': '07', 'AGO': '08', 'SET': '09', 'OTT': '10', 'NOV': '11', 'DIC': '12',
                # Portuguese (Português)
                'JAN': '01', 'FEV': '02', 'MAR': '03', 'ABR': '04', 'MAI': '05', 'JUN': '06',
                'JUL': '07', 'AGO': '08', 'SET': '09', 'OUT': '10', 'NOV': '11', 'DEZ': '12',
                # Dutch (Nederlands)
                'JAN': '01', 'FEB': '02', 'MRT': '03', 'APR': '04', 'MEI': '05', 'JUN': '06',
                'JUL': '07', 'AUG': '08', 'SEP': '09', 'OKT': '10', 'NOV': '11', 'DEC': '12',
                # Russian (Русский) - transliterated
                'YAN': '01', 'F EV': '02', 'FEV': '02', 'MAR': '03', 'APR': '04', 'MAY': '05',
                'IYN': '06', 'IYUL': '07', 'AVG': '08', 'SEN': '09', 'OKT': '10', 'NOY': '11', 'DEK': '12',
                # Arabic (transliterated)
                'YAN': '01', 'FEB': '02', 'MAR': '03', 'APR': '04', 'MAY': '05', 'YUN': '06',
                'YUL': '07', 'AGH': '08', 'SEP': '09', 'OKT': '10', 'NOV': '11', 'DIS': '12',
                # Chinese (transliterated)
                'YI': '01', 'ER': '02', 'SAN': '03', 'SI': '04', 'WU': '05', 'LIU': '06',
                'QI': '07', 'BA': '08', 'JIU': '09', 'SHI': '10', 'SHIY': '11', 'SHIER': '12',
                # Japanese (Romaji)
                'ICHI': '01', 'NI': '02', 'SAN': '03', 'SHI': '04', 'GO': '05', 'ROKU': '06',
                'SHICHI': '07', 'HACHI': '08', 'KU': '09', 'JU': '10', 'ICHI': '11', 'JUNI': '12',
                # Korean (transliterated)
                'IL': '01', 'I': '02', 'SAM': '03', 'SA': '04', 'O': '05', 'YUK': '06',
                'CHIL': '07', 'PAL': '08', 'GU': '09', 'SIP': '10', 'SIBIL': '11', 'SIBI': '12',
                # Greek (transliterated)
                'IAN': '01', 'FEB': '02', 'MAR': '03', 'APR': '04', 'MAI': '05', 'IOUN': '06',
                'IOUL': '07', 'AUG': '08', 'SEP': '09', 'OKT': '10', 'NOV': '11', 'DEK': '12',
            }
            
            # Check if date contains month names (e.g., "20 AGU/AUG 2021", "12.MAY.2022")
            month_name_pattern = r'(\d{1,2})[\s.]+([A-Z]{3,4})(?:/[A-Z]{3,4})?[\s.]+(\d{4})'
            match = re.match(month_name_pattern, date_str.strip().upper())
            
            if match:
                day = match.group(1).zfill(2)
                month_abbr = match.group(2)
                year = match.group(3)
                
                # Convert month abbreviation to number
                month_num = month_map.get(month_abbr)
                if month_num:
                    return f"{year}-{month_num}-{day}"
            
            # Remove extra spaces and normalize separators
            date_str = date_str.strip().replace('/', '-').replace(' ', '-').replace('.', '-')

            # Try different date formats (common passport formats from around the world)
            formats = [
                # Standard ISO format
                "%Y-%m-%d",
                # European formats (day first)
                "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%Y",
                # US format (month first)
                "%m-%d-%Y", "%m/%d/%Y",
                # Two-digit year formats
                "%d-%m-%y", "%m-%d-%y", "%y-%m-%d",
                # Formats with single quotes/delimiters
                "%d %m %Y", "%m %d %Y",
            ]

            for fmt in formats:
                try:
                    date_obj = datetime.strptime(date_str, fmt)
                    return date_obj.strftime("%Y-%m-%d")
                except ValueError:
                    continue

            return None
        except Exception as e:
            logger.debug(f"Date normalization failed: {e}")
            return None

    def extract_mrz_data(self, text: str) -> Dict[str, Any]:
        """
        Extract data from Machine Readable Zone (MRZ)

        Args:
            text: OCR extracted text

        Returns:
            Dictionary with MRZ parsed data
        """
        mrz_data = {
            "found": False,
            "document_type": "",
            "issuing_country": "",
            "document_number": "",
            "check_digit_document": "",
            "nationality": "",
            "date_of_birth": "",
            "check_digit_dob": "",
            "sex": "",
            "date_of_expiry": "",
            "check_digit_expiry": "",
            "optional_data": ""
        }

        try:
            # Clean text for MRZ detection
            # Remove spaces but keep newlines to preserve structure
            lines = [line.strip().upper().replace(' ', '') for line in text.split('\n') if line.strip()]
            
            mrz_lines = []
            
            # Strategy: Look for two consecutive lines that look like MRZ
            for i in range(len(lines) - 1):
                line1 = lines[i]
                line2 = lines[i+1]

                # Line 1 characteristics:
                # - Starts with P, V, I, A, C OR country code (like BGD, IND, USA)
                # - Contains '<'
                # - Length > 30 (usually 44)
                is_line1 = (len(line1) > 30 and
                           '<' in line1 and
                           line1.count('<') >= 3 and  # Must have multiple < separators (MRZ format)
                           (line1[0] in 'PVIAC' or re.match(r'^[A-Z]{3}<', line1)))

                # Line 2 characteristics:
                # - Starts with alphanumeric
                # - Contains digits (DOB, Expiry, etc.)
                # - Length > 30 (usually 44)
                is_line2 = (len(line2) > 30 and
                           re.search(r'\d', line2) and
                           re.match(r'^[A-Z0-9<]', line2))

                if is_line1 and is_line2:
                    mrz_lines = [line1, line2]
                    break
            
            # Fallback: Try to find lines individually if consecutive check fails
            if not mrz_lines:
                potential_l1 = []
                potential_l2 = []

                for line in lines:
                    if len(line) > 30 and '<' in line and line.count('<') >= 3:
                        # Accept both standard P< format and country code format
                        if line[0] in 'PVIAC' or re.match(r'^[A-Z]{3}<', line):
                            potential_l1.append(line)
                        elif re.search(r'\d', line) and re.match(r'^[A-Z0-9<]', line):
                            potential_l2.append(line)

                if potential_l1 and potential_l2:
                    # Take the longest/most likely candidates
                    mrz_lines = [potential_l1[0], potential_l2[0]]

            if len(mrz_lines) >= 2:
                mrz_data["found"] = True
                line1 = mrz_lines[0]
                line2 = mrz_lines[1]

                # Detect format: Standard P<XX< vs Country Code format (XX<)
                # Standard: P<IND<<HARMAN<PREET...
                # Country format: BGD<AKTER<<SHANTA...
                is_country_format = re.match(r'^[A-Z]{3}<', line1)

                if is_country_format:
                    # Country code format: BGD<AKTER<<SHANTA...
                    # Country code is at positions 0-2
                    mrz_data["document_type"] = "P"  # Default to Passport
                    mrz_data["issuing_country"] = line1[0:3]

                    # Extract names - format: CC<SURNAME<<GIVEN<NAMES
                    # Remove CC< prefix (4 chars)
                    name_part = line1[4:]
                    parts = name_part.split('<<')

                    if len(parts) >= 1:
                        surname = parts[0].replace('<', ' ').strip()
                        mrz_data["surname"] = surname

                    if len(parts) >= 2:
                        given_names = parts[1].replace('<', ' ').strip()
                        mrz_data["given_names"] = given_names
                else:
                    # Standard format: P<XX<LASTNAME<<FIRSTNAME<MIDDLENAME
                    # Example: P<IND<<HARMAN<PREET<<<<<<<<<<<<<<<<<<<<<<<<<
                    
                    # FIX: Handle OCR error where '<' is read as 'P'
                    # When P<CAN< is read as PCAN<, we need to correct it
                    # Check if line starts with PP followed by 3-letter country code and <
                    if re.match(r'^PP[A-Z]{3}<', line1):
                        # Replace the second 'P' (which should be '<') with '<'
                        line1 = 'P<' + line1[2:]
                        logger.debug(f"Corrected OCR error: PP -> P<, line1 is now: {line1}")
                    
                    if len(line1) >= 2:
                        mrz_data["document_type"] = line1[0]
                        if len(line1) >= 5:
                            mrz_data["issuing_country"] = line1[2:5].replace('<', '')

                        # Extract names
                        # Format: P<CC<SURNAME<<GIVEN<NAMES
                        # Split by << to separate surname and given names
                        try:
                            # Remove P<CC< prefix (5 chars)
                            name_part = line1[5:]
                            parts = name_part.split('<<')

                            if len(parts) >= 1:
                                # Surname is the first part, replace single < with space
                                surname = parts[0].replace('<', ' ').strip()
                                mrz_data["surname"] = surname

                            if len(parts) >= 2:
                                # Given names are the second part
                                given_names = parts[1].replace('<', ' ').strip()
                                mrz_data["given_names"] = given_names
                        except Exception as e:
                            logger.debug(f"MRZ name parsing failed: {e}")

                # Parse line 2: DOCUMENTNUMBER<<CHECKDIGIT<OPTIONALDATA
                # Z8082486<9IND9202058M34120531070381043424<50
                # Doc Num: 0-9 (9 chars)
                # Check: 9
                # Nat: 10-13 (3 chars)
                # DOB: 13-19 (6 chars)
                # Check: 19
                # Sex: 20
                # Expiry: 21-27 (6 chars)
                # Check: 27
                # Personal: 28+
                
                # FIX: Handle OCR error where '<<' is read as 'PP' at start of line2
                # When <<560866 is read as PP560866, we need to correct it
                if line2.startswith('PP'):
                    line2 = '<<' + line2[2:]
                    logger.debug(f"Corrected OCR error: PP -> << at start of line2, line2 is now: {line2}")
                
                if len(line2) >= 9:
                    mrz_data["document_number"] = line2[:9].replace('<', '')
                
                if len(line2) >= 13:
                    mrz_data["nationality"] = line2[10:13].replace('<', '')
                
                if len(line2) >= 19:
                    dob = line2[13:19]
                    if dob.isdigit():
                        # Convert YYMMDD to YYYY-MM-DD
                        year = int(dob[0:2])
                        month = dob[2:4]
                        day = dob[4:6]
                        # Assume 1900s for years >= 50, 2000s otherwise
                        full_year = 1900 + year if year >= 50 else 2000 + year
                        mrz_data["date_of_birth"] = f"{full_year}-{month}-{day}"

                if len(line2) >= 21:
                    mrz_data["sex"] = line2[20]

                if len(line2) >= 27:
                    expiry = line2[21:27]
                    if expiry.isdigit():
                        year = int(expiry[0:2])
                        month = expiry[2:4]
                        day = expiry[4:6]
                        full_year = 1900 + year if year >= 50 else 2000 + year
                        mrz_data["date_of_expiry"] = f"{full_year}-{month}-{day}"

        except Exception as e:
            logger.error(f"MRZ parsing failed: {e}")

        return mrz_data

    def parse_address(self, address_str: str, country_code: str = "") -> Dict[str, str]:
        """
        Parse address string to extract City, State, Country
        """
        details = {
            "city": "",
            "state": "",
            "country": ""
        }

        # Get country name from code using pycountry
        try:
            country = pycountry.countries.get(alpha_3=country_code)
            if country:
                details["country"] = country.name
            else:
                # Fallback to code if not found
                details["country"] = country_code
        except Exception:
            details["country"] = country_code

        if not address_str:
            return details

        try:
            # Clean up address
            clean_addr = address_str.replace('\n', ', ').strip()
            # Split by comma
            parts = [p.strip() for p in clean_addr.split(',') if p.strip()]

            # Heuristics for Indian addresses
            if country_code == "IND" or details["country"] == "India":
                # Try to find state
                found_state = ""
                state_idx = -1
                
                # Check from end of address first
                for i in range(len(parts) - 1, -1, -1):
                    part = parts[i].upper()
                    for state in self.indian_states:
                        if state in part:
                            found_state = self._title_case(state)
                            details["state"] = found_state
                            state_idx = i
                            break
                    if found_state:
                        break
                
                # Try to find city
                if found_state and state_idx > 0:
                    # The part before state is likely the city/district
                    candidate = parts[state_idx - 1]
                    details["city"] = self._clean_city_name(candidate)
                elif not found_state and parts:
                    # Fallback: Check last few parts for city-like strings
                    # Look for a part that is NOT a PIN code
                    for i in range(len(parts) - 1, -1, -1):
                        part = parts[i]
                        # If it contains a 6-digit number (with optional space), it might be City + PIN
                        if re.search(r'\d{3}\s?\d{3}', part):
                            cleaned = self._clean_city_name(part)
                            if len(cleaned) > 2:
                                details["city"] = cleaned
                                break
                        # If it doesn't look like just a number/PIN
                        elif not re.match(r'^[\d\s-]+$', part) and len(part) > 2:
                            details["city"] = self._clean_city_name(part)
                            break
                            
        except Exception as e:
            logger.debug(f"Address parsing failed: {e}")

        return details

    def _clean_city_name(self, text: str) -> str:
        """Remove PIN codes and special chars from city name"""
        # Remove 6 digit PIN (with optional space)
        text = re.sub(r'\d{3}\s?\d{3}', '', text)
        # Remove trailing/leading special chars
        text = re.sub(r'^[\s,.-]+|[\s,.-]+$', '', text)
        return self._title_case(text)

    def _title_case(self, text: str) -> str:
        """Helper to title case string"""
        return ' '.join(word.capitalize() for word in text.split())

    def extract_field(self, text: str, field_name: str) -> Optional[str]:
        """
        Extract specific field from text using regex patterns

        Args:
            text: OCR extracted text
            field_name: Name of field to extract

        Returns:
            Extracted field value or None
        """
        if field_name not in self.patterns:
            return None

        patterns = self.patterns[field_name]

        for pattern in patterns:
            try:
                match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
                if match:
                    value = match.group(1).strip()
                    # Clean up the value
                    value = re.sub(r'\s+', ' ', value)
                    value = re.sub(r'[<>]', '', value)
                    return value if value else None
            except Exception as e:
                logger.debug(f"Pattern failed for {field_name}: {e}")
                continue

        return None


    def extract_passport_fields(self, ocr_text: str, ocr_confidence: float = 0.0) -> Dict[str, Any]:
        """
        Extract all passport fields from OCR text

        Args:
            ocr_text: Text extracted by OCR
            ocr_confidence: Overall OCR confidence score

        Returns:
            Dictionary with extracted passport fields and confidence
        """
        try:
            # First try to extract MRZ data
            mrz_data = self.extract_mrz_data(ocr_text)
            
            print("DEBUG: Full OCR Text:")
            print(ocr_text)
            print("-" * 20)

            # Extract individual fields using patterns
            extracted_fields = {}

            # Basic information
            extracted_fields["document_type"] = "PASSPORT"
            extracted_fields["document_number"] = self.extract_field(ocr_text, "passport_number")
            extracted_fields["surname"] = self.extract_field(ocr_text, "surname")
            extracted_fields["given_names"] = self.extract_field(ocr_text, "given_names")

            # Extract full_name directly if available (for cases like "Name: JOHN DOE")
            full_name = self.extract_field(ocr_text, "full_name")
            if full_name:
                extracted_fields["full_name"] = full_name

            # Dates with normalization
            dob_str = self.extract_field(ocr_text, "date_of_birth")
            extracted_fields["date_of_birth"] = self.normalize_date(dob_str) if dob_str else None

            # DATE OF ISSUE: Use SMART POSITION-BASED EXTRACTION for ALL passports
            # Logic: Date of Issue is ALWAYS the last date before Date of Expiry
            doi_str = None
            
            # Find "Date of Expiry" position in text
            expiry_patterns = [
                r"Date\s*of\s*Expir(?:y|ation)",
                r"Expir(?:y|ation)\s*Date",
                r"Date\s*d['\"]?expiration",
                r"Expiry",
                r"Sphatysre",  # OCR error for expiry
                r"Expires",
                r"Validade",  # Portuguese
                r"Valable",   # French
            ]
            
            expiry_pos = -1
            for pattern in expiry_patterns:
                match = re.search(pattern, ocr_text, re.IGNORECASE)
                if match:
                    expiry_pos = match.start()
                    print(f"DEBUG: Found expiry marker at position {expiry_pos}: '{match.group()}'")
                    break
            
            if expiry_pos > 0:
                # Extract text BEFORE Date of Expiry
                text_before_expiry = ocr_text[:expiry_pos]
                
                # Look for ANY date pattern in the last 500 chars before expiry
                # This will be Date of Issue (since it comes right before expiry)
                search_window = text_before_expiry[-500:] if len(text_before_expiry) > 500 else text_before_expiry
                
                # Find all dates in this window - COMPREHENSIVE PATTERNS
                date_patterns = [
                    r"(\d{1,2}[\s./-]+[A-Z]{3,4}(?:/[A-Z]{3,4})?[\s./-]+\d{2,4})",  # Month names (25 MAY 23, SEPT 16)
                    r"(\d{1,2}[\s/.-]+\d{1,2}[\s/.-]+\d{2,4})",  # DD/MM/YYYY, DD-MM-YYYY
                ]
                
                for pattern in date_patterns:
                    matches = list(re.finditer(pattern, search_window, re.IGNORECASE))
                    if matches:
                        # Take the LAST date found (closest to expiry = issue date)
                        doi_str = matches[-1].group(1)
                        print(f"DEBUG: Smart extraction found Date of Issue: {doi_str}")
                        break
            
            # If smart extraction didn't work, try regex patterns as fallback
            if not doi_str:
                print("DEBUG: Smart extraction failed, trying regex fallback")
                doi_str = self.extract_field(ocr_text, "date_of_issue")
            
            extracted_fields["date_of_issue"] = self.normalize_date(doi_str) if doi_str else None

            doe_str = self.extract_field(ocr_text, "date_of_expiry")
            extracted_fields["date_of_expiry"] = self.normalize_date(doe_str) if doe_str else None

            # Personal details
            raw_place_of_birth = self.extract_field(ocr_text, "place_of_birth")
            print(f"DEBUG: Raw place_of_birth extracted: '{raw_place_of_birth}'")
            # FIX: Handle country codes in place of birth (e.g., "DUBAI ARE" -> "DUBAI, UNITED ARAB EMIRATES")
            if raw_place_of_birth:
                # Extract potential country code from end of string (3 uppercase letters)
                place_match = re.match(r'(.+?)\s([A-Z]{3})\s*$', raw_place_of_birth.strip())
                if place_match:
                    city_part = place_match.group(1).strip()
                    country_code = place_match.group(2)
                    print(f"DEBUG: place_of_birth match - city: '{city_part}', country_code: '{country_code}'")
                    # Try to map country code to full name using pycountry
                    try:
                        country_obj = pycountry.countries.get(alpha_3=country_code)
                        if country_obj:
                            extracted_fields["place_of_birth"] = f"{city_part}, {country_obj.name}"
                            print(f"DEBUG: place_of_birth converted to: '{extracted_fields['place_of_birth']}'")
                        else:
                            extracted_fields["place_of_birth"] = raw_place_of_birth
                    except:
                        extracted_fields["place_of_birth"] = raw_place_of_birth
                else:
                    extracted_fields["place_of_birth"] = raw_place_of_birth
                    print(f"DEBUG: place_of_birth no match, using raw: '{raw_place_of_birth}'")
            else:
                extracted_fields["place_of_birth"] = None
                print(f"DEBUG: place_of_birth is None")
            
            extracted_fields["nationality"] = self.extract_field(ocr_text, "nationality")
            print(f"DEBUG: Nationality extracted: '{extracted_fields['nationality']}'")
            # Handle bilingual nationality format (CANADIAN/CANADIENNE -> CANADIAN)
            if extracted_fields["nationality"] and "/" in extracted_fields["nationality"]:
                extracted_fields["nationality"] = extracted_fields["nationality"].split("/")[0]
                print(f"DEBUG: Nationality after split: '{extracted_fields['nationality']}'")
            extracted_fields["issuing_authority"] = self.extract_field(ocr_text, "issuing_authority")
            extracted_fields["sex"] = self.extract_field(ocr_text, "sex")

            # Back-side fields
            extracted_fields["father_name"] = self.extract_field(ocr_text, "father_name")
            print(f"DEBUG: Father Name Extracted: '{extracted_fields['father_name']}'")
            extracted_fields["mother_name"] = self.extract_field(ocr_text, "mother_name")
            extracted_fields["address"] = self.extract_field(ocr_text, "address")
            extracted_fields["pin_code"] = self.extract_field(ocr_text, "pin_code")

            # Parse address details
            # Use MRZ country code if available, otherwise don't assume any country
            country_code = ""
            if mrz_data["found"] and mrz_data.get("issuing_country"):
                country_code = mrz_data["issuing_country"]
            
            raw_address = extracted_fields.get("address", "")
            print(f"DEBUG: Raw Address Extracted: '{raw_address}'")
            
            address_details = self.parse_address(raw_address, country_code)
            print(f"DEBUG: Parsed Address Details: {address_details}")
            
            extracted_fields["city"] = address_details["city"]
            extracted_fields["state"] = address_details["state"]
            extracted_fields["country"] = address_details["country"]

            # Combine name (only if full_name wasn't already extracted directly)
            if "full_name" not in extracted_fields and extracted_fields["given_names"]:
                full_name = extracted_fields["given_names"]
                if extracted_fields["surname"]:
                    full_name += f" {extracted_fields['surname']}"
                extracted_fields["full_name"] = full_name.strip()

            # Prioritize MRZ data if available
            if mrz_data["found"]:
                if mrz_data["document_number"]:
                    extracted_fields["document_number"] = mrz_data["document_number"]
                
                # Only overwrite nationality if we don't have a good visual one
                # MRZ usually has 3-letter code (IND). Visual might have full name (INDIAN).
                if mrz_data["nationality"]:
                    current_nat = extracted_fields.get("nationality")
                    # Use MRZ nationality if visual is missing or shorter, but try to map it first
                    mrz_nat = mrz_data["nationality"]
                    
                    # Try to map MRZ nationality to full nationality (Demonym)
                    # First check our manual map for common ones
                    if mrz_nat in self.nationality_map:
                        mapped_nat = self.nationality_map[mrz_nat]
                    else:
                        # Fallback to pycountry name if not in map (better than code, though not demonym)
                        try:
                            country_obj = pycountry.countries.get(alpha_3=mrz_nat)
                            mapped_nat = country_obj.name if country_obj else mrz_nat
                        except:
                            mapped_nat = mrz_nat
                    
                    if not current_nat:
                        # Only use MRZ/Mapped nationality if visual is completely missing
                        extracted_fields["nationality"] = mapped_nat
                    elif len(current_nat) == 3 and current_nat in self.nationality_map:
                         # If visual is just a code (e.g. IND), map it to full name
                         extracted_fields["nationality"] = self.nationality_map[current_nat]
                    
                if mrz_data["date_of_birth"]:
                    extracted_fields["date_of_birth"] = mrz_data["date_of_birth"]
                if mrz_data["date_of_expiry"]:
                    extracted_fields["date_of_expiry"] = mrz_data["date_of_expiry"]
                if mrz_data["sex"]:
                    extracted_fields["sex"] = mrz_data["sex"]
                
                # Use MRZ names if available
                if mrz_data.get("surname"):
                    extracted_fields["surname"] = mrz_data["surname"]
                if mrz_data.get("given_names"):
                    extracted_fields["given_names"] = mrz_data["given_names"]
                    
                # Reconstruct full name from MRZ if possible
                if mrz_data.get("given_names") or mrz_data.get("surname"):
                    full_name = mrz_data.get("given_names", "")
                    if mrz_data.get("surname"):
                        full_name += f" {mrz_data['surname']}"
                    extracted_fields["full_name"] = full_name.strip()

            # Calculate extraction confidence
            confidence_score = self._calculate_confidence(extracted_fields, ocr_confidence, mrz_data["found"])
            
            # Validate extracted data for logical consistency
            validation_warnings = self._validate_extracted_data(extracted_fields, mrz_data)
            if validation_warnings:
                logger.warning(f"Data validation warnings: {validation_warnings}")

            # Build final result
            result = {
                "success": True,
                "document_type": "PASSPORT",
                "fields": extracted_fields,
                "mrz_data": mrz_data,
                "confidence_score": confidence_score,
                "extraction_method": "MRZ + Pattern matching" if mrz_data["found"] else "Pattern matching",
                "warnings": self._generate_warnings(extracted_fields, mrz_data)
            }

            return result

        except Exception as e:
            logger.error(f"Passport field extraction failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "document_type": "PASSPORT",
                "fields": {},
                "mrz_data": {"found": False},
                "confidence_score": 0.0,
                "extraction_method": "Failed",
                "warnings": [f"Extraction failed: {str(e)}"]
            }

    def _validate_extracted_data(self, fields: Dict[str, Any], mrz_data: Dict[str, Any]) -> List[str]:
        """
        Validate extracted passport data for logical consistency.
        
        Returns list of warning messages for any issues found.
        """
        warnings_list = []
        today = datetime.now()
        
        try:
            # 1. Validate Date of Birth
            if fields.get("date_of_birth"):
                try:
                    dob = datetime.strptime(fields["date_of_birth"], "%Y-%m-%d")
                    
                    # DOB should not be in future
                    if dob > today:
                        warnings_list.append("Date of birth is in the future")
                    
                    # DOB should be reasonable (not before 1900)
                    if dob.year < 1900:
                        warnings_list.append("Date of birth seems too old (before 1900)")
                        
                except ValueError as e:
                    warnings_list.append(f"Invalid date of birth format: {e}")
            
            # 2. Validate Date of Issue vs Date of Expiry
            issue_date = None
            expiry_date = None
            
            if fields.get("date_of_issue"):
                try:
                    issue_date = datetime.strptime(fields["date_of_issue"], "%Y-%m-%d")
                    
                    # Issue date should not be in future (more than 1 week)
                    if issue_date > today + timedelta(days=7):
                        warnings_list.append("Issue date is far in the future")
                except ValueError as e:
                    warnings_list.append(f"Invalid date of issue format: {e}")
            
            if fields.get("date_of_expiry"):
                try:
                    expiry_date = datetime.strptime(fields["date_of_expiry"], "%Y-%m-%d")
                    
                    # Expiry should not be in past
                    if expiry_date < today:
                        warnings_list.append("Passport appears to be expired")
                except ValueError as e:
                    warnings_list.append(f"Invalid date of expiry format: {e}")
            
            # 3. Check logical date ordering
            if issue_date and expiry_date:
                if expiry_date < issue_date:
                    warnings_list.append("Expiry date is before issue date - impossible!")
                
                # Passport validity should be reasonable (5-15 years typically)
                validity_years = (expiry_date - issue_date).days / 365.25
                if validity_years < 1:
                    warnings_list.append(f"Passport validity too short: {validity_years:.1f} years")
                elif validity_years > 20:
                    warnings_list.append(f"Passport validity too long: {validity_years:.1f} years")
            
            # 4. Validate DOB vs Issue date
            if fields.get("date_of_birth") and issue_date:
                try:
                    dob = datetime.strptime(fields["date_of_birth"], "%Y-%m-%d")
                    if issue_date < dob:
                        warnings_list.append("Issue date is before date of birth - impossible!")
                    
                    # Check reasonable age at passport issue (max 120 years)
                    age_at_issue = (issue_date - dob).days / 365.25
                    if age_at_issue > 120:
                        warnings_list.append(f"Age at issue seems unrealistic: {age_at_issue:.1f} years")
                except ValueError:
                    pass
            
            # 5. Validate Passport Number Format
            if fields.get("document_number"):
                doc_num = fields["document_number"]
                doc_num_clean = doc_num.replace(" ", "").replace("<", "")
                
                if len(doc_num_clean) < 6:
                    warnings_list.append(f"Passport number too short: {len(doc_num_clean)} characters")
                elif len(doc_num_clean) > 15:
                    warnings_list.append(f"Passport number too long: {len(doc_num_clean)} characters")
                
                if not re.match(r'^[A-Z0-9<]+$', doc_num_clean.upper()):
                    warnings_list.append("Passport number contains invalid characters")
            
            # 6. Validate Sex/Gender
            if fields.get("sex"):
                sex = fields["sex"].upper()
                if sex not in ["M", "F", "MALE", "FEMALE"]:
                    warnings_list.append(f"Invalid sex/gender value: {sex}")
            
        except Exception as e:
            logger.error(f"Error during data validation: {e}")
            warnings_list.append(f"Validation error: {str(e)}")
        
        return warnings_list

    def _calculate_confidence(self, fields: Dict[str, Any], ocr_confidence: float, mrz_found: bool) -> float:
        """Calculate overall confidence score for extraction"""
        base_confidence = ocr_confidence

        # Boost confidence if MRZ was found
        if mrz_found:
            base_confidence += 0.2

        # Calculate field completion score
        essential_fields = ["document_number", "full_name", "date_of_birth", "date_of_expiry"]
        completed_fields = sum(1 for field in essential_fields if fields.get(field))
        field_score = completed_fields / len(essential_fields) * 0.3

        total_confidence = min(1.0, base_confidence + field_score)
        return round(total_confidence, 4)

    def _generate_warnings(self, fields: Dict[str, Any], mrz_data: Dict[str, Any]) -> List[str]:
        """Generate warnings for potential issues"""
        warnings = []

        if not mrz_data["found"]:
            warnings.append("MRZ not found - extraction may be less accurate")

        essential_fields = ["document_number", "full_name", "date_of_birth", "date_of_expiry"]
        missing_fields = [field for field in essential_fields if not fields.get(field)]
        if missing_fields:
            warnings.append(f"Missing essential fields: {', '.join(missing_fields)}")

        # Check for future dates
        if fields.get("date_of_birth"):
            try:
                dob = datetime.strptime(fields["date_of_birth"], "%Y-%m-%d")
                if dob > datetime.now():
                    warnings.append("Date of birth appears to be in the future")
            except:
                warnings.append("Invalid date of birth format")

        if fields.get("date_of_expiry"):
            try:
                doe = datetime.strptime(fields["date_of_expiry"], "%Y-%m-%d")
                if doe < datetime.now():
                    warnings.append("Passport appears to be expired")
            except:
                warnings.append("Invalid date of expiry format")

        return warnings


# Convenience function
def extract_passport_data(ocr_text: str, ocr_confidence: float = 0.0) -> Dict[str, Any]:
    """
    Convenience function to extract passport data

    Args:
        ocr_text: OCR extracted text
        ocr_confidence: OCR confidence score

    Returns:
        Passport extraction results
    """
    parser = PassportParser()
    return parser.extract_passport_fields(ocr_text, ocr_confidence)


if __name__ == "__main__":
    # Test the passport parser
    test_text = """
    PASSPORT
    Document No: A12345678
    Name: John Doe
    Date of Birth: 15/01/1990
    Place of Birth: New York, USA
    Nationality: USA
    Date of Issue: 01/01/2020
    Date of Expiry: 01/01/2030
    Sex: M
    """

    parser = PassportParser()
    result = parser.extract_passport_fields(test_text, 0.95)

    print("Passport Extraction Result:")
    for key, value in result.items():
        print(f"{key}: {value}")
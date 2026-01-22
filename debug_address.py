import re

def parse_address(address_str, country_code="IND"):
    """
    Parse address string to extract City, State, Country
    """
    details = {
        "city": "",
        "state": "",
        "country": ""
    }
    
    # Map country code to name
    country_map = {
        "IND": "India",
        "USA": "United States",
        "GBR": "United Kingdom",
        "CAN": "Canada",
        "AUS": "Australia",
        "DEU": "Germany",
        "FRA": "France",
        # Add more as needed
    }
    
    details["country"] = country_map.get(country_code, "")
    
    if not address_str:
        return details
        
    # Clean up address
    address_str = address_str.replace('\n', ', ').strip()
    parts = [p.strip() for p in address_str.split(',') if p.strip()]
    
    # Heuristics for Indian addresses
    if country_code == "IND":
        # List of Indian states/UTs (simplified)
        states = [
            "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
            "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand",
            "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur",
            "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab",
            "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura",
            "Uttar Pradesh", "Uttarakhand", "West Bengal", "Delhi", "Chandigarh",
            "Jammu and Kashmir", "Ladakh", "Puducherry"
        ]
        
        # Try to find state
        found_state = ""
        for part in reversed(parts):
            # Check if part contains a state name
            for state in states:
                if state.upper() in part.upper():
                    found_state = state
                    details["state"] = state
                    break
            if found_state:
                break
                
        # Try to find city
        # Usually city is before state or before PIN
        # If we found state, look at the part before it
        if found_state:
            state_idx = -1
            for i, part in enumerate(parts):
                if found_state.upper() in part.upper():
                    state_idx = i
                    break
            
            if state_idx > 0:
                # The part before state is likely the city/district
                details["city"] = parts[state_idx - 1]
        else:
            # If no state found, maybe the last part is city if it's not PIN
            if parts:
                last_part = parts[-1]
                # Check if it's a PIN code
                if not re.search(r'\d{6}', last_part):
                     details["city"] = last_part
                elif len(parts) > 1:
                     details["city"] = parts[-2]

    return details

# Test cases
addresses = [
    ("H.No 123, Sector 45, Gurgaon, Haryana, 122003", "IND"),
    ("Flat 404, Building A, Mumbai, Maharashtra", "IND"),
    ("123 Main St, New York, NY 10001", "USA"),
    ("VPO Jalandhar, Punjab - 144001", "IND"),
    ("House 55, Street 2, Bangalore", "IND")
]

for addr, code in addresses:
    print(f"Input: {addr} ({code})")
    print(f"Output: {parse_address(addr, code)}")
    print("-" * 20)

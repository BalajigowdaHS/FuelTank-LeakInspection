# Extra Credit – Handwritten Inspection → JSON Record

## Goal
Convert a handwritten tank inspection form into a JSON record compatible with `tank_inspection_history.parquet`.

## Target JSON Schema
The LLM must output a single JSON object with these fields:

- inspection_event_id (string, required)
- tank_id (int, required)
- site_id (int, required)
- client_id (int, required)
- inspector_id (string, required)
- inspection_date (YYYY-MM-DD, required)
- air_temp_f (float, nullable)
- ground_temp_f (float, nullable)
- corrosion_severity_code (int, nullable)
- atg_test_result_code (int, nullable)
- secondary_containment_compromised (boolean, nullable)
- inventory_variance_gpd (float, nullable)
- leak_detection_functional (boolean, nullable)
- inspection_result_code (int, nullable)
- corrective_action_required (boolean, nullable)
- extraction_notes (array of strings)
- confidence (float 0–1)

---

## Prompt

System:
You are a careful data-entry assistant converting handwritten tank inspection notes into structured records.  
Never invent values. If a field is missing or illegible, output null and add an explanation in extraction_notes.

User:
You will be given OCR text extracted from a handwritten tank inspection form.  
Produce a single JSON object matching the schema above.

Rules:
1. Output only valid JSON.
2. Do not hallucinate.
3. Convert dates to YYYY-MM-DD (assume 20YY if two-digit year).
4. yes/true/checked → true; no/false/unchecked → false.
5. Remove units like F or gpd from numbers.
6. If enums are written as words (PASS/FAIL), keep numeric code null and note “enum mapping required”.

OCR TEXT:
<<<PASTE OCR TEXT HERE>>>

---

## Sample 1 (mock handwritten OCR)

Inspection ID: EVT-2025-08-13-0091  
Client 4 Site 210 Tank 771  
Inspector: INS-0a91  
Date: 08/13/25  
Air 92F Ground 78F  
Corrosion 3  
ATG 2  
Secondary containment: NO  
Variance -1.6 gpd  
Leak detection functional YES  
Result 2  
Corrective action required NO

Expected JSON:
{
  "inspection_event_id": "EVT-2025-08-13-0091",
  "tank_id": 771,
  "site_id": 210,
  "client_id": 4,
  "inspector_id": "INS-0a91",
  "inspection_date": "2025-08-13",
  "air_temp_f": 92,
  "ground_temp_f": 78,
  "corrosion_severity_code": 3,
  "atg_test_result_code": 2,
  "secondary_containment_compromised": false,
  "inventory_variance_gpd": -1.6,
  "leak_detection_functional": true,
  "inspection_result_code": 2,
  "corrective_action_required": false,
  "extraction_notes": [],
  "confidence": 0.93
}

---

## Sample 2 (missing and ambiguous fields)

Client 7 Site 88 Tank 1220  
Inspector INS-b17c  
Date 2025-06-02  
Ground 64F  
ATG PASS  
Containment YES  
Variance 3.2  
Result FAIL  
Corrective YES

Expected JSON:
{
  "inspection_event_id": null,
  "tank_id": 1220,
  "site_id": 88,
  "client_id": 7,
  "inspector_id": "INS-b17c",
  "inspection_date": "2025-06-02",
  "air_temp_f": null,
  "ground_temp_f": 64,
  "corrosion_severity_code": null,
  "atg_test_result_code": null,
  "secondary_containment_compromised": true,
  "inventory_variance_gpd": 3.2,
  "leak_detection_functional": null,
  "inspection_result_code": null,
  "corrective_action_required": true,
  "extraction_notes": [
    "inspection_event_id missing",
    "air temperature not readable",
    "enum values provided as words"
  ],
  "confidence": 0.70
}

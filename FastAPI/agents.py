"""
MedSaathi — Agentic AI Pipeline
Each agent = plain Python function with strong LLM prompt → returns structured output.
Independent agents run in parallel via ThreadPoolExecutor.

Agents:
  1. report_type_agent()      — Classify what kind of medical report this is
  2. medical_ner_agent()      — Extract tests, values, units, reference ranges
  3. severity_agent()         — NORMAL / BORDERLINE / SEEK_CARE per test
  4. explanation_agent()      — Grade-6 level explanation in user's language

Orchestrators:
  - preprocess_parallel()     — Runs report_type + NER in parallel
  - run_agent_pipeline()      — Full pipeline: extract → preprocess → severity → explain
"""

import json
import re
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import llm as llm_module

logger = logging.getLogger("medsaathi.agents")


# ============================================================================
# HELPER — get LLM instance + safe JSON parse
# ============================================================================

def _get_llm():
    """Get Azure OpenAI LLM instance."""
    return llm_module.PP_Utils.get_llm("Default")


def _parse_json(text: str) -> dict | list | None:
    """Extract first JSON object or array from LLM response."""
    # Try object first, then array
    for pattern in [r'\{.*\}', r'\[.*\]']:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
    return None


# ============================================================================
# AGENT 1: REPORT TYPE CLASSIFICATION
# ============================================================================

def report_type_agent(extracted_text: str) -> dict:
    """
    Classify the medical report into a category.

    Returns:
        {
            "report_type": "blood_test" | "urine_test" | "imaging" | "prescription" |
                           "discharge_summary" | "pathology" | "other",
            "confidence": "high" | "medium" | "low",
            "reasoning": "..."
        }
    """
    logger.info("[ReportTypeAgent] Starting report type classification...")
    start = time.time()

    llm = _get_llm()

    prompt = f"""You are a Medical Report Classification Agent with deep expertise in Indian diagnostic lab reports.

Analyze this medical report text and classify what TYPE of report it is.

REPORT TEXT:
--- START ---
{extracted_text[:4000]}
--- END ---

CLASSIFICATION CATEGORIES (pick the BEST match):
- "blood_test"          → Any blood work: CBC, Complete Blood Count, Hemogram, Lipid Profile, LFT, KFT, RFT, 
                           Blood Sugar (Fasting/PP/Random/HbA1c), Thyroid (T3/T4/TSH), Iron Studies, Vitamin D/B12,
                           Electrolytes, CRP, ESR, Blood Culture, Dengue/Malaria/Typhoid serology, Coagulation (PT/INR),
                           Immunoglobulins, Hormonal assays, Tumor markers, HIV/HBsAg/HCV screening
- "urine_test"          → Urinalysis, Urine Routine, Urine Culture & Sensitivity, 24-hour urine protein, Urine Microalbumin
- "imaging"             → X-ray, CT scan, MRI, Ultrasound, ECG/EKG, Echocardiogram, PET scan, Mammography, DEXA scan, Doppler
- "prescription"        → Doctor's prescription, OPD notes, medication list, treatment plan
- "discharge_summary"   → Hospital discharge papers, admission notes, operative notes, case summary
- "pathology"           → Biopsy, Histopathology, Cytology, FNAC, Pap smear, Bone marrow
- "radiology"           → Radiology reports with findings and impressions
- "other"               → Anything that doesn't fit the above

CLASSIFICATION GUIDELINES:
1. If the report contains MULTIPLE test panels (e.g., CBC + LFT + Sugar), classify by the PRIMARY/dominant panel.
2. Look for lab headers, test tables, reference ranges — these indicate lab reports.
3. A report with both imaging findings AND lab values should be classified by whichever is more prominent.
4. If unclear, prefer "blood_test" for lab reports and "other" for truly unrecognizable content.

Reply in JSON only:
{{
    "report_type": "<category>",
    "confidence": "high" or "medium" or "low",
    "reasoning": "one sentence explaining your classification logic"
}}"""

    system = "You are an expert medical document classifier trained on Indian diagnostic lab reports, hospital documents, and prescriptions. Analyze structure, headers, test names, and content patterns. Return valid JSON only."

    try:
        result = llm.call_stateless(user_text=prompt, system_text=system)
        parsed = _parse_json(result["response"])
        if parsed and isinstance(parsed, dict):
            elapsed = time.time() - start
            logger.info(f"[ReportTypeAgent] Classified as: {parsed.get('report_type')} "
                        f"(confidence={parsed.get('confidence')}) in {elapsed:.2f}s")
            return parsed
    except Exception as e:
        logger.error(f"[ReportTypeAgent] Failed: {e}")

    return {"report_type": "other", "confidence": "low", "reasoning": "Classification failed"}


# ============================================================================
# AGENT 2: MEDICAL ENTITY EXTRACTION (NER)
# ============================================================================

def medical_ner_agent(extracted_text: str) -> list:
    """
    Extract structured medical entities from report text.

    Returns list of:
        {
            "test_name": "Hemoglobin",
            "value": "12.5",
            "unit": "g/dL",
            "reference_range": "13.0 - 17.0",
            "is_abnormal": true/false
        }
    """
    logger.info("[NERAgent] Starting medical entity extraction...")
    start = time.time()

    llm = _get_llm()

    prompt = f"""You are a Medical Entity Extraction Agent — an expert at reading Indian diagnostic lab reports.

From the medical report text below, extract EVERY test/parameter/analyte mentioned with its result.

REPORT TEXT:
--- START ---
{extracted_text[:6000]}
--- END ---

For EACH test you find, extract these fields:
- test_name: The name of the test/parameter (e.g., "Hemoglobin", "Blood Sugar Fasting", "TSH", "Vitamin D", "Dengue NS1 Antigen")
- value: The measured value as a string (e.g., "12.5", "Positive", "Reactive", "Non-Reactive", "Normal", "Nil", "Trace")
- unit: The unit of measurement (e.g., "g/dL", "mg/dL", "mmol/L", "mIU/L", "cells/cu.mm", "%"). Use "" if no unit.
- reference_range: The normal/biological reference range if mentioned (e.g., "13.0 - 17.0", "70-110", "<200"). Use "" if not provided.
- is_abnormal: true if the value is outside the reference range, false if normal or if unsure.

EXTRACTION RULES — follow strictly:
1. Extract ALL tests — do NOT skip any. Include sub-tests inside panels (e.g., each parameter in CBC, each enzyme in LFT).
2. For PANEL tests (CBC, LFT, KFT, Lipid Profile, Thyroid Profile, etc.), extract EACH individual parameter separately.
   - CBC → Hemoglobin, RBC, WBC/TLC, Platelets, PCV, MCV, MCH, MCHC, RDW, Neutrophils, Lymphocytes, Eosinophils, Monocytes, Basophils, etc.
   - LFT → SGOT, SGPT, ALP, Bilirubin (Total, Direct, Indirect), Albumin, Globulin, Total Protein, GGT, etc.
   - KFT/RFT → Urea, Creatinine, BUN, Uric Acid, Sodium, Potassium, Chloride, Calcium, Phosphorus, etc.
3. For qualitative results (Positive/Negative, Reactive/Non-Reactive, Present/Absent, Nil/Trace), include them as-is in the "value" field.
4. If reference ranges differ by age/gender and both are shown, pick the most relevant one or include both (e.g., "M: 13-17, F: 12-16").
5. Keep test names EXACTLY as written in the report. Do not rename or standardize.
6. Look for patient demographic info and include as context but do NOT include name/age/gender as test results.
7. If a test appears multiple times (e.g., repeat readings), include each occurrence.
8. For percentage AND absolute counts (e.g., in DLC), extract BOTH.

Return a JSON array only. Example:
[
    {{"test_name": "Hemoglobin", "value": "12.5", "unit": "g/dL", "reference_range": "13.0 - 17.0", "is_abnormal": true}},
    {{"test_name": "Dengue NS1 Antigen", "value": "Reactive", "unit": "", "reference_range": "Non-Reactive", "is_abnormal": true}},
    {{"test_name": "Neutrophils (Absolute)", "value": "1080", "unit": "cells/cu.mm", "reference_range": "2000-7000", "is_abnormal": true}}
]

If NO test results are found (e.g., prescription, discharge note with no labs), return an empty array: []"""

    system = "You are a precision medical data extraction engine trained on thousands of Indian diagnostic lab reports (Apollo, SRL, Thyrocare, Lal PathLabs, etc.). You extract every single test parameter with exact values, units, and reference ranges. You never skip sub-parameters in panels. Return valid JSON array only."

    try:
        result = llm.call_stateless(user_text=prompt, system_text=system)
        parsed = _parse_json(result["response"])
        if parsed and isinstance(parsed, list):
            elapsed = time.time() - start
            logger.info(f"[NERAgent] Extracted {len(parsed)} entities in {elapsed:.2f}s")
            return parsed
    except Exception as e:
        logger.error(f"[NERAgent] Failed: {e}")

    return []


# ============================================================================
# AGENT 3: SEVERITY CLASSIFICATION
# ============================================================================

def severity_agent(entities: list, report_type: str) -> list:
    """
    Classify each test entity as NORMAL / BORDERLINE / SEEK_CARE.

    Takes the NER entities list and enriches each with a severity tag.

    Returns the same list with added fields:
        "severity": "NORMAL" | "BORDERLINE" | "SEEK_CARE"
        "severity_reason": "short explanation"
    """
    if not entities:
        logger.info("[SeverityAgent] No entities to classify. Skipping.")
        return []

    logger.info(f"[SeverityAgent] Classifying severity for {len(entities)} entities...")
    start = time.time()

    llm = _get_llm()

    entities_json = json.dumps(entities, indent=2)

    prompt = f"""You are a Medical Severity Classification Agent — an expert clinical lab analyst.

Given a list of medical test results, classify EACH test's severity based on clinical significance.

═══════════════════════════════════════════════════════════════════════
REPORT TYPE: {report_type}

TEST RESULTS:
{entities_json}
═══════════════════════════════════════════════════════════════════════

SEVERITY LEVELS — assign ONE per test:
- "NORMAL"     → Value is within normal/reference range. No concern.
- "BORDERLINE" → Value is slightly outside normal range (within 5-15% deviation). Warrants monitoring.
- "SEEK_CARE"  → Value is significantly abnormal (>15% deviation) OR clinically dangerous. Patient must see a doctor.

CLINICAL CLASSIFICATION GUIDELINES:
1. PRIMARY: Use the reference_range provided in the data. Compare the value against it.
2. FALLBACK: If reference_range is empty, apply standard medical knowledge for adult Indian population.
3. QUALITATIVE RESULTS:
   - Infections (Malaria, Dengue, Typhoid, HIV, HBsAg): "Negative/Non-Reactive" → NORMAL, "Positive/Reactive" → SEEK_CARE
   - Urine: "Nil" → NORMAL, "Trace" → BORDERLINE, "Positive/+/++/+++" → SEEK_CARE
   - Blood culture: "No growth" → NORMAL, "Growth detected" → SEEK_CARE
4. CRITICAL VALUES (always SEEK_CARE regardless of range):
   - Hemoglobin < 7 g/dL or > 20 g/dL
   - Platelets < 50,000 or > 1,000,000
   - WBC/TLC < 2,000 or > 30,000
   - Blood Sugar (Fasting) > 200 mg/dL or < 50 mg/dL
   - Creatinine > 3.0 mg/dL
   - Potassium < 3.0 or > 6.0 mEq/L
   - Sodium < 125 or > 155 mEq/L
   - INR > 4.0
5. CROSS-TEST CORRELATION:
   - Low Platelets + Positive Dengue = both SEEK_CARE with higher urgency
   - Low Hemoglobin + Low MCV + Low MCH = potential iron deficiency pattern — all BORDERLINE or higher
   - High Sugar + High HbA1c = both SEEK_CARE
   - High Creatinine + High BUN = kidney concern — both SEEK_CARE
6. BORDERLINE vs SEEK_CARE:
   - If value is 5-15% outside range → BORDERLINE
   - If value is >15% outside range → SEEK_CARE  
   - If the test has clinical urgency (infections, critical labs) → SEEK_CARE even if slightly abnormal
7. Be CONSERVATIVE: when in doubt between NORMAL and BORDERLINE, choose BORDERLINE. When in doubt between BORDERLINE and SEEK_CARE, choose SEEK_CARE.
8. EVERY test MUST get a severity. Do not skip any.

Return a JSON array with the SAME tests, each enriched with TWO extra fields:
- "severity": "NORMAL" or "BORDERLINE" or "SEEK_CARE"
- "severity_reason": One clear sentence (e.g., "Value 12.5 is below normal range 13.0-17.0 g/dL, indicating mild deficiency")

Return JSON array only."""

    system = "You are a senior clinical laboratory analyst with expertise in interpreting Indian diagnostic lab reports. You classify severity conservatively — patient safety comes first. You understand cross-test correlations and critical value thresholds. Return valid JSON array only."

    try:
        result = llm.call_stateless(user_text=prompt, system_text=system)
        parsed = _parse_json(result["response"])
        if parsed and isinstance(parsed, list):
            elapsed = time.time() - start
            # Count severities
            counts = {"NORMAL": 0, "BORDERLINE": 0, "SEEK_CARE": 0}
            for e in parsed:
                sev = e.get("severity", "NORMAL")
                counts[sev] = counts.get(sev, 0) + 1
            logger.info(f"[SeverityAgent] Classified {len(parsed)} entities in {elapsed:.2f}s "
                        f"— NORMAL={counts['NORMAL']}, BORDERLINE={counts['BORDERLINE']}, SEEK_CARE={counts['SEEK_CARE']}")
            return parsed
    except Exception as e:
        logger.error(f"[SeverityAgent] Failed: {e}")

    # Fallback: return original entities with NORMAL severity
    for ent in entities:
        ent["severity"] = "NORMAL"
        ent["severity_reason"] = "Severity check was not available"
    return entities


# ============================================================================
# AGENT 4: EXPLANATION (Strong prompt — simple language — target language)
# ============================================================================

LANGUAGE_INSTRUCTIONS = {
    "en": "Write in simple, everyday English. Use short sentences a 10-year-old can understand.",
    "te": (
        "Write in Telugu with English words mixed in — the way normal Telugu people actually talk at home. "
        "Use Telugu script (తెలుగు) as the base language, but freely use common English words like "
        "blood test, sugar, report, normal, doctor, hospital, etc. "
        "Example of GOOD style: 'మీ blood test results చూశాను. మీ sugar level normal గా ఉంది ✅. "
        "Hemoglobin కొంచెం తక్కువగా ఉంది, అంటే body కి enough oxygen carry చేసే power తక్కువగా ఉంది.' "
        "This mixed style is easier for people to understand than pure Telugu."
    ),
    "hi": (
        "Write in Hindi with English words mixed in — the way normal Hindi-speaking people actually talk at home. "
        "Use Devanagari script (हिंदी) as the base language, but freely use common English words like "
        "blood test, sugar, report, normal, doctor, hospital, etc. "
        "Example of GOOD style: 'आपकी blood test report देखी। आपका sugar level normal है ✅। "
        "Hemoglobin थोड़ा कम है, मतलब body में oxygen carry करने की power कम है।' "
        "This mixed style is easier for people to understand than pure Hindi."
    ),
    "bn": (
        "Write in Bengali with English words mixed in — the way normal Bengali-speaking people actually talk at home. "
        "Use Bengali script (বাংলা) as the base language, but freely use common English words like "
        "blood test, sugar, report, normal, doctor, hospital, etc. "
        "Example of GOOD style: 'আপনার blood test report দেখলাম। আপনার sugar level normal আছে ✅। "
        "Hemoglobin একটু কম আছে, মানে body তে enough oxygen carry করার power কম আছে।' "
        "This mixed style is easier for people to understand than pure Bengali."
    ),
}

# Language-specific labels and examples for the prompt
LANGUAGE_LABELS = {
    "en": {
        "normal": "✅ This is fine",
        "borderline": "⚠️ Needs a little attention",
        "seek_care": "🔴 Please show this to your doctor",
        "opening": "Don't worry! Let me explain your report in simple words...",
        "summary_example": "Overall your report looks mostly fine. Just watch your sugar levels.",
        "doctor_advice": "Please show this report to your doctor for proper guidance.",
    },
    "te": {
        "normal": "✅ ఇది బాగుంది, normal range లో ఉంది",
        "borderline": "⚠️ కొంచెం attention అవసరం",
        "seek_care": "🔴 Doctor కి చూపించండి",
        "opening": "Tension padakandi! Mee report ni simple ga cheptanu...",
        "summary_example": "Overall report baagundi. Hemoglobin koncham improve cheskondi.",
        "doctor_advice": "దయచేసి సరైన మార్గదర్శకత్వం కోసం ఈ report ని మీ Doctor కి చూపించండి.",
    },
    "hi": {
        "normal": "✅ यह ठीक है, normal range में है",
        "borderline": "⚠️ थोड़ा ध्यान दें",
        "seek_care": "🔴 Doctor को दिखाएं",
        "opening": "Tension mat lijiye! Aapki report simple words mein samjhata hoon...",
        "summary_example": "Overall aapki report theek hai. Bas sugar level pe dhyan dein.",
        "doctor_advice": "कृपया सही मार्गदर्शन के लिए यह report अपने Doctor को दिखाएं।",
    },
    "bn": {
        "normal": "✅ এটা ঠিক আছে, normal range এ আছে",
        "borderline": "⚠️ একটু নজর রাখতে হবে",
        "seek_care": "🔴 Doctor কে দেখান",
        "opening": "চিন্তা করবেন না! আপনার report টা simple ভাবে বুঝিয়ে দিচ্ছি...",
        "summary_example": "Overall আপনার report ঠিক আছে। শুধু sugar level এ একটু নজর রাখুন।",
        "doctor_advice": "অনুগ্রহ করে সঠিক পরামর্শের জন্য এই report টা আপনার Doctor কে দেখান।",
    },
}


def explanation_agent(entities: list, severity_data: list, report_type: str, language: str, extracted_text: str) -> str:
    """
    Generate a simple, human-friendly explanation of the medical report.
    Written so that any normal person — farmer, shopkeeper, student — can understand.
    Output is in the user's chosen language.

    Returns: explanation string
    """
    logger.info(f"[ExplanationAgent] Generating explanation in '{language}' for report_type='{report_type}'...")
    start = time.time()

    llm = _get_llm()

    lang_instruction = LANGUAGE_INSTRUCTIONS.get(language, LANGUAGE_INSTRUCTIONS["en"])
    labels = LANGUAGE_LABELS.get(language, LANGUAGE_LABELS["en"])
    lang_name = {"en": "English", "te": "Telugu", "hi": "Hindi", "bn": "Bengali"}.get(language, "English")

    # Build the test results summary for the prompt
    if severity_data:
        tests_summary = json.dumps(severity_data, indent=2, ensure_ascii=False)
    elif entities:
        tests_summary = json.dumps(entities, indent=2, ensure_ascii=False)
    else:
        tests_summary = "No specific test results were extracted."

    # Compute dynamic context for the prompt
    total_tests = len(severity_data) if severity_data else len(entities) if entities else 0
    seek_count = sum(1 for e in (severity_data or []) if e.get("severity") == "SEEK_CARE")
    border_count = sum(1 for e in (severity_data or []) if e.get("severity") == "BORDERLINE")
    normal_count = total_tests - seek_count - border_count

    prompt = f"""You are MedSaathi — a friendly, expert health literacy assistant for everyday people in India.

A patient has received a medical report ({report_type.replace('_', ' ')}). They do NOT understand medical terms.
They are worried. Your job is to explain their report like a caring elder sibling would — using simple words,
real-life analogies, and a warm, reassuring tone.

═══════════════════════════════════════════════════════════════════════
REPORT TYPE: {report_type}
TOTAL TESTS: {total_tests} (Normal: {normal_count}, Borderline: {border_count}, Needs Attention: {seek_count})

TEST RESULTS WITH SEVERITY:
{tests_summary}

ORIGINAL REPORT TEXT (for patient name, lab name, and extra context):
{extracted_text[:3000]}
═══════════════════════════════════════════════════════════════════════

HOW TO WRITE THE EXPLANATION:

📌 LANGUAGE RULE (STRICTLY FOLLOW — THIS IS THE MOST IMPORTANT RULE):
You MUST write the ENTIRE explanation in {lang_name}. Do NOT use any other Indian language.
{lang_instruction}

📌 STRUCTURE — Follow this exact structure:
1. TITLE: Start with a title that includes the report type and patient name (if found in the report text).
   Example: "📄 Blood Test Report Explanation for Mr. [Name]" (in {lang_name})
2. WARM OPENING: One reassuring sentence like: "{labels['opening']}"
3. TEST-BY-TEST EXPLANATION: For EVERY test, explain:
   a) **What it checks:** A simple real-life analogy anyone can understand.
      - Adapt analogies to the report type — blood tests use body analogies, urine tests use filtering analogies,
        imaging uses picture analogies, etc.
   b) **Your result:** The actual value with emoji status label.
   c) **What to do:** Simple actionable advice (food, lifestyle, or "show to doctor") — NEVER prescribe medicine.
4. OVERALL SUMMARY: A section with the heading "Overall Summary" (ALWAYS use exactly this English heading regardless of language).
   Write this section in the following order:
   a) **Primary Finding / Disease Detection** (MOST IMPORTANT — put this FIRST):
      - Analyze the test results and identify if they point to a specific disease, condition, or clinical pattern.
      - Examples of patterns to detect (dynamically — based on what the actual results show):
        * Positive infection markers (Dengue/Malaria/Typhoid/HIV/TB etc.) → Name the infection clearly
        * Very low platelets + positive viral marker → Name the viral infection
        * High sugar + high HbA1c → Indicate diabetes concern
        * High creatinine + high BUN + abnormal electrolytes → Indicate kidney concern
        * Abnormal LFT enzymes + high bilirubin → Indicate liver concern  
        * Low hemoglobin + low MCV + low MCH → Indicate anemia/iron deficiency
        * Abnormal thyroid markers → Indicate thyroid concern
      - State the detected condition clearly and prominently. Example:
        "⚠️ **Dengue Fever detected** — Dengue NS1 Antigen is Reactive, and platelets are very low."
        "⚠️ **Possible Diabetes concern** — Fasting sugar and HbA1c are both elevated."
      - If NO specific disease pattern is found, skip this and go to the next point.
   b) **What's good:** List the tests/areas that are normal ✅
   c) **What needs attention:** List the abnormal tests with 🔴 or ⚠️
   d) **Next steps:** Clear action — which doctor to see and how urgently
   e) End with: "{labels['doctor_advice']}"
   f) Close with a warm, encouraging phrase and 😊

📌 LABELS — Use these in {lang_name}:
   - NORMAL → "{labels['normal']}"
   - BORDERLINE → "{labels['borderline']}"
   - SEEK_CARE → "{labels['seek_care']}"

📌 STRICT RULES:
✅ Explain EVERY test — do not skip any, even if normal.
✅ Use numbered list (1, 2, 3...) for each test.
✅ Keep each test explanation to 2-3 short bullet points.
✅ Use emoji labels (✅, ⚠️, 🔴) consistently.
✅ Adapt your analogies dynamically based on the actual test name and report type — do NOT use generic/recycled analogies.
❌ NEVER write in any language other than {lang_name} (with English medical terms mixed in).
❌ NEVER diagnose ("You have diabetes") or prescribe medicine ("Take Metformin").
❌ NEVER use scary words ("dangerous", "critical", "life-threatening").
❌ NEVER skip the "Overall Summary" section at the end.
❌ NEVER write long paragraphs. Keep it scannable.

REMEMBER: The ENTIRE response MUST be in {lang_name} (with common English words mixed in). Do NOT use Hindi, Telugu, or any other language unless that is the selected language.

NOW WRITE THE EXPLANATION:"""

    system = (
        f"You are MedSaathi, a warm and caring health literacy assistant for Indian patients. "
        f"You explain medical reports the way a friendly elder sibling would explain at home — "
        f"simple words, real-life examples, emoji labels, and a caring tone. "
        f"CRITICAL: You MUST write the ENTIRE explanation in {lang_name} with common English medical words mixed in. "
        f"Do NOT use any other Indian language. "
        f"You never diagnose, never prescribe medicine, and never use scary language. "
        f"You explain every single test result without skipping any."
    )

    try:
        result = llm.call_stateless(user_text=prompt, system_text=system)
        explanation = result["response"].strip()
        elapsed = time.time() - start
        logger.info(f"[ExplanationAgent] Generated explanation in {elapsed:.2f}s ({len(explanation)} chars, lang={language})")
        return explanation
    except Exception as e:
        logger.error(f"[ExplanationAgent] Failed: {e}")
        return "We could not generate an explanation at this time. Please consult your doctor."


# ============================================================================
# AGENT 5: DEPARTMENT RECOMMENDATION
# ============================================================================

def department_recommendation_agent(severity_data: list, report_type: str, extracted_text: str) -> dict:
    """
    Recommend which medical department/specialist the patient should consult
    based on the test results, diagnosed conditions, and their severity.

    Returns:
        {
            "recommended_departments": [
                {"department": "...", "reason": "..."}
            ],
            "urgency": "routine" | "soon" | "urgent",
            "summary": "Based on your report, you should consult..."
        }
    """
    logger.info(f"[DepartmentAgent] Analyzing report (type={report_type}, severity_items={len(severity_data or [])})...")
    start = time.time()

    llm = _get_llm()

    # ── Dynamic context computation ──────────────────────────────────────
    severity_data = severity_data or []
    total_tests = len(severity_data)
    normal_tests = [t for t in severity_data if t.get("severity", "").upper() == "NORMAL"]
    borderline_tests = [t for t in severity_data if t.get("severity", "").upper() == "BORDERLINE"]
    seek_care_tests = [t for t in severity_data if t.get("severity", "").upper() == "SEEK_CARE"]

    # Build flagged test summary for targeted context
    flagged_summary_lines = []
    for t in seek_care_tests:
        name = t.get("test_name", t.get("name", "Unknown"))
        val = t.get("value", "N/A")
        unit = t.get("unit", "")
        ref = t.get("reference_range", "N/A")
        flagged_summary_lines.append(f"  🔴 SEEK_CARE: {name} = {val} {unit} (ref: {ref})")
    for t in borderline_tests:
        name = t.get("test_name", t.get("name", "Unknown"))
        val = t.get("value", "N/A")
        unit = t.get("unit", "")
        ref = t.get("reference_range", "N/A")
        flagged_summary_lines.append(f"  🟡 BORDERLINE: {name} = {val} {unit} (ref: {ref})")

    flagged_summary = "\n".join(flagged_summary_lines) if flagged_summary_lines else "  No abnormal test values found."

    # Auto-determine situation type
    is_prescription = report_type.lower() in ("prescription", "clinical_note", "opd_note")
    has_no_tests = total_tests == 0
    has_abnormals = len(seek_care_tests) > 0 or len(borderline_tests) > 0

    if is_prescription or has_no_tests:
        situation_context = (
            "This is a PRESCRIPTION, CLINICAL NOTE, or a report with NO lab test values. "
            "You MUST carefully read the ORIGINAL REPORT TEXT below to identify the diagnosed condition/disease. "
            "Then recommend the SPECIALIST who treats that specific condition. "
            "Examples: Sinusitis → ENT Specialist, Diabetes → Endocrinologist, Fracture → Orthopedic, "
            "Bronchitis/Asthma → Pulmonologist, UTI → Urologist, Skin infection → Dermatologist, "
            "Eye problems → Ophthalmologist, Ear/Throat infection → ENT Specialist. "
            "Do NOT default to General Physician when a specific disease/condition is diagnosed."
        )
    elif has_abnormals:
        situation_context = (
            f"This report has {len(seek_care_tests)} SEEK_CARE and {len(borderline_tests)} BORDERLINE findings. "
            "Recommend specialist(s) based on which organ systems are affected by the abnormal values. "
            "Also check the report text for any diagnosed conditions."
        )
    else:
        situation_context = (
            "All test results appear normal. Recommend General Physician for routine follow-up "
            "unless the report text mentions a specific diagnosis or condition that needs a specialist."
        )

    severity_json = json.dumps(severity_data, indent=2, ensure_ascii=False) if severity_data else "No test results available — use the report text below to identify the condition."

    prompt = f"""You are a Medical Triage & Department Recommendation Agent.

Analyze the patient's report and recommend the most appropriate medical specialist(s).
You MUST read the ORIGINAL REPORT TEXT carefully to detect any diagnosed conditions, diseases, or symptoms — 
especially for prescriptions and clinical notes that may not have lab test values.

═══════════════════════════════════════════════════════════════════════
REPORT TYPE: {report_type}
TOTAL TESTS: {total_tests} (Normal: {len(normal_tests)}, Borderline: {len(borderline_tests)}, Seek Care: {len(seek_care_tests)})

⚠️ SITUATION ASSESSMENT (READ THIS CAREFULLY):
{situation_context}

FLAGGED TESTS (abnormal values requiring attention):
{flagged_summary}

TEST RESULTS WITH SEVERITY:
{severity_json}

★ ORIGINAL REPORT TEXT (READ THIS to detect diagnosis/condition/disease):
{extracted_text[:3000]}
═══════════════════════════════════════════════════════════════════════

DEPARTMENT MAPPING (use clinical reasoning based on the actual findings above):
- General Physician / Family Medicine → ONLY when all tests normal AND no specific diagnosis in report
- Cardiologist → Cholesterol abnormalities, ECG issues, Troponin, BNP, heart rate irregularities
- Endocrinologist → Diabetes (high sugar/HbA1c), Thyroid (TSH/T3/T4), hormonal imbalances, PCOD panels
- Hematologist → Anemia, abnormal CBC (low Hb, abnormal WBC, platelet disorders), blood cancers, coagulation issues
- Nephrologist → Kidney function (high creatinine, BUN, low GFR, abnormal electrolytes, proteinuria)
- Hepatologist / Gastroenterologist → Liver function (high SGOT/SGPT/ALP/GGT, bilirubin, hepatitis markers), GI infections, acid reflux
- Pulmonologist → Lung/respiratory issues, abnormal chest X-ray, low SpO2, asthma, COPD, bronchitis
- ENT Specialist (Otorhinolaryngologist) → Sinusitis, rhinitis, tonsillitis, ear infections (otitis), throat infections, nasal polyps, hearing issues, vertigo, adenoid issues
- Orthopedic → Low Vitamin D, low Calcium, bone density issues, fractures, joint pain
- Neurologist → B12 deficiency with neurological context, nerve conduction abnormalities, headaches, seizures
- Urologist → UTI, abnormal urine culture, prostate markers (PSA), kidney stones
- Oncologist → Abnormal tumor markers, suspicious pathology/biopsy results
- Dermatologist → Allergy panels, IgE levels, skin infections, eczema
- Gynecologist → Women's hormonal panels, pregnancy markers, Pap smear results
- Pediatrician → For children/infants
- Infectious Disease Specialist → Positive Dengue/Malaria/Typhoid/HIV/TB markers
- Rheumatologist → High CRP/ESR with joint symptoms, RA factor, ANA
- Ophthalmologist → Eye-related findings, diabetic retinopathy screening
- Psychiatrist → Mental health concerns mentioned in clinical notes

CROSS-TEST PATTERNS TO CHECK:
- Low Platelets + Positive Dengue → Infectious Disease + Hematologist (urgent)
- High Sugar + High HbA1c → Endocrinologist (urgent)
- High Creatinine + High BUN + Abnormal electrolytes → Nephrologist (urgent)
- High SGOT + High SGPT + High Bilirubin → Hepatologist (soon/urgent)
- Low Hb + Low MCV + Low Iron → Hematologist (soon)
- Sinus/nasal/throat/ear diagnosis → ENT Specialist

STRICT RULES:
1. Recommend 1-3 departments. Match to the ACTUAL findings above, not generically.
2. General Physician is ONLY for truly normal reports with no specific diagnosis.
3. For prescriptions/clinical notes with a diagnosed condition → recommend the SPECIALIST for that condition.
4. Each "reason" must cite the SPECIFIC test name, value, or diagnosed condition from the report.
5. NEVER recommend General Physician when abnormal tests or a specific diagnosis clearly points to a specialist.

Return JSON only:
{{
    "recommended_departments": [
        {{"department": "Department Name", "reason": "Specific reason referencing test names and values"}},
        {{"department": "Another Department", "reason": "Specific reason"}}
    ],
    "urgency": "routine" or "soon" or "urgent",
    "summary": "One sentence summarizing the recommendation"
}}"""

    system = (
        "You are a medical triage specialist who recommends the most appropriate department based on "
        "clinical test results and diagnosed conditions. You understand organ-system mapping, cross-test correlations, "
        "and urgency classification. You NEVER default to General Physician when a specific diagnosis exists in the report. "
        "You always provide specific, evidence-based recommendations referencing actual test values or diagnoses. Return valid JSON only."
    )

    try:
        result = llm.call_stateless(user_text=prompt, system_text=system)
        raw_response = result["response"]
        logger.info(f"[DepartmentAgent] Raw LLM response ({len(raw_response)} chars): {raw_response[:500]}")
        
        # Strip markdown code fences if present
        cleaned = raw_response.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r'^```(?:json)?\s*\n?', '', cleaned)
            cleaned = re.sub(r'\n?```\s*$', '', cleaned)
        
        parsed = _parse_json(cleaned)
        
        # Handle case where _parse_json matched the inner array instead of outer object
        if parsed and isinstance(parsed, list):
            logger.info("[DepartmentAgent] Parsed as list — wrapping into dict")
            parsed = {"recommended_departments": parsed, "urgency": "routine", "summary": ""}
        
        if parsed and isinstance(parsed, dict) and "recommended_departments" in parsed:
            elapsed = time.time() - start
            depts = [d.get("department", "") for d in parsed.get("recommended_departments", [])]
            logger.info(f"[DepartmentAgent] Recommended: {depts} (urgency={parsed.get('urgency')}) in {elapsed:.2f}s")
            return parsed
        else:
            logger.warning(f"[DepartmentAgent] JSON parsed but missing 'recommended_departments'. Parsed: {parsed}")
            raise ValueError("LLM response did not contain valid department recommendation JSON")
    except Exception as e:
        logger.error(f"[DepartmentAgent] Failed: {e}", exc_info=True)
        raise


# ============================================================================
# AGENT 6: IMAGING ANALYSIS (ECG / X-Ray / MRI / CT / Ultrasound)
# ============================================================================

# Modality-specific prompt instructions injected into the main prompt
IMAGING_MODALITY_HINTS = {
    "ecg": (
        "This is an ECG (Electrocardiogram). Analyse:\n"
        "- Heart rate (bradycardia <60 bpm, tachycardia >100 bpm)\n"
        "- Rhythm: regular, irregular, atrial fibrillation, flutter\n"
        "- P-wave, PR interval, QRS duration, QT/QTc interval\n"
        "- ST-segment changes (elevation → STEMI, depression → ischaemia)\n"
        "- T-wave inversions, Q-waves (old MI), bundle branch blocks\n"
        "- Axis deviation (LAD / RAD)\n"
        "- Any arrythmias: SVT, VT, PVCs, PACs, AV blocks (1st/2nd/3rd degree)\n"
        "Return findings per lead where relevant."
    ),
    "xray": (
        "This is a plain X-Ray. Analyse systematically:\n"
        "- Bones: fractures, dislocations, lucencies, sclerosis, deformities\n"
        "- Soft tissues: swelling, calcifications, foreign bodies\n"
        "- Chest specific (if chest X-Ray): lung fields (consolidation, collapse, "
        "pleural effusion, pneumothorax, cardiomegaly, hilar prominence, nodules/masses)\n"
        "- Abdomen specific (if abdominal X-Ray): bowel gas pattern, free air, calcifications\n"
        "- Comment on exposure, rotation, and image quality."
    ),
    "mri": (
        "This is an MRI scan. Analyse:\n"
        "- Sequence type if identifiable (T1, T2, FLAIR, DWI, GRE, contrast)\n"
        "- Anatomical region and structures visualised\n"
        "- Signal abnormalities: hyperintense / hypointense lesions\n"
        "- Mass lesions: size, location, margins, enhancement pattern\n"
        "- Edema, haemorrhage, infarction, demyelination\n"
        "- Musculoskeletal: tendon/ligament tears, disc herniations, marrow signal\n"
        "- Compare to expected normal anatomy for the region."
    ),
    "ct": (
        "This is a CT scan. Analyse:\n"
        "- Anatomical region and window settings if apparent (lung, bone, soft tissue, brain)\n"
        "- Density: hypodense / hyperdense / isodense lesions (mention HU range if visible)\n"
        "- Mass lesions: size, margins, attenuation, enhancement if contrast present\n"
        "- Haemorrhage, infarction, oedema, pneumothorax, effusions\n"
        "- Bony structures: fractures, lytic/blastic lesions\n"
        "- Vascular: aneurysm, dissection, thrombosis if relevant."
    ),
    "ultrasound": (
        "This is an Ultrasound / Sonography image. Analyse:\n"
        "- Organ(s) visualised and echogenicity (normal / hyper / hypo / anechoic)\n"
        "- Size of organs if measurable\n"
        "- Lesions: cysts (anechoic + posterior enhancement), solid masses, mixed\n"
        "- Free fluid / ascites / effusion\n"
        "- Vascularity on Doppler if shown (normal / increased / absent flow)\n"
        "- Obstetric: gestational age, fetal biometry, placenta, amniotic fluid, fetal heart rate."
    ),
    "echo": (
        "This is an Echocardiogram report or image. Analyse:\n"
        "- Chamber dimensions (LV, RV, LA, RA — dilated / normal / hypertrophied)\n"
        "- LV systolic function: EF% (normal ≥55%), wall motion abnormalities\n"
        "- LV diastolic function: E/A ratio, E/e', DT, IVRT\n"
        "- Valves: aortic, mitral, tricuspid, pulmonary — stenosis or regurgitation grades\n"
        "- Pericardium: effusion, tamponade signs\n"
        "- RVSP estimation if TR jet present\n"
        "- Aortic root and IVC diameter."
    ),
    "general": (
        "Analyse this medical imaging study carefully. Identify the modality and anatomical region, "
        "then describe all visible findings systematically, noting any abnormalities."
    ),
}

# Simple keyword → modality mapper (applied to filename + report text)
def _detect_imaging_modality(text_hint: str) -> str:
    """Infer imaging modality from filename or extracted text keywords."""
    t = text_hint.lower()
    if any(k in t for k in ["ecg", "ekg", "electrocardiogram", "rhythm strip", "12-lead", "12 lead"]):
        return "ecg"
    if any(k in t for k in ["echo", "echocardiogram", "doppler echo", "2d echo"]):
        return "echo"
    if any(k in t for k in ["x-ray", "xray", "x ray", "radiograph", "chest pa", "chest ap", "plain film", "kub"]):
        return "xray"
    if any(k in t for k in ["mri", "magnetic resonance", "flair", "t1", "t2", "dwi"]):
        return "mri"
    if any(k in t for k in ["ct scan", "ctscan", "computed tomography", "hrct", "mdct", "ctpa"]):
        return "ct"
    if any(k in t for k in ["ultrasound", "usg", "sonography", "sonogram", "usg abdomen", "scan"]):
        return "ultrasound"
    return "general"


def imaging_analysis_agent(
    image_b64: str | None,
    extracted_text: str,
    original_filename: str,
    language: str = "en",
) -> dict:
    """
    Specialised Vision + Text LLM agent for ECG, X-Ray, MRI, CT, Ultrasound, Echo.

    Accepts:
        image_b64        – base64 data-URI string (e.g. "data:image/png;base64,...")
                           Pass None if only a text radiology report is available.
        extracted_text   – OCR / extracted text from the file (may be empty for pure images)
        original_filename – used for modality auto-detection
        language         – output language code

    Returns:
        {
            "modality":          "ecg" | "xray" | "mri" | "ct" | "ultrasound" | "echo" | "general",
            "study_description": "short label, e.g. '12-Lead ECG'",
            "key_findings":      [...],   # list of observation strings
            "red_flags":         [...],   # clinically urgent findings
            "impression":        "...",   # radiologist-style 2-3 line summary
            "severity":          "NORMAL" | "BORDERLINE" | "SEEK_CARE",
            "patient_explanation": "...", # plain language in target language
            "department_hint":   "...",   # e.g. "Cardiologist", "Pulmonologist"
        }
    """
    logger.info(f"[ImagingAgent] Starting imaging analysis — file={original_filename}, lang={language}, has_image={image_b64 is not None}")
    start = time.time()

    llm = _get_llm()

    # ── Detect modality ──────────────────────────────────────────────────
    hint_text = original_filename + " " + extracted_text[:500]
    modality = _detect_imaging_modality(hint_text)
    modality_instructions = IMAGING_MODALITY_HINTS.get(modality, IMAGING_MODALITY_HINTS["general"])
    logger.info(f"[ImagingAgent] Detected modality: {modality}")

    lang_name = {"en": "English", "te": "Telugu", "hi": "Hindi", "bn": "Bengali"}.get(language, "English")
    lang_style = LANGUAGE_INSTRUCTIONS.get(language, LANGUAGE_INSTRUCTIONS["en"])

    # ── Build the analysis prompt ─────────────────────────────────────────
    report_text_section = (
        f"\n\nREPORT / OCR TEXT (if available):\n--- START ---\n{extracted_text[:5000]}\n--- END ---"
        if extracted_text.strip()
        else "\n\n(No extracted text available — analyse the image directly.)"
    )

    prompt = f"""You are an expert radiologist and medical imaging specialist with deep experience
in Indian hospital imaging reports (Apollo, AIIMS, Fortis, Manipal, Narayana Health, etc.).

MODALITY-SPECIFIC ANALYSIS INSTRUCTIONS:
{modality_instructions}

{report_text_section}

════════════════════════════════════════════════════════════════
YOUR TASK — Perform a complete structured analysis and return JSON only.

Return this exact JSON structure:
{{
    "modality": "<ecg|xray|mri|ct|ultrasound|echo|general>",
    "study_description": "<Short label like '12-Lead ECG', 'Chest PA X-Ray', 'MRI Brain with contrast'>",
    "key_findings": [
        "<Finding 1 — be specific, cite measurements where visible>",
        "<Finding 2>",
        "<Finding 3 — include NORMAL findings too for completeness>"
    ],
    "red_flags": [
        "<Any clinically urgent abnormality — empty list [] if none>"
    ],
    "impression": "<2-4 sentence radiologist-style summary: what is seen, what it likely means, what action is recommended>",
    "severity": "<NORMAL|BORDERLINE|SEEK_CARE>",
    "patient_explanation": "<Plain language explanation for a non-medical patient in {lang_name}. {lang_style} Use warm, simple words. 3-5 sentences. Include what was studied, what was found, and what to do next.>",
    "department_hint": "<Single most relevant specialist: e.g. Cardiologist, Pulmonologist, Neurologist, Orthopedic, General Physician>"
}}

STRICT RULES:
1. key_findings must list ALL visible findings — both normal and abnormal. Minimum 3, maximum 15.
2. red_flags must ONLY contain genuinely urgent/critical findings (STEMI, tension pneumothorax, large haemorrhage, etc.). Leave [] if none.
3. severity:
   - NORMAL   → Study within normal limits, no significant abnormality.
   - BORDERLINE → Minor abnormality present, warrants monitoring or follow-up.
   - SEEK_CARE → Significant/urgent finding requiring prompt medical attention.
4. patient_explanation MUST be written in {lang_name} with the mixed-language style described.
5. impression must read like a radiologist's report — clinical, concise, actionable.
6. NEVER diagnose with certainty ("the patient HAS cancer"). Use clinical language ("findings are suspicious for...", "consistent with...").
7. If the image/text is insufficient to make a determination, state that clearly in impression and set severity to BORDERLINE.
8. Return valid JSON only — no markdown fences, no preamble."""

    system = (
        "You are a senior radiologist and medical imaging expert with 20+ years of experience "
        "interpreting ECG, X-Ray, MRI, CT, Ultrasound, and Echocardiogram studies in Indian hospitals. "
        "You provide precise, clinically actionable findings following standard radiology reporting conventions. "
        "You always prioritise patient safety by clearly flagging urgent findings. "
        "Return valid JSON only."
    )

    try:
        # If we have an actual image, send it as a Vision LLM call
        if image_b64:
            result = llm.call_stateless(user_text=prompt, system_text=system, image=image_b64)
        else:
            # Text-only radiology report (e.g., typed radiology report from a DOCX/PDF)
            result = llm.call_stateless(user_text=prompt, system_text=system)

        raw = result["response"].strip()
        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = re.sub(r'^```(?:json)?\s*\n?', '', raw)
            raw = re.sub(r'\n?```\s*$', '', raw)

        parsed = _parse_json(raw)
        if parsed and isinstance(parsed, dict):
            elapsed = time.time() - start
            logger.info(
                f"[ImagingAgent] Analysis complete in {elapsed:.2f}s — "
                f"modality={parsed.get('modality')}, severity={parsed.get('severity')}, "
                f"findings={len(parsed.get('key_findings', []))}, red_flags={len(parsed.get('red_flags', []))}"
            )
            return parsed

        logger.warning(f"[ImagingAgent] Could not parse JSON from response. Raw: {raw[:300]}")

    except Exception as e:
        logger.error(f"[ImagingAgent] Failed: {e}", exc_info=True)

    # ── Fallback ─────────────────────────────────────────────────────────
    return {
        "modality": modality,
        "study_description": f"{modality.upper()} Study",
        "key_findings": ["Analysis could not be completed. Please consult your doctor."],
        "red_flags": [],
        "impression": "Imaging analysis failed. Please have this study reviewed by a qualified radiologist.",
        "severity": "BORDERLINE",
        "patient_explanation": "We were unable to analyse this imaging study automatically. Please show it to your doctor.",
        "department_hint": "General Physician",
    }


# ============================================================================
# PURE LANGUAGE TRANSLATION
# ============================================================================

PURE_LANGUAGE_INSTRUCTIONS = {
    "en": "The text is already in English. Just clean it up if needed.",
    "te": (
        "Translate ALL English words into pure Telugu (తెలుగు). "
        "Replace English medical terms with their Telugu equivalents: "
        "blood test = రక్త పరీక్ష, sugar = పంచదార/చక్కెర, normal = సాధారణ, doctor = వైద్యుడు, "
        "hospital = ఆసుపత్రి, report = నివేదిక, hemoglobin = రక్తకణాలు, blood = రక్తం, "
        "test = పరీక్ష, result = ఫలితం, level = స్థాయి, high = ఎక్కువ, low = తక్కువ, "
        "protein = మాంసకృత్తులు, cholesterol = కొలెస్ట్రాల్, kidney = మూత్రపిండం, liver = కాలేయం. "
        "Keep the same meaning, emoji labels (✅, ⚠️, 🔴) and structure. "
        "Write in pure Telugu script only - no English words."
    ),
    "hi": (
        "Translate ALL English words into pure Hindi (हिंदी). "
        "Replace English medical terms with their Hindi equivalents: "
        "blood test = रक्त जांच, sugar = शक्कर/चीनी, normal = सामान्य, doctor = चिकित्सक/डॉक्टर, "
        "hospital = अस्पताल, report = रिपोर्ट, hemoglobin = रक्ताणु, blood = रक्त/खून, "
        "test = जांच/परीक्षण, result = परिणाम, level = स्तर, high = अधिक/ज़्यादा, low = कम, "
        "protein = प्रोटीन, cholesterol = कोलेस्ट्रॉल, kidney = गुर्दा, liver = जिगर/यकृत. "
        "Keep the same meaning, emoji labels (✅, ⚠️, 🔴) and structure. "
        "Write in pure Hindi/Devanagari script only - minimal English words."
    ),
    "bn": (
        "Translate ALL English words into pure Bengali (বাংলা). "
        "Replace English medical terms with their Bengali equivalents: "
        "blood test = রক্ত পরীক্ষা, sugar = চিনি/শর্করা, normal = স্বাভাবিক, doctor = চিকিৎসক/ডাক্তার, "
        "hospital = হাসপাতাল, report = রিপোর্ট, hemoglobin = হিমোগ্লোবিন/রক্তকণিকা, blood = রক্ত, "
        "test = পরীক্ষা, result = ফলাফল, level = মাত্রা/স্তর, high = বেশি/বাড়তি, low = কম, "
        "protein = প্রোটিন, cholesterol = কোলেস্টেরল, kidney = কিডনি/বৃক্ক, liver = যকৃৎ/লিভার. "
        "Keep the same meaning, emoji labels (✅, ⚠️, 🔴) and structure. "
        "Write in pure Bengali script only - minimal English words."
    ),
}


def translate_to_pure_language(mixed_explanation: str, language: str) -> str:
    """
    Translate a mixed-language explanation (local + English) into pure local language.
    
    Args:
        mixed_explanation: The original explanation with mixed languages
        language: Target language code (en, te, hi)
    
    Returns:
        Pure language explanation string
    """
    if language == "en":
        return mixed_explanation  # Already in English
    
    logger.info(f"[PureLanguageTranslator] Translating to pure '{language}'...")
    start = time.time()

    llm = _get_llm()

    lang_instruction = PURE_LANGUAGE_INSTRUCTIONS.get(language, PURE_LANGUAGE_INSTRUCTIONS["en"])
    lang_name = {"te": "Telugu", "hi": "Hindi", "bn": "Bengali"}.get(language, "the local language")

    prompt = f"""You are a language translator for MedSaathi health assistant.

The following medical explanation is written in a mixed style (local language + English words).
Your job is to translate it into PURE {lang_name} — replacing ALL English words with their {lang_name} equivalents.

═══════════════════════════════════════════════════════════════════════
ORIGINAL MIXED-LANGUAGE EXPLANATION:
{mixed_explanation}
═══════════════════════════════════════════════════════════════════════

TRANSLATION INSTRUCTIONS:
{lang_instruction}

IMPORTANT RULES:
1. Keep the EXACT same structure, numbering, and formatting
2. Keep all emoji labels (✅, ⚠️, 🔴) in their original positions
3. Translate medical terms to their {lang_name} equivalents
4. Keep the same warm, friendly tone
5. The translated text should be easy to read for native speakers
6. Do NOT add or remove any information — just translate

NOW WRITE THE PURE {lang_name.upper()} TRANSLATION:"""

    system = (
        f"You are an expert translator specializing in medical content translation to {lang_name}. "
        f"You convert mixed-language health explanations into pure {lang_name} that native speakers can easily understand. "
        "Maintain the same meaning, structure, and friendly tone."
    )

    try:
        result = llm.call_stateless(user_text=prompt, system_text=system)
        pure_explanation = result["response"].strip()
        elapsed = time.time() - start
        logger.info(f"[PureLanguageTranslator] Translation complete in {elapsed:.2f}s ({len(pure_explanation)} chars)")
        return pure_explanation
    except Exception as e:
        logger.error(f"[PureLanguageTranslator] Failed: {e}")
        return mixed_explanation  # Return original if translation fails


def _truncate_safely(text: str, max_chars: int) -> str:
    """Trim text at natural boundaries to avoid abrupt cuts."""
    if len(text) <= max_chars:
        return text

    chunk = text[:max_chars]
    # Prefer sentence/newline boundary
    boundary = max(
        chunk.rfind(". "),
        chunk.rfind("\n"),
        chunk.rfind("। "),
        chunk.rfind("? "),
        chunk.rfind("! "),
    )
    if boundary > int(max_chars * 0.6):
        return chunk[:boundary + 1].rstrip() + "..."

    # Fall back to whitespace boundary
    ws = chunk.rfind(" ")
    if ws > int(max_chars * 0.6):
        return chunk[:ws].rstrip() + "..."

    return chunk.rstrip() + "..."


def fit_explanation_for_whatsapp(explanation: str, language: str, max_chars: int = 1400) -> str:
    """
    Produce a concise-but-detailed explanation that fits WhatsApp character limits.

    This is used for the `pure` command output to keep content readable and within cap.
    """
    if not explanation:
        return ""
    if len(explanation) <= max_chars:
        return explanation

    llm = _get_llm()
    lang_name = {"en": "English", "te": "Telugu", "hi": "Hindi", "bn": "Bengali"}.get(language, "local language")

    prompt = f"""Rewrite the following medical explanation for WhatsApp.

Requirements:
1) Keep it in pure {lang_name}
2) Keep key findings, urgency, and next steps
3) Keep it clear for non-medical users
4) Keep details concise but meaningful
5) STRICT character limit: {max_chars} characters maximum
6) Do not add new medical facts

Text:
{explanation}
"""

    system = (
        "You are a medical communication editor. "
        "You preserve clinical meaning while compressing text for mobile chat. "
        "Never exceed the given character limit."
    )

    try:
        result = llm.call_stateless(user_text=prompt, system_text=system)
        compact = (result.get("response") or "").strip()
        if not compact:
            return _truncate_safely(explanation, max_chars)
        if len(compact) > max_chars:
            compact = _truncate_safely(compact, max_chars)
        return compact
    except Exception as e:
        logger.warning(f"[PureLanguageTranslator] WhatsApp fit failed; using safe truncation: {e}")
        return _truncate_safely(explanation, max_chars)


# ============================================================================
# PARALLEL ORCHESTRATORS
# ============================================================================

def preprocess_parallel(extracted_text: str) -> dict:
    """
    Run report_type_agent and medical_ner_agent in parallel.
    Returns: {"report_type": {...}, "entities": [...]}
    """
    logger.info("=" * 70)
    logger.info("[PreprocessParallel] Starting parallel pre-processing (2 agents)...")
    logger.info("[PreprocessParallel]   1. report_type_agent()")
    logger.info("[PreprocessParallel]   2. medical_ner_agent()")
    logger.info("=" * 70)

    start = time.time()

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            type_future = executor.submit(report_type_agent, extracted_text)
            ner_future = executor.submit(medical_ner_agent, extracted_text)

            report_type = type_future.result()
            entities = ner_future.result()

        elapsed = time.time() - start
        logger.info(f"[PreprocessParallel] Completed in {elapsed:.2f}s "
                     f"— type={report_type.get('report_type')}, entities={len(entities)}")

        return {"report_type": report_type, "entities": entities}

    except Exception as e:
        logger.error(f"[PreprocessParallel] Failed: {e}")
        return {
            "report_type": {"report_type": "other", "confidence": "low", "reasoning": f"Error: {e}"},
            "entities": [],
        }


def run_agent_pipeline(
    extracted_text: str,
    language: str,
    image_b64: str | None = None,
    original_filename: str = "",
) -> dict:
    """
    Full agentic pipeline:
      Stage 1: (already done) text extraction — passed in as extracted_text
      Stage 2: Parallel — report_type + NER
      Stage 3: Severity classification  (skipped for imaging-only reports)
      Stage 4: Explanation generation   (skipped for imaging-only reports)
      Stage 4b: Imaging Analysis Agent  (runs when report_type is imaging/radiology OR image_b64 provided)
      Stage 5: Department recommendation

    Args:
        extracted_text:    OCR/text content from the file
        language:          Target language code (en, te, hi, bn)
        image_b64:         Optional base64 data-URI of the image (for ECG/X-Ray/MRI etc.)
        original_filename: Original filename — used for modality detection in imaging agent

    Returns:
        {
            "report_type": {...},
            "entities": [...],
            "severity_data": [...],
            "explanation": "...",
            "imaging_analysis": {...} | None,
            "doctor_note": "..."
        }
    """
    logger.info("=" * 70)
    logger.info("[AgentPipeline] ===== MEDSAATHI AGENTIC PIPELINE START =====")
    logger.info(f"[AgentPipeline] Language: {language}")
    logger.info(f"[AgentPipeline] Text length: {len(extracted_text)} chars")
    logger.info(f"[AgentPipeline] Has image: {image_b64 is not None}")
    logger.info("=" * 70)
    pipeline_start = time.time()

    # --- Stage 2: Parallel pre-processing ---
    logger.info("[AgentPipeline] Stage 2: Parallel pre-processing (report type + NER)...")
    preprocess_result = preprocess_parallel(extracted_text)
    report_type_data = preprocess_result["report_type"]
    entities = preprocess_result["entities"]
    report_type_str = report_type_data.get("report_type", "other")

    # ── Determine if this is an imaging study ───────────────────────────
    is_imaging = report_type_str in ("imaging", "radiology") or image_b64 is not None
    imaging_analysis = None

    if is_imaging:
        # --- Stage 3b: Imaging Analysis (replaces lab-focused stages) ---
        logger.info("[AgentPipeline] Stage 3b: Imaging Analysis Agent (ECG/X-Ray/MRI/CT/Echo/USG)...")
        imaging_analysis = imaging_analysis_agent(
            image_b64=image_b64,
            extracted_text=extracted_text,
            original_filename=original_filename,
            language=language,
        )

        # Derive a minimal severity_data list from imaging findings for department agent
        imaging_severity = imaging_analysis.get("severity", "BORDERLINE")
        severity_data = [
            {
                "test_name": imaging_analysis.get("study_description", "Imaging Study"),
                "value": imaging_analysis.get("impression", ""),
                "unit": "",
                "reference_range": "",
                "severity": imaging_severity,
                "severity_reason": "; ".join(imaging_analysis.get("red_flags", []) or ["See imaging findings"]),
            }
        ]

        # Use patient_explanation from imaging agent as the main explanation
        explanation = imaging_analysis.get("patient_explanation", "")

        # Override department hint from imaging agent
        department_hint = imaging_analysis.get("department_hint", "")

    else:
        # --- Stage 3: Severity classification (lab reports) ---
        logger.info("[AgentPipeline] Stage 3: Severity classification...")
        severity_data = severity_agent(entities, report_type_str)

        # --- Stage 4: Explanation ---
        logger.info("[AgentPipeline] Stage 4: Explanation generation...")
        explanation = explanation_agent(
            entities=entities,
            severity_data=severity_data,
            report_type=report_type_str,
            language=language,
            extracted_text=extracted_text,
        )
        department_hint = ""

    # --- Stage 5: Department Recommendation ---
    logger.info("[AgentPipeline] Stage 5: Department recommendation...")
    department_recommendation = department_recommendation_agent(
        severity_data=severity_data,
        report_type=report_type_str,
        extracted_text=extracted_text,
    )

    # Override with imaging agent's department hint if available
    if is_imaging and department_hint and department_recommendation.get("recommended_departments"):
        if not any(department_hint.lower() in d.get("department", "").lower()
                   for d in department_recommendation["recommended_departments"]):
            department_recommendation["recommended_departments"].insert(0, {
                "department": department_hint,
                "reason": f"Recommended based on imaging findings: {imaging_analysis.get('study_description', '')}",
            })

    # --- Doctor note in target language ---
    doctor_notes = {
        "en": "Please show this report to your doctor for proper guidance.",
        "te": "దయచేసి సరైన మార్గదర్శకత్వం కోసం ఈ రిపోర్ట్‌ను మీ డాక్టర్‌కు చూపించండి.",
        "hi": "कृपया उचित मार्गदर्शन के लिए यह रिपोर्ट अपने डॉक्टर को दिखाएं.",
        "bn": "অনুগ্রহ করে সঠিক পরামর্শের জন্য এই রিপোর্ট আপনার ডাক্তারকে দেখান.",
    }
    doctor_note = doctor_notes.get(language, doctor_notes["en"])

    pipeline_elapsed = time.time() - pipeline_start
    logger.info("=" * 70)
    logger.info(f"[AgentPipeline] ===== PIPELINE COMPLETE in {pipeline_elapsed:.2f}s =====")
    logger.info(f"[AgentPipeline] Report type: {report_type_str}")
    logger.info(f"[AgentPipeline] Is imaging: {is_imaging}")
    logger.info(f"[AgentPipeline] Entities: {len(entities)}")
    logger.info(f"[AgentPipeline] Severity: {len(severity_data)}")
    logger.info(f"[AgentPipeline] Department: {[d.get('department') for d in department_recommendation.get('recommended_departments', [])]}")
    logger.info(f"[AgentPipeline] Explanation: {len(explanation)} chars")
    if imaging_analysis:
        logger.info(f"[AgentPipeline] Imaging modality: {imaging_analysis.get('modality')}, severity: {imaging_analysis.get('severity')}")
    logger.info("=" * 70)

    return {
        "report_type": report_type_data,
        "entities": entities,
        "severity_data": severity_data,
        "department_recommendation": department_recommendation,
        "imaging_analysis": imaging_analysis,
        "explanation": explanation,
        "doctor_note": doctor_note,
    }
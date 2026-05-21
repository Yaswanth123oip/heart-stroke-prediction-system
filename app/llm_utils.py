"""
LLM Utilities for StrokeGuard AI — Google Gemini powered.

  parse_health_report()     — Vision: validate + extract values from lab report image
  get_neurologist_advice()  — Streaming full consultation report
  get_ai_question()         — Generate next follow-up interview question (multi-turn)
  analyse_interview()       — Analyse all Q&A answers and produce deep recommendations
"""

import os
import json
import re
import google.generativeai as genai
from PIL import Image
from dotenv import load_dotenv
from app.logger import logger

load_dotenv()


def _get_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        try:
            import streamlit as st
            key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            pass
    return key


def _get_model(model_name: str = 'gemini-1.5-flash'):
    api_key = _get_api_key()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(model_name)


def _clean_json(text: str) -> str:
    text = text.strip()
    text = re.sub(r'^```json\s*', '', text)
    text = re.sub(r'^```\s*',    '', text)
    text = re.sub(r'\s*```$',    '', text)
    return text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# SMART UPLOAD — strict 2-step: validate then extract
# ─────────────────────────────────────────────────────────────────────────────

_VALIDATE_PROMPT = """
Look at this image very carefully.
Answer ONLY with a valid JSON object — no extra text, no markdown fences.

Your task: Is this a LABORATORY or DIAGNOSTIC medical document that contains
at least one of these specific NUMERIC health values?
  - Blood Glucose / Blood Sugar (any form)
  - BMI (Body Mass Index)
  - HbA1c (glycated haemoglobin)

ACCEPTED documents (is_medical = true, has_required_fields = true):
  - Blood test / lab report with glucose or HbA1c readings
  - Metabolic panel or lipid panel with glucose
  - Health summary showing BMI or glucose measurements
  - Diagnostic report with numeric vitals including glucose or BMI

REJECTED (is_medical = false):
  - Selfie, person photo, or portrait
  - Food, nature, or object photo
  - Website, app, or social media screenshot
  - Text message, chat, email, or WhatsApp
  - ID card, Aadhaar, driving licence, passport
  - Academic document, certificate, or invoice
  - X-ray, MRI, CT scan image (no numeric values)

MEDICAL BUT MISSING REQUIRED DATA (is_medical = true, has_required_fields = false):
  - Prescription without any numeric lab results
  - Medical letters without glucose or BMI values

Be very strict. When in doubt, return false.

Return this exact JSON:
{
  "is_medical": true or false,
  "has_required_fields": true or false,
  "reason": "one concise sentence explaining your decision"
}
"""

_EXTRACT_PROMPT = """
You are a strict medical data extraction assistant. This is a confirmed lab/diagnostic report.

Extract ONLY values that are EXPLICITLY written as numbers in this document:
1. Age (years)
2. Blood Glucose — look for: Fasting Blood Sugar (FBS), Random Blood Sugar (RBS),
   Blood Glucose, HbA1c (use: mg/dL = HbA1c * 28.7 - 46.7). Convert to mg/dL.
3. BMI — directly stated, or calculate from Height + Weight if both are present.

RULES:
- Return null if ANY field is not clearly a number in the document
- Do NOT guess, assume, or make up values

Return ONLY this JSON (no other text):
{
  "age": <number or null>,
  "avg_glucose_level": <number or null>,
  "bmi": <number or null>,
  "extracted_fields": ["list of field names actually extracted"]
}
"""

_REQUIRED_FILE_MSG = (
    "\n\n---\n"
    "**What file should you upload?**\n\n"
    "Upload a **blood test or health report** image containing:\n"
    "- Blood Glucose (Fasting Blood Sugar / HbA1c)\n"
    "- BMI (or Height + Weight)\n\n"
    "**Not accepted:** selfies, ID cards, X-rays, prescriptions without lab values"
)


def parse_health_report(image: Image.Image) -> dict:
    if not _get_api_key():
        return {"error": "API Key is required for Smart Parsing."}
    try:
        model = _get_model()
        val_resp = model.generate_content([_VALIDATE_PROMPT, image], request_options={"timeout": 30.0})
        if not val_resp.text:
            return {"error": "The AI model returned an empty response. Please try again."}
        val_text = _clean_json(val_resp.text)
        try:
            validation = json.loads(val_text)
        except json.JSONDecodeError:
            return {"error": "Could not verify this document." + _REQUIRED_FILE_MSG}

        if not validation.get("is_medical", False):
            return {"error": f"**Document rejected.** {validation.get('reason', '')}" + _REQUIRED_FILE_MSG}
        if not validation.get("has_required_fields", True):
            return {"error": f"**Incomplete document.** {validation.get('reason', '')}" + _REQUIRED_FILE_MSG}

        ext_resp = model.generate_content([_EXTRACT_PROMPT, image], request_options={"timeout": 30.0})
        if not ext_resp.text:
            return {"error": "The AI model returned an empty extraction. Please try again."}
        data = json.loads(_clean_json(ext_resp.text))

        if not data.get("avg_glucose_level") and not data.get("bmi"):
            return {"error": "**No usable values found.**" + _REQUIRED_FILE_MSG}

        result = {k: data[k] for k in ("age", "avg_glucose_level", "bmi")}
        result["_extracted_fields"] = data.get("extracted_fields", [])
        return result
    except Exception as e:
        return {"error": f"Smart Upload error: {str(e)}"}


# ─────────────────────────────────────────────────────────────────────────────
# VIRTUAL NEUROLOGIST — streaming full report
# ─────────────────────────────────────────────────────────────────────────────

def get_neurologist_advice(user_data: dict, prediction_result: dict):
    if not _get_api_key():
        yield "GEMINI_API_KEY not set. Cannot connect to Virtual Neurologist."
        return

    probability = round(prediction_result['probability'] * 100, 1)
    risk_label  = prediction_result['label']
    sv     = prediction_result['shap_values']
    fnames = prediction_result['feature_names']

    name_map = {
        'age': 'Age', 'avg_glucose_level': 'Blood Glucose',
        'bmi': 'BMI', 'hypertension': 'Hypertension',
        'heart_disease': 'Heart Disease', 'smoking_status': 'Smoking Status',
        'gender': 'Gender', 'ever_married': 'Marital Status',
        'work_type': 'Work Type', 'Residence_type': 'Residence Type',
    }
    pos_factors = [(name_map.get(n, n), round(v, 4))
                   for v, n in sorted(zip(sv, fnames), reverse=True) if v > 0][:5]
    neg_factors = [(name_map.get(n, n), round(abs(v), 4))
                   for v, n in sorted(zip(sv, fnames)) if v < 0][:3]

    patient_summary = (
        f"Age: {user_data.get('age')} | Gender: {user_data.get('gender')} | "
        f"BMI: {user_data.get('bmi')} | Glucose: {user_data.get('avg_glucose_level')} mg/dL | "
        f"Hypertension: {'Yes' if user_data.get('hypertension') == 1 else 'No'} | "
        f"Heart Disease: {'Yes' if user_data.get('heart_disease') == 1 else 'No'} | "
        f"Smoking: {user_data.get('smoking_status')}"
    )
    risk_factors_str = "\n".join(f"  - {n} (SHAP +{v:.4f})" for n, v in pos_factors) or "  - None significantly elevated"
    protective_str   = "\n".join(f"  - {n} (SHAP -{v:.4f})" for n, v in neg_factors) or "  - None identified"

    prompt = f"""You are **Dr. NeuroCare**, a compassionate, board-certified virtual neurologist
specialising in stroke prevention. A patient has just completed an AI stroke risk assessment.

## PATIENT PROFILE
{patient_summary}

## AI ASSESSMENT
- **Stroke Risk Probability:** {probability}%
- **Risk Classification:** {risk_label}

## TOP RISK FACTORS (SHAP)
{risk_factors_str}

## PROTECTIVE FACTORS
{protective_str}

Please write a **structured consultation report** with these headings:
### 1. Assessment Summary
### 2. Risk Factor Analysis
### 3. Personalised Action Plan (diet, exercise, medication review, monitoring, specialist)
### 4. Protective Strengths
### 5. Disclaimer

Tone: Empathetic, medically accurate, motivating. Aim for 400–600 words.
"""
    try:
        model = _get_model()
        for chunk in model.generate_content(prompt, stream=True, request_options={"timeout": 45.0}):
            if chunk.text:
                yield chunk.text
    except Exception as e:
        yield f"\n\n🚨 Error: {str(e)}"


# ─────────────────────────────────────────────────────────────────────────────
# AI HEALTH CONSULTANT — interactive interview
# ─────────────────────────────────────────────────────────────────────────────

_INTERVIEW_SYSTEM = """You are **Dr. SG**, a warm, concise AI health consultant built into StrokeGuard AI.
Your job is to conduct a short health interview with a patient whose stroke risk profile you already have.

RULES:
- Ask ONE focused question per turn. Keep it short (1-2 sentences max).
- Target gaps in the patient's profile: lifestyle habits, symptoms, family history,
  diet, sleep, stress, medication compliance, recent check-ups.
- Do NOT repeat questions already answered.
- Do NOT give advice yet — save that for the final analysis.
- Be warm and empathetic. Use plain language, not jargon.
- After exactly {n_questions} questions have been asked, output only the word: DONE
"""

_ANALYSIS_PROMPT = """You are **Dr. SG**, an AI health consultant for stroke prevention.

A patient has completed an interactive health interview. Analyse their responses and generate
a **comprehensive, personalised health report**.

## PATIENT CLINICAL PROFILE (from ML model input)
{patient_summary}

## STROKE RISK SCORE
{probability}% — {risk_label}

## INTERVIEW Q&A
{qa_text}

---
Write a structured report with these sections:

### 🧠 Overall Health Assessment
Summarise findings from both the clinical data AND the interview answers in 3-4 sentences.
Highlight the most important patterns you noticed.

### 🎯 Key Risk Insights from Your Answers
For each major concern raised in the interview (stress, diet, sleep, symptoms, family history, etc.),
give a focused 2-3 sentence clinical insight with a specific action.

### 💊 Personalised Action Plan
Create a numbered action plan of 5-7 specific, measurable steps tailored to THIS patient's
answers. Include: diet targets, exercise prescriptions, medication checks, lifestyle changes,
and which specialists to see.

### ⚠️ Warning Signs to Watch For
List 4-5 stroke/TIA warning signs this patient should treat as emergencies (call 112 immediately).

### 📅 Follow-up Timeline
Suggest a realistic 3-month monitoring timeline with milestones.

### 🌟 Encouragement
End with a warm, motivating paragraph acknowledging specific positive behaviours they mentioned.

Tone: Warm, direct, evidence-based. Use bullet points and **bold** for key terms.
Aim for 500–700 words. Remember: this is educational only, not a clinical diagnosis.
"""


def get_ai_question(
    patient_data: dict,
    prediction_result: dict,
    conversation_history: list[dict],
    n_questions: int = 6,
) -> str:
    """
    Generate the next interview question based on patient profile + conversation so far.
    Returns the question string, or 'DONE' when enough questions asked.
    """
    if not _get_api_key():
        return "⚠️ GEMINI_API_KEY not configured. Add it to your .env file."

    answered = [m for m in conversation_history if m['role'] == 'user']
    if len(answered) >= n_questions:
        return "DONE"

    prob = round(prediction_result['probability'] * 100, 1)
    age  = patient_data.get('age', '?')
    ht   = "Yes" if patient_data.get('hypertension') == 1 else "No"
    hd   = "Yes" if patient_data.get('heart_disease') == 1 else "No"
    glu  = patient_data.get('avg_glucose_level', '?')
    bmi  = patient_data.get('bmi', '?')
    smk  = patient_data.get('smoking_status', 'Unknown')

    patient_ctx = (
        f"Age {age}, BMI {bmi}, Glucose {glu} mg/dL, "
        f"Hypertension: {ht}, Heart Disease: {hd}, Smoking: {smk}. "
        f"Stroke Risk: {prob}%."
    )

    # Build messages for multi-turn chat
    system_prompt = _INTERVIEW_SYSTEM.format(n_questions=n_questions)
    messages = [
        {"role": "user",  "parts": [f"{system_prompt}\n\nPATIENT PROFILE:\n{patient_ctx}\n\nBegin the interview. Ask question 1."]},
        {"role": "model", "parts": ["Understood. I'll ask one focused question at a time."]},
    ]
    for entry in conversation_history:
        role = "model" if entry['role'] == 'assistant' else "user"
        messages.append({"role": role, "parts": [entry['content']]})

    messages.append({
        "role": "user",
        "parts": [
            f"Questions asked so far: {len(answered)}/{n_questions}. "
            f"Ask the next question, or output DONE if {n_questions} have been asked."
        ]
    })

    try:
        genai.configure(api_key=_get_api_key())
        model = genai.GenerativeModel('gemini-1.5-flash')
        chat  = model.start_chat(history=messages[:-1])
        resp  = chat.send_message(messages[-1]['parts'][0], request_options={"timeout": 20.0})
        text  = resp.text.strip()
        if "DONE" in text.upper() and len(text) < 20:
            return "DONE"
        return text
    except Exception as e:
        logger.error(f"AI interview question error: {e}")
        return f"⚠️ Could not fetch question: {str(e)}"


def analyse_interview(
    patient_data: dict,
    prediction_result: dict,
    conversation_history: list[dict],
):
    """
    Stream the final comprehensive analysis based on all Q&A.
    Yields text chunks.
    """
    if not _get_api_key():
        yield "⚠️ GEMINI_API_KEY not configured. Add it to your .env file."
        return

    prob   = round(prediction_result['probability'] * 100, 1)
    label  = prediction_result.get('label', 'Unknown')
    age    = patient_data.get('age', '?')
    ht     = "Yes" if patient_data.get('hypertension') == 1 else "No"
    hd     = "Yes" if patient_data.get('heart_disease') == 1 else "No"
    glu    = patient_data.get('avg_glucose_level', '?')
    bmi_v  = patient_data.get('bmi', '?')
    smk    = patient_data.get('smoking_status', 'Unknown')
    gender = patient_data.get('gender', '?')

    patient_summary = (
        f"Age: {age} | Gender: {gender} | BMI: {bmi_v} | "
        f"Glucose: {glu} mg/dL | Hypertension: {ht} | "
        f"Heart Disease: {hd} | Smoking: {smk}"
    )

    # Format Q&A pairs
    qa_lines = []
    questions = [m for m in conversation_history if m['role'] == 'assistant']
    answers   = [m for m in conversation_history if m['role'] == 'user']
    for i, (q, a) in enumerate(zip(questions, answers), 1):
        qa_lines.append(f"Q{i}: {q['content']}\nA{i}: {a['content']}")
    qa_text = "\n\n".join(qa_lines) if qa_lines else "No answers recorded."

    prompt = _ANALYSIS_PROMPT.format(
        patient_summary=patient_summary,
        probability=prob,
        risk_label=label,
        qa_text=qa_text,
    )

    try:
        model = _get_model()
        for chunk in model.generate_content(prompt, stream=True, request_options={"timeout": 60.0}):
            if chunk.text:
                yield chunk.text
    except Exception as e:
        yield f"\n\n🚨 Analysis error: {str(e)}"

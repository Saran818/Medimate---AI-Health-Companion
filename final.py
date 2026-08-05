"""
MediMate FINAL - Intelligent Medical Chatbot
--------------------------------------------
Backend Logic with:
- Symptom Extraction (Synonym + Fuzzy Matching)
- Follow-up Answer Validation
- Multi-Symptom Knowledge Base Lookup
- Firebase Integration
"""

import json, re, time, random, atexit, torch, warnings
from datetime import datetime
from difflib import SequenceMatcher
from transformers import GPT2Tokenizer, GPT2LMHeadModel, AutoModelForSeq2SeqLM, AutoTokenizer
from firebase_admin import credentials, db
import firebase_admin

warnings.filterwarnings('ignore')

# ============================================================
# MODEL INITIALIZATION
# ============================================================
print("LOG: Initializing MediMate Models...")

gpt2_tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
if gpt2_tokenizer.pad_token is None:
    gpt2_tokenizer.pad_token = gpt2_tokenizer.eos_token
gpt2_model = GPT2LMHeadModel.from_pretrained('gpt2')

extraction_dir = './bertV2'
bert_model = AutoModelForSeq2SeqLM.from_pretrained(extraction_dir)
bert_tokenizer = AutoTokenizer.from_pretrained(extraction_dir)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
bert_model.to(device).eval()

print("✓ GPT-2 and BioBERT Models Loaded Successfully")

# ============================================================
# DATA LOADING FUNCTIONS
# ============================================================
def load_json(file_path: str):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"⚠️ {file_path} not found")
        return {}

symptom_synonyms_db = load_json('symptom_synonyms.json')
medical_knowledge_base = load_json('knowledgeBase.json')
followup_questions_db = load_json('followup_questions.json')

print(f"✓ Loaded {len(symptom_synonyms_db)} symptom entries")
print(f"✓ Loaded {len(medical_knowledge_base)} medical topics")

# ============================================================
# FUZZY MATCHING & NORMALIZATION
# ============================================================
def fuzzy_match(text: str, target: str, threshold: float = 0.78) -> bool:
    """Match two text strings even if they contain minor typos"""
    return SequenceMatcher(None, text.lower(), target.lower()).ratio() >= threshold

def normalize_symptom(symptom: str) -> str:
    """Map similar terms to a unified symptom name"""
    mapping = {
        "running nose": "runny nose",
        "tummy ache": "stomach ache",
        "belly pain": "stomach ache",
        "light headed": "dizziness",
    }
    return mapping.get(symptom.lower().strip(), symptom.lower().strip())

# ============================================================
# SYMPTOM EXTRACTION
# ============================================================
def extract_symptoms_with_synonyms(user_input: str) -> list:
    """Extracts symptoms from user input using synonym patterns"""
    user_lower = user_input.lower()
    found_symptoms = {}

    phrase_map = {
        "my head hurts": "headache",
        "feeling weak": "fatigue",
        "pain in chest": "chest pain",
        "throat hurts": "sore throat",
        "stomach hurts": "stomach ache",
        "blocked nose": "cold",
        "throwing up": "vomiting",
    }

    for phrase, canonical in phrase_map.items():
        if phrase in user_lower:
            found_symptoms[canonical] = 0.97

    for canonical, data in symptom_synonyms_db.items():
        all_terms = [canonical] + data.get("synonyms", []) + data.get("variations", [])
        for term in all_terms:
            if term and re.search(rf"\b{re.escape(term)}\b", user_lower):
                found_symptoms[canonical] = max(found_symptoms.get(canonical, 0), 0.9)

    # Fuzzy matching fallback
    words = re.findall(r"[a-zA-Z]+", user_lower)
    for word in words:
        for canonical in symptom_synonyms_db.keys():
            if fuzzy_match(word, canonical):
                found_symptoms[canonical] = max(found_symptoms.get(canonical, 0), 0.8)

    print(f"📋 Extracted Symptoms: {list(found_symptoms.keys())}")
    return list(found_symptoms.keys())

# ============================================================
# FOLLOW-UP ANSWER VALIDATION
# ============================================================
def validate_followup_answer(question: str, answer: str):
    """Ensures user answers follow-up questions correctly"""
    ans = answer.lower().strip()

    if "temperature" in question.lower() and not any(c.isdigit() for c in ans):
        return False, "⚠️ Please specify your temperature (e.g., 98.6°F, 37°C, or 'high')."

    if "how long" in question.lower() or "days" in question.lower():
        if not any(c.isdigit() for c in ans):
            return False, "⚠️ Please specify duration (e.g., 3 days or a week)."

    if "scale" in question.lower():
        if not any(c.isdigit() for c in ans):
            return False, "⚠️ Please rate on a scale of 1–10 or say 'mild', 'moderate', 'severe'."

    if "are you" in question.lower() or "do you" in question.lower():
        if ans not in ["yes", "no", "sometimes"]:
            return False, "⚠️ Please answer with 'yes', 'no', or 'sometimes'."

    return True, None

# ============================================================
# KNOWLEDGE BASE LOOKUP
# ============================================================
def search_kb_multi_symptom(symptoms: list) -> str:
    """Finds advice from the KB for one or more symptoms"""
    if not symptoms:
        return "No recognizable symptoms found."

    combined_advice = []
    for symptom in symptoms:
        key = normalize_symptom(symptom)
        if key in medical_knowledge_base:
            combined_advice.append(f"**{key.capitalize()}**: {medical_knowledge_base[key]}")

    if combined_advice:
        return "\n\n".join(combined_advice)
    else:
        return "⚠️ No matching medical data found. Please consult a professional."

# ============================================================
# FIREBASE INITIALIZATION
# ============================================================
cred = credentials.Certificate("medimate-efe27-firebase-adminsdk-fbsvc-ba7d4872b8.json")
firebase_admin.initialize_app(cred, {
    'databaseURL': 'https://medimate-efe27-default-rtdb.firebaseio.com/'
})

inputs_ref = db.reference("user_inputs")
conversations_ref = db.reference("conversations")

# ============================================================
# MAIN CONVERSATION HANDLER
# ============================================================
def process_message_data(data: dict):
    """Handles incoming messages from Firebase and generates response"""
    if not data or 'user_input' not in data:
        return

    user_input = data['user_input']
    session_id = data.get('session_id', 'default')

    print(f"\n💬 User: {user_input}")
    symptoms = extract_symptoms_with_synonyms(user_input)

    if symptoms:
        response = search_kb_multi_symptom(symptoms)
    else:
        response = "I'm sorry, I couldn't identify your symptoms. Please try rephrasing."

    print(f"🤖 Response: {response}")

    # Save conversation in Firebase
    conversations_ref.push({
        "session_id": session_id,
        "user_input": user_input,
        "response": response,
        "symptoms": symptoms,
        "timestamp": int(time.time() * 1000)
    })

# ============================================================
# POLLING LOOP
# ============================================================
def poll_firebase():
    """Continuously polls Firebase for new messages"""
    data = inputs_ref.get()
    if not data:
        return

    for key, msg_data in data.items():
        process_message_data(msg_data)
    print("Polling Firebase... Waiting for new messages...")

# ============================================================
# MAIN EXECUTION LOOP
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("MediMate - Intelligent Healthcare Chatbot Backend")
    print("==================================================")
    print("✅ Model Ready")
    print("✅ Firebase Connected")
    print("✅ Waiting for user input...")
    print("=" * 60)

    try:
        while True:
            poll_firebase()
            time.sleep(2)
    except KeyboardInterrupt:
        print("\nSystem shutting down gracefully...")

# Medimate---AI-Health-Companion
Or via Python:
```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
model = AutoModelForSeq2SeqLM.from_pretrained("GanjinZero/biobart-base")
tokenizer = AutoTokenizer.from_pretrained("GanjinZero/biobart-base")
model.save_pretrained("./bertV2")
tokenizer.save_pretrained("./bertV2")
```

GPT-2 is downloaded automatically from HuggingFace on first run.

---

## Firebase Setup

This project requires a Firebase Admin SDK private key.

1. Go to Firebase Console → Project Settings → Service Accounts
2. Click **Generate New Private Key**
3. Save the downloaded file as `firebase-key.json` in the 
   project root
4. Update the credentials line in your chosen script:

```python
cred = credentials.Certificate("firebase-key.json")
```

> ⚠️ Never commit your Firebase key to GitHub.  
> It is listed in `.gitignore` for this reason.

---

## Usage

**Mode 1 — Firebase polling (final.py):**
```bash
python final.py
```
Listens for incoming messages from Firebase in a polling loop.

**Mode 2 — Firebase listener with dataset (backend.py):**
```bash
python backend.py
```
Listens via Firebase event listener with CSV dataset fallback.

**Mode 3 — Interactive voice/text (Medimate.py):**
```bash
python Medimate.py
```
Runs locally with voice or text input directly in the terminal.

---

## How It Works

1. User sends a message (text or voice)
2. BioBART extracts the symptom phrase from the input
3. System searches `knowledgeBase.json` using exact + fuzzy matching
4. If a match is found → returns structured medical advice
5. If no match → GPT-2 generates a contextual response
6. Conversation is saved to Firebase Realtime Database
7. Follow-up questions are triggered where applicable

---

## Disclaimer

> This chatbot provides **general health information only** and is 
> not a substitute for professional medical advice, diagnosis, or 
> treatment. Always consult a qualified healthcare professional for 
> medical concerns.

---

## Authors

- **Saran G** — saran.2021c@vitstudent.ac.in  
- **Jai Vinita L** — jaivinita.l@vit.ac.in  

School of Computer Science and Engineering  
Vellore Institute of Technology, Chennai, India

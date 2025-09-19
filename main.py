from fastapi import FastAPI, UploadFile, Form
import json
import requests

app = FastAPI()

# --- Hugging Face Model API (free tier) ---
HF_API_URL = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2"
HF_API_KEY = "YOUR_HF_API_KEY"  # get one free from https://huggingface.co/settings/tokens
headers = {"Authorization": f"Bearer {HF_API_KEY}"}

# Helper function to call Hugging Face model
def query_hf(prompt: str):
    response = requests.post(HF_API_URL, headers=headers, json={"inputs": prompt})
    try:
        return response.json()[0]["generated_text"]
    except Exception:
        return response.text

# --- Stage 1: Filtering ---
def filter_relevant_factors(patient_data, complaint):
    prompt = f"""
    Patient record: {patient_data}
    Current complaint: {complaint}
    
    Task: From the patient record, list only the conditions and history items 
    that are relevant to the current complaint. Ignore unrelated details.
    """
    return query_hf(prompt)

# --- Stage 2: Reasoning ---
def generate_plan(filtered_factors, complaint):
    prompt = f"""
    Current complaint: {complaint}
    Relevant factors: {filtered_factors}
    
    Task:
    1. Summarize the problem.
    2. List the key relevant factors with reasoning.
    3. Suggest 3 care steps with explanations.
    4. Mention which conditions were ignored and why.
    
    Output in JSON format like this:
    {{
      "problem": "...",
      "relevant_factors": ["..."],
      "plan": ["Step 1...", "Step 2...", "Step 3..."],
      "ignored": ["..."]
    }}
    """
    return query_hf(prompt)

# --- API Endpoint ---
@app.post("/analyze")
async def analyze(patient_record: UploadFile, complaint: str = Form(...)):
    # Read uploaded patient record
    data = await patient_record.read()
    patient_data = json.loads(data)

    # Run filtering and reasoning stages
    filtered = filter_relevant_factors(patient_data, complaint)
    plan = generate_plan(filtered, complaint)

    return {
        "filtered_factors": filtered,
        "plan": plan
    }

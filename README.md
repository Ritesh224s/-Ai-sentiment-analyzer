# -Ai-sentiment-analyzer
An AI-powered project that analyzes text and predicts whether the sentiment is negative, neutral, or positive 📄🖊️📊✨.”

SvaraAI — Reply Classification Internship Assignment
This repository contains a solution for the SvaraAI internship assignment: a baseline reply classification pipeline and a small FastAPI service wrapping the model.

Files generated in this folder:

notebook.ipynb — Jupyter notebook with code and explanations (lightweight version included).
app.py — FastAPI app that serves the trained model via /predict.
svaraai_pipeline.joblib — Trained baseline pipeline (TF-IDF + LogisticRegression).
answers.md — Short answers to reasoning questions required by the assignment.
requirements.txt — Python dependencies.
Dockerfile — Example Dockerfile to containerize the API.
README.md — This file with setup instructions.
Quick setup (local)
Create a Python virtual environment and activate it (recommended).
python -m venv venv
source venv/bin/activate  # on Windows use: venv\Scripts\activate
pip install -r requirements.txt
Run the API:
uvicorn app:app --host 0.0.0.0 --port 8000
Test the API:
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d '{"text":"Looking forward to the demo!"}'
Reproducing training (notebook.ipynb)
Open notebook.ipynb and run the cells. The notebook contains a commented section with code and instructions for fine-tuning a transformer model (Hugging Face) — run that cell only if you have a GPU and the required libraries installed.

Notes
The baseline model is simple and fast to run on CPU. For production, consider further improvements listed in the notebook (data augmentation, class balancing, transformer fine-tuning, monitoring, bias mitigation).

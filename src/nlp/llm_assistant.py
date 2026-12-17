"""Simple Gemini review summarizer and support chatbot."""
import os
from google import genai
from google.genai import types

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def summarize_reviews(reviews):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    review_text = "\n".join(f"- {review}" for review in reviews[:10])
    prompt = f"""Summarize these customer reviews briefly.
    Include common positives, common complaints, and mentioned product features.
    Use only what the reviews say. Do not invent details.

    Reviews:
    {review_text}"""
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return response.text


def chat(message, history, context):
    """Answer a question and append the turn to this session's history list."""
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    system_prompt = f"""You are a professional, friendly retail support assistant.
    Answer only from the supplied product information and company policies.
    If the answer is missing, say you don't have that information.
    Do not invent product details or policies.

    Product and policy information:
    {context}"""

    messages = [
        types.Content(role=turn["role"], parts=[types.Part(text=turn["text"])])
        for turn in history[-6:]
    ]
    messages.append(types.Content(role="user", parts=[types.Part(text=message)]))
    response = client.models.generate_content(
        model=MODEL,
        contents=messages,
        config=types.GenerateContentConfig(system_instruction=system_prompt, temperature=0.2),
    )
    answer = response.text
    history.append({"role": "user", "text": message})
    history.append({"role": "model", "text": answer})
    return answer

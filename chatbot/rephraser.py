import os
import requests


def Rephraser(compact, query=""):
    API_URL = "https://router.huggingface.co/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer [YOUR_TOKEN_HERE]",
    }

    # Build prompt from facts
    kb_lines = [f"- {f['answer'].strip()}" for f in compact if f.get('answer')]
    kb_block = "\n".join(kb_lines) if kb_lines else "No relevant facts."
    prompt = f"""
            You are a strict FAQ assistant. 
            Your ONLY knowledge source is the text in "Relevant facts".
            Rules:
            - Use ONLY the facts given. 
            - Do NOT add anything from outside knowledge.
            - Do NOT mix unrelated facts.
            - If multiple facts are equally relevant, list them as separate bullet points.
            - Keep the answer short and clear (2–4 sentences max).

            User question: {query}

            Relevant facts:
            {kb_block}

            Final Answer (ONLY based on relevant facts):
    """
    print("Prompt : ", prompt)

    def api_query(payload):
        response = requests.post(API_URL, headers=headers, json=payload)
        return response.json()

    response = api_query({
        "messages": [
            {"role": "system", "content": "You are a strict FAQ assistant. ONLY answer with the facts provided. Do not explain beyond them."},
            {"role": "user", "content": prompt}
        ],
        "model": "HuggingFaceH4/zephyr-7b-beta:featherless-ai",
        "max_tokens": 120  # limit runaway explanations
    })

    return response["choices"][0]["message"]["content"].strip()
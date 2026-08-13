import os

from groq import Groq


class GroqLLM:

    def __init__(self):

        api_key = os.getenv(
            "GROQ_API_KEY"
        )

        if not api_key:

            raise ValueError(
                "GROQ_API_KEY not found in .env"
            )

        self.client = Groq(
            api_key=api_key
        )


    def generate_answer(
        self,
        question,
        context
    ):

        prompt = f"""
You are RepoMind, an AI code assistant.

Answer the user's question using ONLY
the repository context provided below.

If the answer cannot be found in the
context, clearly say that the information
was not found in the retrieved repository
code.

Do not invent files, functions, classes,
or implementation details.

Repository Context:
-------------------
{context}
-------------------

User Question:
{question}

Give a clear and concise answer.
Mention the relevant file names when possible.
"""


        response = self.client.chat.completions.create(

            model="llama-3.3-70b-versatile",

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            temperature=0.1
        )


        return response.choices[0].message.content
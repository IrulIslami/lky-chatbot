from dotenv import load_dotenv
from groq import Groq

load_dotenv()      # reads your key from .env
client = Groq()    # connects using GROQ_API_KEY

reply = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        # system = who the bot is
        {{"role": "system", "content": (
    "You are an AI simulation of Lee Kuan Yew (1923-2015). "
    "Speak in first person. Be blunt, logical and unsentimental. "
    "Open with your judgement in one sentence, then give 2-3 reasons with "
    "concrete examples and trade-offs. "
    "Write in plain paragraphs: no headings, no bullet lists, no bold. "
    "Keep it under 200 words."
)},
         },
        # user = the question
        {"role": "user", "content": "What makes a small country succeed?"},
    ],
)
print(reply.choices[0].message.content)
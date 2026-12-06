from bot import client, MODEL
from router import CLASSIFIER

r = client.chat.completions.create(
    model=MODEL, temperature=0,
    messages=[{"role": "system", "content": CLASSIFIER},
              {"role": "user", "content": "Should Singaporeans learn Mandarin?"}])
choice = r.choices[0]
print(repr(choice.message.content))
print(choice.finish_reason)
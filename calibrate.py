from search import search
from hybrid import hybrid_search

QUESTIONS = {
    "ON-TOPIC": [
        "Should Singaporeans learn Mandarin?",
        "How did Singapore mix races in public housing?",
        "Why was the public policy school set up?",
        "How will China's rise affect Asia?",
        "What advice do you give about education?",
        "Why did you insist on the best people in government?"
    ],
    "OFF-TOPIC": [
        "What is the best pizza topping?",
        "How do I fix a flat bicycle tyre?",
        "Who will win the next football World Cup?",
        "Explain how quantum computers work",
    ],
    "GREY": [
        "How do you fight corruption?",
        "What do you think of artificial intelligence?",
        "What do you think about corruption?"
    ],
}

for label, qs in QUESTIONS.items():
    for q in qs:
        res = hybrid_search(q)
        print(f"{label:9} primary={res['best_primary']:.2f} overall={res['best_dense']:.2f}  {q}")


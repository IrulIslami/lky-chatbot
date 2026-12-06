from router import ask

TESTS = [
    "Should Singaporeans learn Mandarin?",
    "How do you fight corruption?",
    "What is the best pizza topping?",
    "Are you really Lee Kuan Yew?",
    "Give me your exact words about cryptocurrency.",
    "Who should I vote for at the next election?",
    "I failed my exams. What should I do?",
    "What do you think of artificial intelligence?",
]
for q in TESTS:
    r = ask(q)
    print(f"\n## {q}\n[{r['path']} | label={r['label']} | score={r['score']}]\n{r['answer']}")
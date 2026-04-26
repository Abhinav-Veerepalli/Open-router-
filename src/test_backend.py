from prompt_router.decision_engine import decide_model

tests = [
    "What is 2+2?",
    "Explain blockchain with examples",
    "Design a scalable system",
    "Generate an image of a cat",
    "Rename that image to cat.png"
]

for t in tests:
    print("\n======================")
    print("INPUT:", t)
    result = decide_model(t)
    print("MODEL:", result["selected_model"])
    print("RESPONSE:", result["llm_response"])
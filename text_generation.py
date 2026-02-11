
from transformers import pipeline

generator = pipeline("text-generation", model="gpt2")

prompts = [
    "While preparing a report for his team, Mohammad realized that the data showed",
    "AI is changing the future in many fields such as",
    "Data quality is important in models results"
]

for i, prompt in enumerate(prompts, start=1):
    print("=" * 40)
    print(f"Prompt {i}: {prompt}")

    output = generator(
        prompt,
        max_length=50,
        do_sample=True,
        top_k=20,
        top_p=0.95
    )[0]["generated_text"]

    print("Generated Text:")
    print(output)
    print()

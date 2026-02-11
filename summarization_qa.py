from transformers import pipeline

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

qa_model = pipeline("question-answering", model="deepset/roberta-base-squad2")

with open("article.txt", "r", encoding="utf-8") as f:
    article = f.read()

MAX_CHARS = 2500
if len(article) > MAX_CHARS:
    article_to_summarize = article[:MAX_CHARS]
else:
    article_to_summarize = article

summary_result = summarizer(
    article_to_summarize,
    max_length=120,
    min_length=40,
    do_sample=False
)[0]["summary_text"]

print("=== SUMMARY (BART) ===")
print(summary_result)
print()

question = "Which player the article was talking about?"
answer = qa_model(question=question, context=article)

print("=== Q & A ===")
print("Q:", question)
print("A:", answer["answer"])
print()

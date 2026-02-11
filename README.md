# Notes:

### Install required packages before running:

pip install transformers datasets accelerate

I used google colab

========================

# Text generation

### Model Used:
gpt2

### Run:
python text_generation.py

========================

# Summarization and QA

### Model Used:
facebook/bart-large-cnn: for summarization
deepset/roberta-base-squad2: for question answering

### Run:
python summarization_qa.py

Check article file "article.txt" is in the same directory.

========================

# Fine tuning

### Model Used:
distilgpt2

### Run:
fine_tuning.py

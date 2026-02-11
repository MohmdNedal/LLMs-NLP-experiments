from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer,
    pipeline
)

texts = [
    (
        "Studying AI feels exciting until you realize how often models behave like dramatic toddlers. "
        "One moment they work perfectly, the next they throw errors for the exact same code. "
        "Hyperparameters become a game of guessing, training logs turn into emotional damage, "
        "and documentation always assumes you already know the thing you're trying to learn. "
        "But despite the chaos, there's something strangely satisfying about watching a model finally train "
        "without crashing, even if you have no idea why it suddenly decided to cooperate that day."
    )
]

model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.pad_token_id

generator_before = pipeline("text-generation", model=model, tokenizer=tokenizer)

print("=== BEFORE FINE-TUNING ===")
before = generator_before(
    "Working with data usually means",
    max_new_tokens=60,
    do_sample=True,
    top_k=50,
    top_p=0.95
)[0]["generated_text"]
print(before, "\n")

encoded = tokenizer(
    texts,
    truncation=True,
    padding="max_length",
    max_length=160
)

dataset = Dataset.from_dict({
    "input_ids": encoded["input_ids"],
    "attention_mask": encoded["attention_mask"]
})

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

training_args = TrainingArguments(
    output_dir="./distilgpt2_sarcastic_finetuned",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    logging_steps=10,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator
)

print("=== TRAINING... (the model is absorbing the sarcasm) ===")
trainer.train()
print("=== TRAINING DONE ===\n")

generator_after = pipeline("text-generation", model=model, tokenizer=tokenizer)

print("=== AFTER FINE-TUNING ===")
after = generator_after(
    "Working with data usually means",
    max_new_tokens=60,
    do_sample=True,
    top_k=50,
    top_p=0.95
)[0]["generated_text"]
print(after, "\n")

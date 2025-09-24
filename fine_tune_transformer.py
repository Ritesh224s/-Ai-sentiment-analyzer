# # fine_tune_transformer.py (outline)
# from datasets import Dataset, load_metric
# from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
# import numpy as np

# MODEL = "distilbert-base-uncased"
# tokenizer = AutoTokenizer.from_pretrained(MODEL)

# # df must have columns: 'text' and 'label' mapped to 0/1/2
# # load your CSV and map label strings to ints
# # ds = Dataset.from_pandas(df[['text','label_int']])
# # tokenized = ds.map(lambda x: tokenizer(x['text'], truncation=True, padding='max_length'), batched=True)

# model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3)
# args = TrainingArguments(
#   output_dir="out",
#   per_device_train_batch_size=16,
#   per_device_eval_batch_size=32,
#   evaluation_strategy="epoch",
#   num_train_epochs=3,
#   save_total_limit=2,
#   logging_steps=50,
#   load_best_model_at_end=True
# )
# def compute_metrics(eval_pred):
#     preds, labels = eval_pred
#     preds = np.argmax(preds, axis=1)
#     import sklearn.metrics as m
#     return {"f1_macro": m.f1_score(labels, preds, average="macro"),
#             "accuracy": m.accuracy_score(labels, preds)}

# trainer = Trainer(model=model, args=args, train_dataset=tokenized["train"], eval_dataset=tokenized["validation"],
#                   compute_metrics=compute_metrics)
# trainer.train()
# trainer.save_model("transformer_model")



# fine_tune_transformer.py
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import joblib
import torch

# Load dataset
df = pd.read_csv("reply_classification_dataset.csv")

# Encode labels
label2id = {"negative": 0, "neutral": 1, "positive": 2}
id2label = {v: k for k, v in label2id.items()}
df["label"] = df["label"].map(label2id)

# Split
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])

# Convert to Hugging Face dataset
train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

# Tokenizer
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

def preprocess(batch):
    return tokenizer(batch["reply"], truncation=True, padding="max_length", max_length=128)

train_dataset = train_dataset.map(preprocess, batched=True)
test_dataset = test_dataset.map(preprocess, batched=True)

train_dataset = train_dataset.rename_column("label", "labels")
test_dataset = test_dataset.rename_column("label", "labels")

train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
test_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# Model
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=3,
    id2label=id2label,
    label2id=label2id
)

# Training
training_args = TrainingArguments(
    output_dir="./results",
    do_eval=True,               
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=10,
    save_total_limit=1,
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer,
)

trainer.train()

# Save model + tokenizer together
model.save_pretrained("./svaraai_pipeline")
tokenizer.save_pretrained("./svaraai_pipeline")

# Save path reference
joblib.dump("./svaraai_pipeline", "svaraai_pipeline.joblib")

print("✅ Transformer model saved as svaraai_pipeline.joblib (with model files in ./svaraai_pipeline/)")

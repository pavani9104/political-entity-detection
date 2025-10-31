from transformers import BertTokenizerFast, BertForTokenClassification, Trainer, TrainingArguments, DataCollatorForTokenClassification
import torch, json , os

# 1️⃣ Load saved model and tokenizer
model_path = Path("political-bert")
tokenizer = BertTokenizerFast.from_pretrained(model_path)
model = BertForTokenClassification.from_pretrained(model_path)

# 2️⃣ Load new training data
new_train_data = []
with open("political.jsonl", "r", encoding="utf-8") as f:
    for i, line in enumerate(f, 1):
        try:
            new_train_data.append(json.loads(line.strip().rstrip(',')))
        except json.JSONDecodeError as e:
            print(f"Error in line {i}: {e}")

# 3️⃣ Tokenize and align new data (reuse your previous function)
def tokenize_and_align_labels(example):
    sentence = example["sentence"]
    entities = example["entities"]
    tokens = tokenizer(sentence, return_offsets_mapping=True, truncation=True)
    offsets = tokens["offset_mapping"]
    labels = ["O"] * len(tokens["input_ids"])

    for ent in entities:
        ent_text = ent["text"]
        ent_label = ent["label"]
        start_char = sentence.find(ent_text)
        if start_char == -1:
            continue
        end_char = start_char + len(ent_text)
        token_indices = []
        for i, (start, end) in enumerate(offsets):
            if start == 0 and end == 0:
                continue
            if not (end <= start_char or start >= end_char):
                token_indices.append(i)
        if token_indices:
            labels[token_indices[0]] = "B-" + ent_label
            for ti in token_indices[1:]:
                labels[ti] = "I-" + ent_label

    label2id = model.config.label2id
    labels_ids = [label2id.get(l, label2id["O"]) for l in labels]
    return {"input_ids": tokens["input_ids"],
            "attention_mask": tokens["attention_mask"],
            "labels": labels_ids}

tokenized_new_data = [tokenize_and_align_labels(d) for d in new_train_data]

class NewDataset(torch.utils.data.Dataset):
    def __init__(self, encodings): self.encodings = encodings
    def __getitem__(self, idx): return {k: torch.tensor(v) for k, v in self.encodings[idx].items()}
    def __len__(self): return len(self.encodings)

new_dataset = NewDataset(tokenized_new_data)

# 4️⃣ Continue training
training_args = TrainingArguments(
    output_dir="./results_continue",
    learning_rate=5e-5,
    per_device_train_batch_size=2,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_dir="./logs",
    save_strategy="epoch",
    report_to=[]
)

data_collator = DataCollatorForTokenClassification(tokenizer)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=new_dataset,
    data_collator=data_collator
)

trainer.train()

# 5️⃣ Save again
model.save_pretrained("./political-bert")
tokenizer.save_pretrained("./political-bert")

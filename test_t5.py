from transformers import T5Tokenizer, T5ForConditionalGeneration

model_name = "google-t5/t5-base"

tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

text = "explain: What is Java?"

inputs = tokenizer(text, return_tensors="pt")

outputs = model.generate(
    **inputs,
    max_length=50
)

answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("T5 Answer:")
print(answer)
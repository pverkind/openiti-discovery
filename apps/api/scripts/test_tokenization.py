# run using this command: 
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
tokenizer = model.tokenizer

# Inspect vocab size
print("Vocab size:", tokenizer.vocab_size)


text = "خليفة الملك نهر ابابيل قال قالت رسول"

for word in text.split():
    print("Word:", word)
    # Check how a specific string is tokenized
    tokens = tokenizer.tokenize(word)
    print("Tokens:", tokens)

    # Look up a specific token
    print("Encoding:", tokenizer.encode(word))

print("text encoding:", tokenizer.encode(text))

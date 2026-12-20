
from llm.tokenizer import Tokenizer

text = "The cat chased the mouse"

tokenizer = Tokenizer()

tokenizer.fit(text)

print("Vocabulary:", tokenizer.vocab)
print("Encoded:", tokenizer.encode(text))
print("Decoded:", tokenizer.decode(tokenizer.encode(text)))
print("Vocabulary size:", tokenizer.vocab_size())


from llm.tokenizer import Tokenizer

tokenizer = Tokenizer(num_merges=100)

sample_text = "low lower lowest lowly"

tokenizer.fit(sample_text)

encoded = tokenizer.encode("lower lowest lowly")
decoded = tokenizer.decode(encoded)

print("Vocabulary size:", tokenizer.vocab_size())
print("Merges learned:", tokenizer.merges)
print("Encoded:", encoded)
print("Decoded:", decoded)

assert decoded == "lower lowest lowly"

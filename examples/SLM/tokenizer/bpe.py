from neurc.slm.tokenizer import BPETokenizer

with open("examples/SLM/embedding/input.txt", "r") as f:
    text = f.read()

tok = BPETokenizer(vocab_size=512)
tok.train(text)

encoded = tok.encode("All:\nWe know't, we know't.")
print(encoded, tok.decode(encoded))

tok.save("data/tokenizer")

tok = BPETokenizer(vocab_size=512)
tok.load("data/tokenizer")
encoded = tok.encode("All:\nWe know't, we know't.")
print(encoded, tok.decode(encoded))

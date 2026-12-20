from neurc.slm.tokenizer import BPETokenizer

with open("examples/SLM/embedding/input.txt", "r") as f:
    text = f.read()

tok = BPETokenizer(vocab_size=512)
tok.train(text[:50_000])
encoded = tok.encode("All:\nWe know't, we know't.")
print(encoded, tok.decode(encoded))

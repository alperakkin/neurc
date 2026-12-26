from neurc.slm.transformer import Transformer
from neurc.slm.tokenizer import BPETokenizer
from neurc.network import HyperParameters

with open("examples/inputs/special-tokens.txt", "r", encoding="utf-8") as f:
    text = f.read()

special_tokens = ["<tur>", "</tur>", "<eng>", "</eng>"]

tokenizer = BPETokenizer(vocab_size=512, special_tokens=special_tokens)

sample = "<tur>Merhaba dünya</tur><eng>Hello world</eng>"
encoded = tokenizer.encode(sample, show_progress=False)
print("Special token IDs:", tokenizer.special_tokens)
print("Encoded:", encoded)
print("Decode (keep tags):", tokenizer.decode(encoded, skip_special_tokens=False))
print("Decode (skip tags):", tokenizer.decode(encoded, skip_special_tokens=True))

hp = HyperParameters(
    batch_size=16,
    vocab_size=512,
    context_len=32,
    embed_dim=16,
    number_of_threads=4,
    attention_heads=4,
    learning_rate=0.003,
    max_new_tokens=20
)

transformer = Transformer("data/neurc-slm-0.5M", tokenizer=tokenizer, hyper_parameters=hp)
transformer.train(text=text, epochs=300)
transformer.save()


loaded = Transformer.load_pretrained("data/neurc-slm-0.5M")
print("Loaded special tokens:", loaded.tokenizer.special_tokens)
print("Loaded encode:", loaded.tokenizer.encode("<tur>Hello</tur>", show_progress=False))
print(loaded.generate("<tur>Bilmiyorum.</tur>"))

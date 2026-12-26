from neurc.slm.transformer import Transformer
from neurc.slm.tokenizer import BPETokenizer
from neurc.network import HyperParameters


with open("examples/SLM/embedding/input.txt", "r") as f:
    text = f.read()


hp = HyperParameters(
    batch_size=16,
    vocab_size=512,
    context_len=32,
    embed_dim=16,
    number_of_threads=4,
    attention_heads=4,
    learning_rate=0.003

)

transformer = Transformer("data/neurc-slm-0.5M", hyper_parameters=hp)
transformer.train(text=text, epochs=5)
transformer.save()

# transformer = Transformer.load_pretrained("data/neurc-slm-0.5M")
print(transformer.generate("Hello"))

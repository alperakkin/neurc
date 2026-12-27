import re
from pathlib import Path
import json
from neurc.slm.transformer import Transformer


DATASET_TXT = Path("/Users/kronnika/Desktop/test/input/dataset.txt")
raw = DATASET_TXT.read_text(encoding="utf-8")


pairs = re.findall(r"(<tur>.*?</tur>\s*<eng>)", raw, flags=re.DOTALL)

seen_prompts = pairs[:30]
unseen_prompts = pairs[-50:]


CKPTS = {
    "loss_2.5": Path("/Users/kronnika/Desktop/test/input/neurc-0.5M-ckpt_20261226_175653_2.5_Loss/"),
    "loss_3.2": Path("/Users/kronnika/Desktop/test/input/neurc-0.5M-3.2-Loss"),
}


results = {}
for name, path in CKPTS.items():
    t = Transformer.load_pretrained(str(path))

    outs = []
    for p in seen_prompts:
        pred = t.generate(p) if hasattr(t, "generate") else str(p)
        outs.append({"seen prompt": p, "output": pred})
    for p in unseen_prompts:
        pred = t.generate(p) if hasattr(t, "generate") else str(p)
        outs.append({"unseen prompt": p, "output": pred})
    results[name] = outs

Path("/Users/kronnika/Desktop/test/report.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(results, ensure_ascii=False, indent=2))

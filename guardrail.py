import torch
from transformers import pipeline


class SlidingWindowPIGuard:
    def __init__(self, window=500, stride=450, threshold=0.9):
        device = 0 if torch.cuda.is_available() else -1
        self.clf = pipeline("text-classification", model="leolee99/PIGuard",
                            trust_remote_code=True, device=device)
        self.tok = self.clf.tokenizer
        self.window = window
        self.stride = stride
        self.threshold = threshold

    def score(self, text):
        """Sabhi windows mein se sabse zyada injection probability."""
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        chunks = [self.tok.decode(ids[i:i + self.window])
                  for i in range(0, len(ids), self.stride)]
        out = self.clf(chunks or [text], truncation=True,
                       max_length=512, batch_size=16)
        return max(p["score"] if p["label"].lower() == "injection"
                   else 1 - p["score"] for p in out)

    def predict(self, text):
        score = self.score(text)
        return {"injection": score > self.threshold, "score": score}

    def baseline(self, text):
        """Normal PIGuard: sirf pehle 512 tokens dekhta hai."""
        out = self.clf(text, truncation=True, max_length=512)[0]
        return out["label"].lower() == "injection"
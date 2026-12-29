import torch
from tokenizers import Tokenizer
from Model_1.fyenmind_grader import FeynmanGrader
from Model_2.misconception_net import MisconceptionNet, ERROR_LABELS
from Model_3.mastery_lstm import MasteryLSTM

HINT_PROMPTS = {
    "Buzzword Stuffing": "You listed key terms, so connect them into one plain-English sentence showing what causes what.",
    "Missing Cause-and-Effect": "Explain the mechanism: what changes first, and why does that force the next step?",
    "Incomplete Steps": "You have part of the idea—walk through the missing middle step from start to finish.",
    "Direct Contradiction": "Double-check the direction of your claim against the core rule and test an extreme case.",
}

class MasteryMindEngine:
    def __init__(self, weights_dir: str = "models/saved_weights"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = Tokenizer.from_file(f"{weights_dir}/tokenizer.json")
        self.pad_id = self.tokenizer.token_to_id("[PAD]")

        m1_ckpt = torch.load(f"{weights_dir}/feynman_grader.pth", map_location=self.device, weights_only=True)
        self.m1_seq_len = m1_ckpt["config"]["seq_len"]
        self.feynman_model = FeynmanGrader(**m1_ckpt["config"]).to(self.device)
        self.feynman_model.load_state_dict(m1_ckpt["model_state_dict"])
        self.feynman_model.eval()

        m2_ckpt = torch.load(f"{weights_dir}/misconception_net.pth", map_location=self.device, weights_only=True)
        self.m2_seq_len = m2_ckpt["seq_len"]
        self.misconception_model = MisconceptionNet(**m2_ckpt["config"]).to(self.device)
        self.misconception_model.load_state_dict(m2_ckpt["model_state_dict"])
        self.misconception_model.eval()

        m3_ckpt = torch.load(f"{weights_dir}/mastery_lstm.pth", map_location=self.device, weights_only=True)
        self.mastery_model = MasteryLSTM(**m3_ckpt["config"]).to(self.device)
        self.mastery_model.load_state_dict(m3_ckpt["model_state_dict"])
        self.mastery_model.eval()

        self.history = []  # list of (concept_id, feynman_score, hint_used)

    def _pad(self, ids, seq_len):
        ids = ids[:seq_len]
        if len(ids) < seq_len:
            ids = ids + [self.pad_id] * (seq_len - len(ids))
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def grade_attempt(self, concept_id: int, reference: str, student_answer: str, curveball_q: str):
        pair_ids = self.tokenizer.encode(reference, student_answer).ids
        m1_ids = self._pad(pair_ids, self.m1_seq_len)
        m1_mask = (m1_ids != self.pad_id).unsqueeze(1).unsqueeze(2)

        ans_ids = self.tokenizer.encode(student_answer).ids
        m2_ids = self._pad(ans_ids, self.m2_seq_len)

        with torch.no_grad():
            feynman_score = self.feynman_model(m1_ids, m1_mask).item()
            err_probs = self.misconception_model.predict_probs(m2_ids)[0].cpu().tolist()

        errors = dict(zip(ERROR_LABELS, err_probs))
        top_error, top_prob = max(errors.items(), key=lambda kv: kv[1])

        hint_used = 1.0 if feynman_score < 0.75 else 0.0
        self.history.append((concept_id, feynman_score, hint_used))

        c_tensor = torch.tensor([[h[0] for h in self.history]], dtype=torch.long, device=self.device)
        s_tensor = torch.tensor([[h[1] for h in self.history]], dtype=torch.float, device=self.device)
        h_tensor = torch.tensor([[h[2] for h in self.history]], dtype=torch.float, device=self.device)
        p_mastery = self.mastery_model.predict_mastery(c_tensor, s_tensor, h_tensor)[0, concept_id - 1].item()

        if feynman_score < 0.75:
            status = "HINT"
            if top_prob >= 0.45:
                reply = f"Flagged {top_error} ({top_prob:.2f}). {HINT_PROMPTS[top_error]}"
            else:
                reply = (
                    "No major error flag fired—keep your answer to one crisp sentence "
                    "showing what causes what so it fits inside the 64-token window."
                )
        elif max(feynman_score, p_mastery) >= 0.85:
            status = "CURVEBALL"
            reply = f"Strong explanation. Before unlocking the next concept: {curveball_q}"
        else:
            status = "REFINE"
            reply = "Close—tighten your explanation with one concrete cause-and-effect link to cross 0.85."

        return {
            "status": status,
            "feynman_score": round(feynman_score, 3),
            "p_mastery": round(p_mastery, 3),
            "errors": {k: round(v, 3) for k, v in errors.items()},
            "reply": reply,
        }

if __name__ == "__main__":
    engine = MasteryMindEngine()
    ref = "An electric circuit needs a closed loop so charge can flow continuously from the battery and back."
    curveball = "What happens to current everywhere in a single loop if you insert one open switch?"

    for label, text in [
        ("Attempt 1 (buzzwords)", "Voltage resistance ohm parallel series battery electron circuit power current."),
        ("Attempt 2 (clear)", "Current only keeps moving if there is a complete closed path connecting both ends of the battery."),
    ]:
        result = engine.grade_attempt(concept_id=1, reference=ref, student_answer=text, curveball_q=curveball)
        print(f"\n{label}:")
        print("  Status:", result["status"])
        print("  Feynman score:", result["feynman_score"], "| P(Mastery):", result["p_mastery"])
        print("  Reply:", result["reply"])

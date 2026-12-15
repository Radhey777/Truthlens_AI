"""Claim verifier: multilingual encoder fine-tuned as (claim, evidence) -> SUPPORTS / REFUTES / NOT_ENOUGH_INFO.

Backbone: xlm-roberta-base (default) or google/muril-base-cased. These are general pretrained
language models (feature extractors); the classification head and all task weights are
trained by us. Designed for a Colab T4: fp16, grad accumulation, checkpoint every epoch to
Drive, resume from the latest checkpoint.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..utils import LOG, get_device, save_json, set_seed

LABELS = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
L2I = {l: i for i, l in enumerate(LABELS)}


def build_input(claim: str, evidence: list[str], metadata: str | None = None) -> tuple[str, str]:
    """Text pair: (claim [+ metadata], evidence joined with separators)."""
    a = claim if not metadata else f"{claim} </s> {metadata}"
    b = " </s> ".join(e for e in evidence if e) or "no evidence"
    return a, b


class ClaimVerifier:
    def __init__(self, model_name: str = "xlm-roberta-base", max_length: int = 384, ckpt_dir: str | Path | None = None):
        self.model_name, self.max_length = model_name, max_length
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else None
        self.device = get_device()
        self.tok = None
        self.model = None

    def _load(self, path_or_name: str | None = None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        src = path_or_name or self.model_name
        self.tok = AutoTokenizer.from_pretrained(src)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            src, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I
        ).float().to(self.device)  # .float(): checkpoints may be stored in fp16 to halve the download size
        from ..utils import keep_in_ram

        keep_in_ram(self.model)

    @classmethod
    def from_checkpoint(cls, ckpt: str | Path, max_length: int = 384) -> "ClaimVerifier":
        v = cls(model_name=str(ckpt), max_length=max_length)
        v._load(str(ckpt))
        v.model.eval()
        return v

    def _encode(self, pairs: list[tuple[str, str]]):
        return self.tok(
            [a for a, _ in pairs], [b for _, b in pairs], truncation="longest_first",  # only_second crashes when claim+metadata > max_length
            max_length=self.max_length, padding=True, return_tensors="pt",
        )

    def train(self, train_pairs, train_labels, dev_pairs=None, dev_labels=None, epochs: int = 3, lr: float = 2e-5,
              batch_size: int = 16, grad_accum: int = 2, warmup: float = 0.06, weight_decay: float = 0.01,
              class_weights: bool = True, seed: int = 42, fp16: bool = True):
        import torch
        from torch.utils.data import DataLoader
        from transformers import get_linear_schedule_with_warmup

        set_seed(seed)
        resume = self._latest_ckpt()
        self._load(str(resume) if resume else None)
        start_epoch = 0
        state = {}
        if resume:
            st = resume / "trainer_state.pt"
            if st.exists():
                state = torch.load(st, map_location="cpu", weights_only=False)
                start_epoch = state.get("epoch", -1) + 1
            LOG.info("Resuming from %s (next epoch %d)", resume, start_epoch)

        y = np.array([L2I[l] for l in train_labels])
        w = None
        if class_weights:
            cnt = np.bincount(y, minlength=len(LABELS)).astype(float)
            w = torch.tensor(cnt.sum() / (len(LABELS) * np.maximum(cnt, 1)), dtype=torch.float, device=self.device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=w)
        idx = list(range(len(train_pairs)))
        g = torch.Generator().manual_seed(seed)
        loader = DataLoader(idx, batch_size=batch_size, shuffle=True, generator=g)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        total = math.ceil(len(loader) / grad_accum) * epochs
        sched = get_linear_schedule_with_warmup(opt, int(warmup * total), total)
        use_amp = fp16 and self.device == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        if state.get("opt"):
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
        history = state.get("history", [])
        best = state.get("best_f1", -1.0)
        for ep in range(start_epoch, epochs):
            self.model.train()
            run = 0.0
            t0 = __import__("time").time()
            for step, b in enumerate(loader):
                enc = self._encode([train_pairs[i] for i in b]).to(self.device)
                yt = torch.tensor(y[b.numpy()], device=self.device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = self.model(**enc).logits
                    loss = loss_fn(logits.float(), yt) / grad_accum
                scaler.scale(loss).backward()
                run += loss.item() * grad_accum
                if (step + 1) % grad_accum == 0 or step + 1 == len(loader):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                if step % 50 == 0 or step + 1 == len(loader):
                    el = __import__("time").time() - t0
                    eta = el / (step + 1) * (len(loader) - step - 1)
                    print(f"epoch {ep + 1}/{epochs} | step {step + 1}/{len(loader)} ({100 * (step + 1) / len(loader):.1f}%) "
                          f"| loss {run / (step + 1):.4f} | elapsed {el / 60:.1f} min | epoch ETA {eta / 60:.1f} min", flush=True)
            rec = {"epoch": ep, "train_loss": run / len(loader)}
            if dev_pairs is not None:
                from ..eval.metrics import classification_metrics

                probs = self.predict_proba(dev_pairs)
                m = classification_metrics([L2I[l] for l in dev_labels], probs.argmax(1), probs, labels=LABELS)
                rec.update({"dev_macro_f1": m["macro_f1"], "dev_acc": m["accuracy"]})
                if m["macro_f1"] > best:
                    best = m["macro_f1"]
                    self._save(self.ckpt_dir / "best") if self.ckpt_dir else None
            history.append(rec)
            rec["epoch_minutes"] = round((__import__("time").time() - t0) / 60, 1)
            LOG.info("epoch summary %s", rec)
            if self.ckpt_dir:
                d = self.ckpt_dir / f"epoch-{ep}"
                self._save(d)
                torch.save({"epoch": ep, "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "history": history, "best_f1": best}, d / "trainer_state.pt")
                save_json(history, self.ckpt_dir / "history.json")
        return history

    def _latest_ckpt(self):
        if not self.ckpt_dir or not self.ckpt_dir.exists():
            return None
        eps = sorted(self.ckpt_dir.glob("epoch-*"), key=lambda p: int(p.name.split("-")[1]))
        return eps[-1] if eps else None

    def _save(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(d)
        self.tok.save_pretrained(d)

    def predict_proba(self, pairs: list[tuple[str, str]], batch_size: int = 64) -> np.ndarray:
        import torch

        if self.model is None:
            raise RuntimeError("model not loaded; train() or from_checkpoint() first")
        self.model.eval()
        out = []
        with torch.no_grad():
            nb = (len(pairs) + batch_size - 1) // batch_size
            for i in range(0, len(pairs), batch_size):
                if nb > 20 and (i // batch_size) % 20 == 0:
                    print(f"  evaluating: batch {i // batch_size + 1}/{nb} ({100 * i / len(pairs):.0f}%)", flush=True)
                enc = self._encode(pairs[i : i + batch_size]).to(self.device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                    logits = self.model(**enc).logits.float()
                out.append(torch.softmax(logits, -1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(LABELS)))

    def verify(self, claim: str, evidence: list[str]) -> dict:
        p = self.predict_proba([build_input(claim, evidence)])[0]
        return {l: float(p[i]) for i, l in enumerate(LABELS)}

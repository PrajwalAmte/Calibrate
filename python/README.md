# calibrate-hook

The training hook of [calibrate](https://github.com/PrajwalAmte/Calibrate): with
three lines in a training loop, `calibrate watch` reports **measured** MFU, step
times and data wait instead of estimates.

You do not need it for `calibrate run -- python train.py`, which instruments PyTorch
by itself. Install it to add the calls below:

```bash
pip install ./python        # from a calibrate checkout
```

```python
import calibrate_hook

hook = calibrate_hook.start(model=model, seq_len=2048)   # mode="lora" for LoRA
for batch in loader:
    with hook.step(tokens=int(batch["attention_mask"].sum()), samples=len(batch["input_ids"])):
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
```

Hugging Face Trainer:

```python
from calibrate_hook.integrations import hf_callback
trainer = Trainer(..., callbacks=[hf_callback(seq_len=2048)],
                  args=TrainingArguments(..., include_num_input_tokens_seen=True))
```

Lightning:

```python
from calibrate_hook.integrations import lightning_callback
trainer = L.Trainer(callbacks=[lightning_callback(tokens_fn=lambda b: int(b["attention_mask"].sum()))])
```

The [full guide](https://github.com/PrajwalAmte/Calibrate/blob/main/docs/hook.md)
covers checkpoints, synchronisation, jobs with several processes and the protocol.

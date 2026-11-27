"""Fake training run emitting HF-Trainer-style log lines, for demos and tests."""

import random
import sys
import time

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 20
loss = 2.0
for step in range(1, steps + 1):
    loss *= random.uniform(0.92, 0.99)
    print({"loss": round(loss, 4), "grad_norm": round(random.uniform(0.3, 1.2), 3),
           "learning_rate": 2e-5, "epoch": round(step / steps, 2), "step": step}, flush=True)
    time.sleep(0.5)
print("training complete")

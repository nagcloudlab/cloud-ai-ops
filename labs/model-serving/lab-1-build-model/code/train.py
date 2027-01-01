"""Lab 1: train the NBank fraud model (a small neural network) and save it as an ONNX file.
Usage:  python train.py v1    (1 neuron)
        python train.py v2    (2 hidden layers)"""
import hashlib, json, os, sys, warnings
import onnx, pandas as pd
import torch
from torch import nn

warnings.filterwarnings("ignore")
VERSION = sys.argv[1] if len(sys.argv) > 1 else "v1"
FEATURES = ["amount", "account_age_days", "new_location", "hour", "txns_last_hour", "new_payee"]
EPOCHS, BATCH, LR, SEED, THRESHOLD = 60, 512, 0.01, 0, 0.5
torch.manual_seed(SEED)                                # repeatable results

# 1. Prepare the data: features (X) and label (y) as tensors
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

def prepare(df):
    x = df[FEATURES].astype("float32").copy()
    x["amount"] = x["amount"].clip(lower=1).apply("log10")     # ₹100 → 2, ₹10,000 → 4
    y = torch.tensor(df["is_fraud"].values, dtype=torch.float32).unsqueeze(1)
    return torch.tensor(x.values), y

x_train, y_train = prepare(train)
x_test, y_test = prepare(test)

# 2. Define the model
class FraudModel(nn.Module):
    def __init__(self, layers, mean, std):
        super().__init__()
        self.register_buffer("mean", mean)             # scaling is saved inside the model
        self.register_buffer("std", std)
        self.layers = layers
    def forward(self, x):
        return torch.sigmoid(self.layers((x - self.mean) / self.std))   # score 0..1

if VERSION == "v1":
    layers = nn.Linear(6, 1)                           # one neuron
else:
    layers = nn.Sequential(nn.Linear(6, 32), nn.ReLU(),
                           nn.Linear(32, 16), nn.ReLU(),
                           nn.Linear(16, 1))

model = FraudModel(layers, x_train.mean(0), x_train.std(0))
params = sum(p.numel() for p in model.parameters())
print(f"model {VERSION}: {params} parameters")

# 3. Train: guess, compare, adjust, repeat
loss_fn = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
for epoch in range(1, EPOCHS + 1):
    order = torch.randperm(len(x_train))               # shuffle the rows every epoch
    total = 0.0
    for i in range(0, len(x_train), BATCH):            # 512 rows at a time
        rows = order[i:i + BATCH]
        guess = model(x_train[rows])
        loss = loss_fn(guess, y_train[rows])           # how wrong?
        optimizer.zero_grad()
        loss.backward()                                # which way to nudge each number
        optimizer.step()                               # nudge them
        total += loss.item() * len(rows)
    if epoch % 10 == 0:
        print(f"epoch {epoch:2d}   average loss {total / len(x_train):.4f}")

# 4. Test on rows the model never saw
model.eval()
with torch.no_grad():
    scores = model(x_test)
flagged = scores >= THRESHOLD
caught = int((flagged & (y_test == 1)).sum())
missed = int((~flagged & (y_test == 1)).sum())
false_alarms = int((flagged & (y_test == 0)).sum())
recall = caught / (caught + missed)
precision = caught / max(caught + false_alarms, 1)
print(f"test:  caught {caught} of {caught + missed} fraud   false alarms {false_alarms}")
print(f"       recall {recall:.0%}   precision {precision:.0%}")

# 5. Save as ONNX: raw payment details in, fraud score out, version stamped inside
os.makedirs("models", exist_ok=True)
path = f"models/fraud_{VERSION}.onnx"
torch.onnx.export(model, x_test[:1], path, input_names=["features"], output_names=["score"],
                  dynamic_axes={"features": {0: "batch"}, "score": {0: "batch"}},
                  opset_version=18, dynamo=False)
m = onnx.load(path)
onnx.helper.set_model_props(m, {"model_version": VERSION, "threshold": str(THRESHOLD),
                                "inputs": ",".join(FEATURES)})
onnx.save(m, path)

# 6. Write the model card
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
card = {"name": "nbank-fraud", "version": VERSION, "parameters": params,
        "inputs": FEATURES, "output": "fraud score 0-1", "threshold": THRESHOLD,
        "test": {"recall": round(recall, 3), "precision": round(precision, 3),
                 "caught": caught, "missed": missed, "false_alarms": false_alarms},
        "training": {"epochs": EPOCHS, "batch": BATCH, "learning_rate": LR, "seed": SEED},
        "framework": {"torch": torch.__version__.split("+")[0], "onnx": onnx.__version__, "opset": 18},
        "trained_on": {"file": "data/train.csv", "sha256": sha("data/train.csv")},
        "tested_on": {"file": "data/test.csv", "sha256": sha("data/test.csv")},
        "model_sha256": sha(path)}
json.dump(card, open(f"models/fraud_{VERSION}.json", "w"), indent=2)
print(f"saved {path}")

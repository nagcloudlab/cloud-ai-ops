"""Lab 1: generate synthetic NBank card transactions (no real data)."""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 20_000

amount = np.round(rng.lognormal(mean=7.5, sigma=1.1, size=N), 2)          # rupees
account_age_days = rng.integers(1, 3650, size=N)
new_location = rng.binomial(1, 0.10, size=N)
hour = rng.integers(0, 24, size=N)
txns_last_hour = rng.poisson(1.2, size=N)
new_payee = rng.binomial(1, 0.15, size=N)

# Fraud is more likely when several risk signals appear together.
night = ((hour <= 5) | (hour >= 23)).astype(int)
young = (account_age_days < 180).astype(int)
risk = (-7.5
        + 1.2 * np.log10(amount / 1000 + 1)
        + 0.8 * new_location + 0.5 * new_payee + 0.3 * txns_last_hour
        + 7.0 * (night & new_location)      # strong when signals combine
        + 7.0 * (young & new_payee))
is_fraud = rng.binomial(1, 1 / (1 + np.exp(-risk)))

df = pd.DataFrame({
    "amount": amount, "account_age_days": account_age_days, "new_location": new_location,
    "hour": hour, "txns_last_hour": txns_last_hour, "new_payee": new_payee, "is_fraud": is_fraud,
})

test = df.sample(frac=0.2, random_state=7)
train = df.drop(test.index)
os.makedirs("data", exist_ok=True)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

print(f"rows: {len(df):,}  train: {len(train):,}  test: {len(test):,}")
print(f"fraud rate: {df.is_fraud.mean():.1%}  ({df.is_fraud.sum():,} fraud rows)")

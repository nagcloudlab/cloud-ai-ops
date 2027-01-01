"""Lab 1: look at the data before any model sees it."""
import pandas as pd

df = pd.read_csv("data/train.csv")

print("First 5 transactions:")
print(df.head().to_string(index=False))

print(f"\nRows: {len(df):,}   Fraud: {df.is_fraud.sum():,} ({df.is_fraud.mean():.1%})")

print("\nFraud rate by signal:")
night = (df.hour <= 5) | (df.hour >= 23)
signals = {
    "all transactions": df.is_fraud,
    "new location": df[df.new_location == 1].is_fraud,
    "new payee": df[df.new_payee == 1].is_fraud,
    "night + new location": df[night & (df.new_location == 1)].is_fraud,
    "new account + new payee": df[(df.account_age_days < 180) & (df.new_payee == 1)].is_fraud,
}
for name, s in signals.items():
    print(f"  {name:<24} {s.mean():6.1%}   ({len(s):,} rows)")

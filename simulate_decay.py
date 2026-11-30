"""
Packet energy decay under the governing recurrence.
Run: python simulate_decay.py
"""

lambda_ = 0.9
print("Packet energy remaining (lambda = 0.9)")
print("A deposit retains lambda^n of its energy after n steps.\n")

for n in [1, 5, 7, 10, 15, 20]:
    e = lambda_ ** n
    print(f"  after {n:2d} steps: {e:.3f} ({e*100:.1f}%)")

print("\nHalf-life ≈ 6.6 steps (0.9**6.6 ≈ 0.5)")
print("After 10 steps a deposit still holds more than one-third of its energy.")
print("It can outvote a single fresh write. The past has a seat at the table.")

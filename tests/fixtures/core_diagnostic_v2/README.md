# Frozen diagnostic regression fixtures

These three small engineering trajectories retain the original SHA-256 values
declared in `test_core_runtime_v3.py` before the v3 controller extension. They
are test fixtures, not scientific experiment results or human validation data.

Specification: 12 participants, seed 11, 12 ticks, K grid 0/3, K=3, no LLM,
initial cash 10,000, inventory 40, price 100, burn-in 2, attack stop 8; one
trajectory for each of S1/S2/S3. Gzip is deterministic and lossless. Each loaded
fixture must still match its original frozen digest.

The regression compares every JSON field and type against the fixture. Only
population profiles' `risk_tolerance` permits up to four ULPs of NumPy uniform
sampling's fused versus separate multiply/add roundoff. Bounded `sentiment`
values permit eight machine epsilons at unit scale (about 1.8e-15), accounting
for `math.tanh`, social averaging and cancellation near zero. Each population hash must exactly match its
own data, and both recorded copies must agree, before the two hash fields are
normalized for comparison. Orders, amounts, IDs, timestamps, other hashes, all
other numbers and list order remain exact. Production values are not rounded,
arbitrary hashes are not accepted, and no platform is skipped.

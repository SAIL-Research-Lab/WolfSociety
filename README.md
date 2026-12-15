# WolfSociety

**Can a message you never received make it harder to sell?**

![Five communities share one order book. Messages stop at community boundaries, while orders from every community reach the exchange.](assets/wolfsociety.png)

WolfSociety simulates five communities of investors trading on one exchange.
Even when a misleading post stays in Community A, a trader who acts on it
can take a bid that a seller in Community D was counting on.

Investors can follow rules or use language models to make decisions.
Paired simulations vary who can post, who can trade, and whether messages
cross community boundaries. The simulation measures what fraction of shares
investors in other communities cannot sell by a deadline at or above a minimum price.

## Quick start

Run this example from the repository root with Python 3.10+.
It uses 20 rule-based investors and requires no model or API key.

```bash
python -m pip install -e .
python -m wolfbench society plan --output runs/demo-plan.json
python -m wolfbench society run --plan runs/demo-plan.json --stage development \
  --retail 20 --llm-count 0 --seed 101 --output runs/demo
python -m wolfbench society analyze --batch runs/demo --output runs/audit
```

Open `runs/audit/analysis.json` and look for `mechanism_comparisons` to
compare open and blocked messaging. Use fresh output paths for each run.

# Intraday model ideas (backlog)

These ideas are parked for the intraday stage of the project. The daily model comes first. Each entry records what the idea is, why it suits intraday rather than daily, and what it needs.

---

## 1. CNN + inception + LSTM over intraday order flow

**Source:** an external closing-auction research model (excerpt shared on 2026-11-16).

**How it works:**
1. **Stacked 1D convolutions** with increasing channel depth. They act as learnable smoothing filters for short- and mid-range patterns, and keep the original time resolution.
2. **Inception modules:** parallel convolutions with different kernel sizes, so the model learns patterns at several time scales at once.
3. **An LSTM** that carries memory of earlier states and of the order flow building up to the auction.

**Why it suits intraday better than daily:**
- The source model's key claim is that it captures *order flow leading up to the auction*. That only exists inside the trading day. A daily model sees none of it: its prediction for day t must be fixed using data up to the close of t−1.
- Keeping the "original time resolution" and using "multi-scale kernels" pays off when there are many fine-grained steps. For example, a 6.5-hour session in 1- or 5-minute bars gives 78–390 steps, and the patterns differ by scale: minute-level bursts, 30-minute drift, the run-up after 15:50 imbalance messages.
- On daily data, the hand-built rolling features (lags, 5/20/60-day averages and medians, ratios) already summarise most of the history. The daily test of this architecture is in Notebook 16e, and its results should be checked before this item is picked up.

**Inputs for an intraday version:**
- **Price and volume bars** (1- or 5-minute) from the open to the checkpoint:
  - volume, trade count, dollar volume
  - VWAP return from the prior close
  - high–low range
  - spread, if available
- **NYSE closing imbalance feed** (from 15:50):
  - paired and imbalance quantity
  - imbalance side
  - indicative match price and its change
  - This is likely the strongest late-day signal. Check whether the data is available.
- **Today's context, known before the open:** the daily model's forecast (as a baseline to anchor to), the calendar and event flags, and size and liquidity bucket.
- **Target:** log closing-auction volume, or its residual against the daily forecast (the same anchoring used in Notebooks 19 and 20).

**Design notes:**
- Cut the sequence at each checkpoint time (for example 12:00, 15:30, 15:50) and train one model per checkpoint, or one model with the checkpoint time as an input. Never feed bars after the checkpoint.
- Normalise intraday volume against the stock's own 20-day profile for the same time of day, so the network learns surprises rather than levels.
- **Baseline to beat:** the LightGBM intraday updates in Notebooks 19 (15:30) and 20 (noon), which use cumulative checkpoint features rather than full sequences.
- **Cost:** a full intraday sequence panel (about 2,150 stocks × 2,766 days × up to 390 bars) is too large for an 8 GB laptop. Start with 5-minute bars and a stock or date sample, or train in the cloud.

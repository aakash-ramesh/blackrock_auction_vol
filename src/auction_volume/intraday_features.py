"""Feature contract shared by the annual 15:30 update and sprint harness."""

import json
from auction_volume.paths import PROJECT_ROOT as ROOT

SEED = 20261018

DAILY_FEATURES=json.loads((ROOT / "outputs/eda/09_global_finalists/frozen_global_benchmark.json").read_text())["features"]
INTRADAY_FEATURES=["cp_cum_volume","cp_cum_dollar_volume","cp_cum_trade_count","cp_recent_30m_volume",
                   "cp_vwap","cp_recent_30m_volume_share","cp_volume_to_adv20","cp_volume_surprise20",
                   "cp_trade_count_surprise20","cp_vwap_return_prior_close"]
PRIOR_CHECKPOINT_FEATURES=["checkpoint_avg_volume20","checkpoint_avg_trades20","ratio20_auction_to_checkpoint","lag1_price"]
CONTROL_FEATURES=DAILY_FEATURES+["log_daily_forecast"]+PRIOR_CHECKPOINT_FEATURES
MODEL_FEATURES=CONTROL_FEATURES+INTRADAY_FEATURES

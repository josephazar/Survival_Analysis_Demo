"""One daily clock for two non-contractual retail panels."""

import numpy as np
import pandas as pd


def first_lapse(history, key, day, origin, end, window):
    """Integer days, close of business. A purchase wins ties on the trigger day.

    Start at the last purchase through origin. The next purchase either
    resets the clock in time or comes too late to avert the first lapse.
    A later return never rewrites an earlier event.
    """
    if end <= origin or window < 0:
        raise ValueError("Need positive follow-up and a nonnegative grace period")
    visits = history.loc[history[day] <= end, [key, day]].drop_duplicates()
    last = visits[visits[day] <= origin].groupby(key)[day].max()
    active = last[last >= origin - window].rename("last_pre_t0")
    future = visits[(visits[day] > origin) & visits[key].isin(active.index)]
    spells = pd.concat([active.rename(day).reset_index(), future]).sort_values([key, day])
    following = spells.groupby(key)[day].shift(-1)
    trigger = spells[day] + window + 1
    lapse = trigger.le(end) & (following.isna() | trigger.lt(following))
    first = trigger[lapse].groupby(spells.loc[lapse, key]).min().reindex(active.index)
    return pd.DataFrame({
        "last_pre_t0": active,
        "event_observed": first.notna().astype(int),
        "event_time": first.fillna(end).astype(int) - origin,
    }).reset_index()


def current_scores(history, key, day, end, window, predictions):
    """Current status is observed; future first-lapse risk is estimated only for actives."""
    visits = history.loc[history[day] <= end, [key, day]].drop_duplicates().sort_values([key, day])
    visits["returned"] = visits.groupby(key)[day].diff() > window + 1
    out = visits.groupby(key).agg(first_seen=(day, "min"), last_seen=(day, "max"),
                                   ever_reactivated=("returned", "max")).reset_index()
    out["days_since_last"] = end - out["last_seen"]
    out["active_today"] = out["days_since_last"] <= window
    if set(out.loc[out.active_today, key]) != set(predictions[key]):
        raise ValueError("Today's scoring population does not match the active population")
    survival = predictions[["S_30d", "S_60d", "S_90d", "S_180d"]].to_numpy()
    if not ((survival >= 0) & (survival <= 1)).all() or (np.diff(survival, axis=1) > 1e-10).any():
        raise ValueError("Missing or invalid active-customer survival curves")
    out = out.merge(predictions, on=key, how="left", validate="one_to_one")
    out["as_of"] = end
    out["window_days"] = window
    out["endpoint"] = "first_lapse"
    out["risk_30d"] = 1 - out["S_30d"]
    # Fixed illustrative policy. A risk score is not a treatment effect.
    out["review_queue"] = np.select(
        [~out.active_today, out.risk_30d >= 0.6, out.risk_30d >= 0.3],
        ["Dormant: reactivation study", "Priority review", "Watch"], default="Monitor")
    return out

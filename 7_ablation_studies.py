import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy.optimize import minimize, fsolve
from itertools import combinations
import pandas as pd
import warnings
import copy

# Suppress runtime warnings for a cleaner output
warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.float_format", "{:,.2f}".format)


class SimulationConfig:
    """A container for all simulation parameters."""

    N_MC_RUNS = 50  # Number of full simulation runs for stability
    N_SKUS = 3
    K_EPOCHS = 100
    LAMBDA = 10.0
    DELTA_MAX_PRICE_CHANGE = 0.50
    ETA_COMMISSION = 0.10
    RHO_SAFETY_FACTOR = 0.95  # Needed for Heuristic Policy

    SKU_NAMES = ["Milk", "Butter", "Bread"]
    INITIAL_INVENTORY = np.array([100, 80, 120])
    # Ensure expiry epochs are > 0 if used as divisor
    EXPIRY_EPOCHS = np.array([48, 150, 72])
    COSTS = np.array([2.0, 3.0, 1.5])
    SALVAGE_VALUES = np.array([-0.5, 0.5, 0.0])
    INITIAL_PRICES = np.array([3.5, 4.5, 2.8])

    ALPHAS_MEAN = np.array([2.5, 2.0, 2.2])
    BETAS_MEAN = np.array([1.5, 1.0, 1.2])
    GAMMA_MEAN = np.array([[0.0, 0.2, 0.5], [0.2, 0.0, 1.2], [0.5, 1.2, 0.0]])

    ALPHAS_STD = ALPHAS_MEAN * 0.10
    BETAS_STD = BETAS_MEAN * 0.10
    GAMMA_STD = np.abs(GAMMA_MEAN * 0.15)


def sample_new_config(base_config):
    """Creates a new config instance with parameters sampled from a distribution."""

    class SampledConfig:
        pass

    new_config = SampledConfig()
    new_config.ALPHAS = np.random.normal(
        base_config.ALPHAS_MEAN, base_config.ALPHAS_STD
    )
    new_config.BETAS = np.maximum(
        0.1, np.random.normal(base_config.BETAS_MEAN, base_config.BETAS_STD)
    )
    new_config.GAMMA = np.random.normal(base_config.GAMMA_MEAN, base_config.GAMMA_STD)
    np.fill_diagonal(new_config.GAMMA, 0)
    new_config.base = base_config  # Store base_config for non-sampled params
    return new_config


def get_all_baskets(n_skus):
    """Generates a list of all 2^N - 1 possible baskets."""
    sku_indices = list(range(n_skus))
    baskets = []
    for i in range(1, n_skus + 1):
        for combo in combinations(sku_indices, i):
            baskets.append(list(combo))
    return baskets


def calculate_basket_utilities(prices, available_skus_mask, config, base_config):
    """Calculates utilities for all available baskets using sampled parameters."""
    all_baskets = get_all_baskets(base_config.N_SKUS)
    basket_utilities = []
    valid_baskets_indices = []
    gamma_matrix = config.GAMMA  # Use sampled gamma

    for i, basket in enumerate(all_baskets):
        is_valid = all(available_skus_mask[item_idx] for item_idx in basket)
        if not is_valid:
            continue
        valid_baskets_indices.append(i)
        item_utility = sum(
            config.ALPHAS[idx] - config.BETAS[idx] * prices[idx] for idx in basket
        )
        interaction_utility = sum(
            gamma_matrix[i, j] for i, j in combinations(basket, 2)
        )
        basket_utilities.append(item_utility + interaction_utility)
    # Clip utilities before returning
    return np.clip(np.array(basket_utilities), -700, 700), valid_baskets_indices


def calculate_expected_demand(prices, available_skus_mask, config, base_config):
    """Calculates the expected demand D_i(p_t) for all items."""
    basket_utils, valid_basket_indices = calculate_basket_utilities(
        prices, available_skus_mask, config, base_config
    )
    if basket_utils.size == 0:
        return np.zeros(base_config.N_SKUS)

    try:
        exp_utils = np.exp(basket_utils)  # Utilities are already clipped
    except FloatingPointError:
        exp_utils = np.exp(np.clip(basket_utils, -700, 700))

    denominator = 1.0 + np.sum(exp_utils)
    if denominator <= 0 or np.isinf(denominator) or np.isnan(denominator):
        return np.zeros(base_config.N_SKUS)

    basket_probs = exp_utils / denominator
    expected_demand_per_arrival = np.zeros(base_config.N_SKUS)
    all_baskets = get_all_baskets(base_config.N_SKUS)
    valid_baskets = [all_baskets[i] for i in valid_basket_indices]

    for i, basket in enumerate(valid_baskets):
        for item_idx in basket:
            expected_demand_per_arrival[item_idx] += basket_probs[i]

    if np.any(np.isnan(expected_demand_per_arrival)) or np.any(
        np.isinf(expected_demand_per_arrival)
    ):
        return np.zeros(base_config.N_SKUS)

    return expected_demand_per_arrival * base_config.LAMBDA


def adp_based_policy(
    t, prev_prices, current_inventory, available_skus_mask, config, base_config
):
    """ADP-based Policy using Cost -> Salvage interpolation heuristic."""
    w_i_0 = base_config.COSTS
    s_i = base_config.SALVAGE_VALUES
    total_epochs = base_config.EXPIRY_EPOCHS
    safe_total_epochs = np.maximum(1, total_epochs)
    remaining_epochs_next = np.maximum(0, total_epochs - (t + 1))
    fraction_remaining = remaining_epochs_next / safe_total_epochs
    fraction_remaining = np.nan_to_num(fraction_remaining, nan=0.0)
    w_t_plus_1 = s_i + (w_i_0 - s_i) * fraction_remaining

    def objective(prices):
        prices = np.maximum(0, prices)
        expected_demand = calculate_expected_demand(
            prices, available_skus_mask, config, base_config
        )
        if np.any(np.isnan(expected_demand)) or np.any(np.isinf(expected_demand)):
            return 1e12  # Penalize bad demand calc

        profit_margin = (1 - base_config.ETA_COMMISSION) * prices - base_config.COSTS
        immediate_profit = np.sum(profit_margin * expected_demand * available_skus_mask)
        opportunity_cost = np.sum(w_t_plus_1 * expected_demand * available_skus_mask)

        if (
            np.isnan(immediate_profit)
            or np.isnan(opportunity_cost)
            or np.isinf(immediate_profit)
            or np.isinf(opportunity_cost)
        ):
            return 1e12
        total_value = immediate_profit - opportunity_cost
        return -total_value

    lower_bound = np.maximum(0, prev_prices - base_config.DELTA_MAX_PRICE_CHANGE)
    upper_bound = prev_prices + base_config.DELTA_MAX_PRICE_CHANGE
    bounds = list(zip(lower_bound, upper_bound))
    initial_guess = np.clip(prev_prices, lower_bound, upper_bound)

    final_prices = np.maximum(0, prev_prices)
    try:
        result = minimize(
            objective,
            initial_guess,
            method="SLSQP",
            bounds=bounds,
            options={"maxiter": 50},
        )  # Limit iterations
        if result.success and np.all(np.isfinite(result.x)):
            final_prices = np.maximum(0, result.x)
    except Exception:
        pass
    return final_prices


def heuristic_pricing_policy(
    t, prev_prices, current_inventory, available_skus_mask, config, base_config
):
    """Implements the Heuristic Policy (sell-down target)."""
    remaining_epochs = base_config.EXPIRY_EPOCHS - t
    tau = np.maximum(1, remaining_epochs)

    target_demand = np.zeros_like(current_inventory)
    active_mask = available_skus_mask & (tau > 0)
    rho = getattr(base_config, "RHO_SAFETY_FACTOR", 1.0)
    safe_tau = np.where(tau > 0, tau, 1)
    target_demand[active_mask] = (
        rho * current_inventory[active_mask] / safe_tau[active_mask]
    )

    def objective_function(prices):
        prices = np.maximum(0, prices)
        expected_demand = calculate_expected_demand(
            prices, available_skus_mask, config, base_config
        )
        if np.any(np.isnan(expected_demand)) or np.any(np.isinf(expected_demand)):
            return np.ones_like(prices) * 1e6
        error = (expected_demand - target_demand) * available_skus_mask
        return error  # fsolve finds roots

    initial_guess = np.clip(prev_prices, 0, None)
    unconstrained_prices = initial_guess
    try:
        unconstrained_prices_sol, infodict, ier, mesg = fsolve(
            objective_function, initial_guess, full_output=True
        )
        if ier == 1 and np.all(np.isfinite(unconstrained_prices_sol)):
            unconstrained_prices = unconstrained_prices_sol
    except Exception:
        pass

    lower_bound = np.maximum(0, prev_prices - base_config.DELTA_MAX_PRICE_CHANGE)
    upper_bound = prev_prices + base_config.DELTA_MAX_PRICE_CHANGE
    prices = np.clip(unconstrained_prices, lower_bound, upper_bound)
    return np.maximum(0, prices)


def myopic_pricing_policy(
    t, prev_prices, current_inventory, available_skus_mask, config, base_config
):
    """Implements the Myopic Policy."""

    def objective(prices):
        prices = np.maximum(0, prices)
        expected_demand = calculate_expected_demand(
            prices, available_skus_mask, config, base_config
        )
        if np.any(np.isnan(expected_demand)) or np.any(np.isinf(expected_demand)):
            return 1e12
        profit_margin = (1 - base_config.ETA_COMMISSION) * prices - base_config.COSTS
        immediate_profit = np.sum(profit_margin * expected_demand * available_skus_mask)
        if np.isnan(immediate_profit) or np.isinf(immediate_profit):
            return 1e12
        return -immediate_profit

    lower_bound = np.maximum(0, prev_prices - base_config.DELTA_MAX_PRICE_CHANGE)
    upper_bound = prev_prices + base_config.DELTA_MAX_PRICE_CHANGE
    bounds = list(zip(lower_bound, upper_bound))
    initial_guess = np.clip(prev_prices, lower_bound, upper_bound)

    final_prices = np.maximum(0, prev_prices)
    try:
        result = minimize(
            objective,
            initial_guess,
            method="SLSQP",
            bounds=bounds,
            options={"maxiter": 50},
        )
        if result.success and np.all(np.isfinite(result.x)):
            final_prices = np.maximum(0, result.x)
    except Exception:
        pass
    return final_prices


def linear_decay_pricing_policy(
    t, prev_prices, current_inventory, available_skus_mask, config, base_config
):
    """Implements the Linear Decay policy."""
    prices = np.zeros(base_config.N_SKUS)
    for i in range(base_config.N_SKUS):
        start_price = base_config.INITIAL_PRICES[i]
        end_price = base_config.COSTS[i]
        expiry = base_config.EXPIRY_EPOCHS[i]
        if expiry <= 0:
            prices[i] = end_price
        elif t >= expiry:
            prices[i] = end_price
        else:
            prices[i] = start_price - (start_price - end_price) * (t / expiry)
    return np.maximum(0, prices)


def fixed_pricing_policy(
    t, prev_prices, current_inventory, available_skus_mask, config, base_config
):
    """Implements the Fixed Prices policy."""
    return base_config.INITIAL_PRICES


def run_simulation_with_policy(policy_func, config, base_config):
    """Runs a single simulation from t=0 to K."""
    inventory_history = np.zeros((base_config.K_EPOCHS + 1, base_config.N_SKUS))
    profit_history = np.zeros(base_config.K_EPOCHS)
    inventory_history[0, :] = base_config.INITIAL_INVENTORY
    current_prices = base_config.INITIAL_PRICES

    spoiled_inventory = np.zeros(base_config.N_SKUS)
    stockout_epochs = np.zeros(base_config.N_SKUS)
    last_valid_epoch = 0

    for t in range(base_config.K_EPOCHS):
        last_valid_epoch = t
        current_inventory = inventory_history[t, :]
        current_inventory = np.maximum(0, current_inventory)  # Ensure non-negative

        # --- KPI Tracking ---
        for i in range(base_config.N_SKUS):
            if t == base_config.EXPIRY_EPOCHS[i] and current_inventory[i] > 0:
                spoiled_inventory[i] = current_inventory[i]
            # Stockout: count epochs where inv=0 *before* expiry
            if current_inventory[i] <= 0 and t < base_config.EXPIRY_EPOCHS[i]:
                stockout_epochs[i] += 1

        remaining_epochs = base_config.EXPIRY_EPOCHS - t
        available_skus_mask = (current_inventory > 0) & (remaining_epochs > 0)

        if not np.any(available_skus_mask):
            inventory_history[t + 1 :, :] = inventory_history[t, :]
            profit_history[t:] = 0
            break  # End simulation if nothing available

        # --- Get Prices ---
        try:
            optimal_prices = policy_func(
                t,
                current_prices,
                current_inventory,
                available_skus_mask,
                config,
                base_config,
            )
            optimal_prices = np.nan_to_num(
                optimal_prices, nan=current_prices[np.isnan(optimal_prices)]
            )
            optimal_prices = np.maximum(0, optimal_prices)
        except Exception as e:
            # print(f"Error in policy function {policy_func.__name__} at t={t}: {e}. Using previous prices.") # Optional debug
            optimal_prices = np.maximum(0, current_prices)  # Fallback

        sim_prices = np.where(
            available_skus_mask, optimal_prices, 999
        )  # Placeholder for utility
        current_prices = optimal_prices  # Update current prices for next step

        # --- Simulate Demand ---
        realized_sales = np.zeros(base_config.N_SKUS)
        num_arrivals = np.random.poisson(base_config.LAMBDA)

        if num_arrivals > 0 and np.any(available_skus_mask):
            # --- THIS LINE IS THE FIX ---
            # Removed the incorrect 'use_ablated_gamma' argument
            basket_utils, valid_basket_indices = calculate_basket_utilities(
                sim_prices, available_skus_mask, config, base_config
            )
            # ---------------------------

            if basket_utils.size > 0:
                exp_utils = np.exp(basket_utils)  # Already clipped
                denominator = 1.0 + np.sum(exp_utils)
                if denominator <= 0 or np.isinf(denominator) or np.isnan(denominator):
                    prob_no_purchase = 1.0
                    basket_probs = np.zeros_like(exp_utils)
                else:
                    basket_probs = exp_utils / denominator
                    prob_no_purchase = 1.0 / denominator

                full_probs = np.append(basket_probs, max(0, prob_no_purchase))
                full_probs = np.maximum(0, full_probs)
                prob_sum = np.sum(full_probs)
                if prob_sum <= 0 or np.isnan(prob_sum) or np.isinf(prob_sum):
                    full_probs = np.zeros(len(valid_basket_indices) + 1)
                    full_probs[-1] = 1.0
                else:
                    full_probs /= prob_sum

                all_baskets = get_all_baskets(base_config.N_SKUS)
                valid_baskets = [all_baskets[i] for i in valid_basket_indices]
                choice_indices = list(range(len(valid_baskets))) + [-1]

                if len(full_probs) == len(choice_indices) and np.isclose(
                    np.sum(full_probs), 1.0
                ):
                    try:
                        chosen_outcomes = np.random.choice(
                            choice_indices, size=num_arrivals, p=full_probs
                        )
                        temp_inventory_for_sales = current_inventory.copy()
                        for outcome in chosen_outcomes:
                            if outcome != -1:
                                can_fulfill = True
                                basket_to_fulfill = valid_baskets[outcome]
                                for item_idx in basket_to_fulfill:
                                    if temp_inventory_for_sales[item_idx] <= 0:
                                        can_fulfill = False
                                        break
                                if can_fulfill:
                                    for item_idx in basket_to_fulfill:
                                        realized_sales[item_idx] += 1
                                        temp_inventory_for_sales[item_idx] -= 1
                    except ValueError as ve:
                        # print(f"Error in np.random.choice at t={t}: {ve}. Prob sum: {np.sum(full_probs)}. Skipping sales.") # Optional debug
                        pass  # Skip sales for this epoch if choice fails
                # else: print(f"Warning: Prob/Choice length mismatch or sum!=1 at t={t}. Skipping sales.") # Optional debug

        realized_sales = np.minimum(realized_sales, current_inventory)
        realized_sales = realized_sales * available_skus_mask

        # --- Update State ---
        revenue = np.sum(
            realized_sales * current_prices
        )  # Use prices set for the epoch
        procurement_cost = np.sum(realized_sales * base_config.COSTS)
        commission = revenue * base_config.ETA_COMMISSION
        epoch_profit = revenue - procurement_cost - commission
        profit_history[t] = epoch_profit if np.isfinite(epoch_profit) else 0
        inventory_history[t + 1, :] = current_inventory - realized_sales

    # --- After loop ---
    final_state_epoch = last_valid_epoch + 1
    final_inventory = inventory_history[final_state_epoch, :]
    total_salvage = np.sum(
        final_inventory[np.isfinite(final_inventory)]
        * base_config.SALVAGE_VALUES[np.isfinite(final_inventory)]
    )
    valid_profit_history = profit_history[:final_state_epoch]
    total_profit = (
        np.sum(valid_profit_history[np.isfinite(valid_profit_history)]) + total_salvage
    )

    total_initial_inventory = np.sum(base_config.INITIAL_INVENTORY)
    finite_spoiled = spoiled_inventory[np.isfinite(spoiled_inventory)]
    spoilage_rate = (
        np.sum(finite_spoiled) / total_initial_inventory
        if total_initial_inventory > 0
        else 0
    )

    lifespan_epochs = np.maximum(1, base_config.EXPIRY_EPOCHS)
    per_sku_stockout_rates = stockout_epochs / lifespan_epochs
    finite_stockout_rates = per_sku_stockout_rates[np.isfinite(per_sku_stockout_rates)]
    avg_stockout_rate = (
        np.mean(finite_stockout_rates) if finite_stockout_rates.size > 0 else 0
    )

    return {
        "profit_history": profit_history[:final_state_epoch],
        "total_profit": total_profit,
        "spoilage_rate": spoilage_rate,
        "stockout_rate": avg_stockout_rate,
    }


def process_mc_results(all_mc_results):
    """Aggregates results from all Monte Carlo runs."""
    summary = {}
    if not all_mc_results:
        return summary
    policy_names = list(all_mc_results[0].keys())
    for policy_name in policy_names:
        valid_runs = [
            run[policy_name]
            for run in all_mc_results
            if run is not None and policy_name in run and run[policy_name] is not None
        ]
        if not valid_runs:
            summary[policy_name] = {
                "profit_mean": np.nan,
                "profit_std": np.nan,
                "spoilage_mean": np.nan,
                "spoilage_std": np.nan,
                "stockout_mean": np.nan,
                "stockout_std": np.nan,
                "cum_profit_mean": np.array([]),
                "cum_profit_std": np.array([]),
            }
            continue
        all_profits = [run["total_profit"] for run in valid_runs]
        all_spoilage = [run["spoilage_rate"] for run in valid_runs]
        all_stockout = [run["stockout_rate"] for run in valid_runs]
        max_len = max(
            (
                len(run["profit_history"])
                for run in valid_runs
                if run["profit_history"] is not None
            ),
            default=0,
        )
        padded_histories = []
        for run in valid_runs:
            history = run["profit_history"]
            current_len = len(history)
            if history is None or current_len == 0:
                continue
            if current_len < max_len:
                padded_history = np.pad(history, (0, max_len - current_len), "edge")
            else:
                padded_history = history[:max_len]
            padded_histories.append(np.cumsum(padded_history))
        all_cum_profits = (
            np.array(padded_histories) if padded_histories else np.array([])
        )
        summary[policy_name] = {
            "profit_mean": np.nanmean(all_profits),
            "profit_std": np.nanstd(all_profits),
            "spoilage_mean": np.nanmean(all_spoilage),
            "spoilage_std": np.nanstd(all_spoilage),
            "stockout_mean": np.nanmean(all_stockout),
            "stockout_std": np.nanstd(all_stockout),
            "cum_profit_mean": (
                np.nanmean(all_cum_profits, axis=0)
                if all_cum_profits.size > 0
                else np.array([])
            ),
            "cum_profit_std": (
                np.nanstd(all_cum_profits, axis=0)
                if all_cum_profits.size > 0
                else np.array([])
            ),
        }
    return summary


def print_kpi_table_mc(summary_results, policy_order):
    """Prints a formatted table of the aggregated Monte Carlo results."""
    print("\n---  Monte Carlo Simulation Summary ---")
    df = pd.DataFrame(summary_results).T
    df = df.reindex(policy_order)
    fill_values = {
        "profit_mean": np.nan,
        "profit_std": np.nan,
        "spoilage_mean": np.nan,
        "spoilage_std": np.nan,
        "stockout_mean": np.nan,
        "stockout_std": np.nan,
    }
    for col, val in fill_values.items():
        if col not in df.columns:
            df[col] = np.nan
        else:
            df[col] = df[col].fillna(val)
    if "Fixed Prices" in df.index and pd.notna(df.loc["Fixed Prices", "profit_mean"]):
        baseline_profit = df.loc["Fixed Prices", "profit_mean"]
        if baseline_profit != 0:
            df["Uplift"] = (df["profit_mean"].fillna(0) - baseline_profit) / abs(
                baseline_profit
            )
        else:
            df["Uplift"] = np.where(
                df["profit_mean"].fillna(0) > 0,
                np.inf,
                np.where(df["profit_mean"].fillna(0) < 0, -np.inf, 0),
            )
    else:
        df["Uplift"] = np.nan
    df["Profit"] = df.apply(
        lambda row: (
            f"${row['profit_mean']:,.2f} ± ${row['profit_std']:,.2f}"
            if pd.notna(row["profit_mean"])
            else "N/A"
        ),
        axis=1,
    )
    df["Uplift (%)"] = df["Uplift"].apply(
        lambda x: (
            f"{x:+.1%}"
            if pd.notna(x) and np.isfinite(x)
            else ("N/A" if pd.isna(x) else ("+Inf" if x > 0 else "-Inf"))
        )
    )
    df["Spoilage Rate (%)"] = df.apply(
        lambda row: (
            f"{row['spoilage_mean']*100:.1f}% ± {row['spoilage_std']*100:.1f}%"
            if pd.notna(row["spoilage_mean"])
            else "N/A"
        ),
        axis=1,
    )
    df["Stockout Rate (%)"] = df.apply(
        lambda row: (
            f"{row['stockout_mean']*100:.1f}% ± {row['stockout_std']*100:.1f}%"
            if pd.notna(row["stockout_mean"])
            else "N/A"
        ),
        axis=1,
    )
    display_cols = ["Profit", "Uplift (%)", "Spoilage Rate (%)", "Stockout Rate (%)"]
    display_cols = [
        col for col in display_cols if col in df.columns
    ]  # Ensure columns exist
    print(df[display_cols])


def plot_five_policy_bar_chart(summary_results, policy_order):
    """Creates a bar chart comparing 5 policies, saved as ablationstudies.png."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12, 7))
    labels = [
        name.replace(" ", "\n").replace("-based", "").replace(" Policy", "")
        for name in policy_order
    ]
    profits = []
    errors = []
    colors = ["C0", "C4", "C1", "C2", "C3"]  # C4 for Heuristic
    for name in policy_order:
        if name in summary_results and pd.notna(summary_results[name]["profit_mean"]):
            profits.append(summary_results[name]["profit_mean"])
            errors.append(summary_results[name]["profit_std"])
        else:
            profits.append(0)
            errors.append(0)
            print(f"Warning: Missing data for {name} in bar chart.")
    bars = ax.bar(labels, profits, yerr=errors, capsize=5, color=colors)
    ax.set_ylabel("Average Total Profit ($)")
    ax.set_title(
        f"Comparison of Pricing Policies ({SimulationConfig.N_MC_RUNS} Runs)",
        fontsize=16,
        fontweight="bold",
    )
    for i, bar in enumerate(bars):
        yval = bar.get_height()
        error = errors[i] if errors and i < len(errors) and pd.notna(errors[i]) else 0
        text_y = yval + error + np.sign(yval) * 5 if yval != 0 else 5
        if not np.isfinite(text_y):
            text_y = 5  # Default position if calc fails
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            text_y,
            f"${yval:,.2f}",
            va="bottom" if yval >= 0 else "top",
            ha="center",
            fontsize=10,
        )
    plt.tight_layout()
    plt.savefig("ablationstudies.png", dpi=300)
    print("\nSaved 5-policy comparison bar chart to 'ablationstudies.png'")
    plt.show()


# --- 8. MAIN EXECUTION ---
if __name__ == "__main__":

    base_config = SimulationConfig()

    # Define the 5 policies to compare for the bar chart
    policies_for_bar_chart = {
        "ADP-based Policy": adp_based_policy,
        "Heuristic Policy": heuristic_pricing_policy,
        "Myopic Policy": myopic_pricing_policy,
        "Linear Decay": linear_decay_pricing_policy,
        "Fixed Prices": fixed_pricing_policy,
    }
    policy_order_bar = [
        "ADP-based Policy",
        "Heuristic Policy",
        "Myopic Policy",
        "Linear Decay",
        "Fixed Prices",
    ]

    all_mc_results = []

    print(
        f"\nStarting 5-Policy Comparison ({base_config.N_MC_RUNS} runs for ablationstudies.png) ---"
    )
    for i in range(base_config.N_MC_RUNS):
        print(f"  Running MC iteration {i+1}/{base_config.N_MC_RUNS}...")
        run_config = sample_new_config(base_config)
        run_results = {}
        for name, func in policies_for_bar_chart.items():
            try:
                run_results[name] = run_simulation_with_policy(
                    func, run_config, base_config
                )
            except Exception as e:
                print(f"Error during simulation for {name} in run {i+1}: {e}")
                run_results[name] = None
        all_mc_results.append(run_results)

    summary_results = process_mc_results(all_mc_results)

    print("\n5-Policy Comparison Summary (for ablationstudies.png) ---")
    print_kpi_table_mc(summary_results, policy_order_bar)
    plot_five_policy_bar_chart(summary_results, policy_order_bar)

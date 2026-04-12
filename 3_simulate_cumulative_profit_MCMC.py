import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy.optimize import minimize, fsolve
from itertools import combinations
import pandas as pd
import warnings
import copy

pd.set_option("display.float_format", "{:,.2f}".format)

# configs


class SimulationConfig:
    """A container for all simulation parameters."""

    N_MC_RUNS = 50
    N_SKUS = 3
    K_EPOCHS = 100
    LAMBDA = 10.0
    DELTA_MAX_PRICE_CHANGE = 0.50
    ETA_COMMISSION = 0.10
    RHO_SAFETY_FACTOR = 0.95  # Needed for Heuristic Policy

    SKU_NAMES = ["Milk", "Butter", "Bread"]
    INITIAL_INVENTORY = np.array([100, 80, 120])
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

    ALPHAS_TRUE = ALPHAS_MEAN
    BETAS_TRUE = BETAS_MEAN
    GAMMA_TRUE = GAMMA_MEAN
    GAMMA_ESTIMATED = GAMMA_TRUE

    INITIAL_MARGINS = (INITIAL_PRICES - COSTS) * (1 - ETA_COMMISSION)


# MCMC sampling of parameters for demand estimation and pricing policy simulation
def sample_new_config(base_config):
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
    new_config.base = base_config
    return new_config


def get_all_baskets(n_skus):
    sku_indices = list(range(n_skus))
    baskets = []
    for i in range(1, n_skus + 1):
        for combo in combinations(sku_indices, i):
            baskets.append(list(combo))
    return baskets


def calculate_basket_utilities(
    prices, available_skus_mask, config, base_config, use_ablated_gamma=False
):
    all_baskets = get_all_baskets(base_config.N_SKUS)
    basket_utilities = []
    valid_baskets_indices = []
    gamma_matrix = (
        config.GAMMA if not use_ablated_gamma else np.zeros_like(config.GAMMA)
    )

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
    return np.array(basket_utilities), valid_baskets_indices


def calculate_expected_demand(
    prices, available_skus_mask, config, base_config, use_ablated_gamma=False
):
    basket_utils, valid_basket_indices = calculate_basket_utilities(
        prices, available_skus_mask, config, base_config, use_ablated_gamma
    )
    # Handle potential overflow with large utilities
    try:
        exp_utils = np.exp(
            np.clip(basket_utils, -700, 700)
        )  # Clip to avoid exp overflow
    except FloatingPointError:
        exp_utils = np.zeros_like(basket_utils)  # Or handle appropriately

    denominator = 1.0 + np.sum(exp_utils)
    if denominator == 0 or np.isinf(denominator) or np.isnan(denominator):
        return np.zeros(base_config.N_SKUS)  # Avoid division by zero/inf/nan

    basket_probs = exp_utils / denominator

    expected_demand_per_arrival = np.zeros(base_config.N_SKUS)
    all_baskets = get_all_baskets(base_config.N_SKUS)
    valid_baskets = [all_baskets[i] for i in valid_basket_indices]

    for i, basket in enumerate(valid_baskets):
        for item_idx in basket:
            expected_demand_per_arrival[item_idx] += basket_probs[i]

    return expected_demand_per_arrival * base_config.LAMBDA


def adp_based_policy(
    t, prev_prices, current_inventory, available_skus_mask, config, base_config
):
    """
    REVISED ADP-based Policy.
    Interpolates shadow price from Initial Margin down to Salvage Value.
    """
    total_epochs = base_config.EXPIRY_EPOCHS
    remaining_epochs_next = np.maximum(0, total_epochs - (t + 1))
    # Fraction of life remaining at the START of next epoch
    fraction_remaining = remaining_epochs_next / total_epochs
    fraction_remaining = np.nan_to_num(fraction_remaining, nan=0.0)

    w_i_0 = base_config.INITIAL_MARGINS  # Use estimated initial margin
    s_i = base_config.SALVAGE_VALUES

    # Interpolate: w_t = s_i + (w_0 - s_i) * frac_remaining
    w_t_plus_1 = s_i + (w_i_0 - s_i) * fraction_remaining

    def objective(prices):
        prices = np.maximum(0, prices)
        expected_demand = calculate_expected_demand(
            prices, available_skus_mask, config, base_config
        )

        profit_margin = (1 - base_config.ETA_COMMISSION) * prices - base_config.COSTS
        immediate_profit = np.sum(profit_margin * expected_demand * available_skus_mask)
        opportunity_cost = np.sum(w_t_plus_1 * expected_demand * available_skus_mask)

        total_value = immediate_profit - opportunity_cost
        return -total_value

    lower_bound = np.maximum(0, prev_prices - base_config.DELTA_MAX_PRICE_CHANGE)
    upper_bound = prev_prices + base_config.DELTA_MAX_PRICE_CHANGE
    bounds = list(zip(lower_bound, upper_bound))

    initial_guess = prev_prices
    result = minimize(objective, initial_guess, method="SLSQP", bounds=bounds)
    return np.maximum(0, result.x)


# --- RE-ADDED HEURISTIC POLICY ---
def heuristic_pricing_policy(
    t, prev_prices, current_inventory, available_skus_mask, config, base_config
):
    """Implements the Heuristic Policy (sell-down target)."""
    remaining_epochs = base_config.EXPIRY_EPOCHS - t
    # Use max(1, remaining) to avoid division by zero on expiry epoch
    tau = np.maximum(1, remaining_epochs)

    # Calculate target demand only for available SKUs
    target_demand = np.zeros_like(current_inventory)
    active_mask = available_skus_mask & (tau > 0)  # Also check tau > 0 explicitly
    target_demand[active_mask] = (
        base_config.RHO_SAFETY_FACTOR
        * current_inventory[active_mask]
        / tau[active_mask]
    )

    def objective_function(prices):
        prices = np.maximum(0, prices)
        # Calculate demand based on policy's belief (using sampled config)
        expected_demand = calculate_expected_demand(
            prices, available_skus_mask, config, base_config
        )
        # Error is only calculated for available SKUs
        error = (expected_demand - target_demand) * available_skus_mask
        # Return squared error for fsolve
        return error  # fsolve finds roots

    initial_guess = prev_prices
    try:
        # Use fsolve to find prices where error is near zero
        unconstrained_prices, infodict, ier, mesg = fsolve(
            objective_function, initial_guess, full_output=True
        )
        # If fsolve fails, keep previous prices
        if ier != 1:
            unconstrained_prices = prev_prices
    except Exception:
        unconstrained_prices = prev_prices  # Fallback on error

    # Apply price inertia constraints
    lower_bound = np.maximum(0, prev_prices - base_config.DELTA_MAX_PRICE_CHANGE)
    upper_bound = prev_prices + base_config.DELTA_MAX_PRICE_CHANGE
    prices = np.clip(unconstrained_prices, lower_bound, upper_bound)

    return np.maximum(0, prices)  # Final clip to ensure non-negative


# --- Other policies remain the same ---
def myopic_pricing_policy(
    t, prev_prices, current_inventory, available_skus_mask, config, base_config
):
    def objective(prices):
        prices = np.maximum(0, prices)
        expected_demand = calculate_expected_demand(
            prices, available_skus_mask, config, base_config
        )
        profit_margin = (1 - base_config.ETA_COMMISSION) * prices - base_config.COSTS
        immediate_profit = np.sum(profit_margin * expected_demand * available_skus_mask)
        return -immediate_profit

    lower_bound = np.maximum(0, prev_prices - base_config.DELTA_MAX_PRICE_CHANGE)
    upper_bound = prev_prices + base_config.DELTA_MAX_PRICE_CHANGE
    bounds = list(zip(lower_bound, upper_bound))
    initial_guess = prev_prices
    result = minimize(objective, initial_guess, method="SLSQP", bounds=bounds)
    return np.maximum(0, result.x)


def linear_decay_pricing_policy(
    t, prev_prices, current_inventory, available_skus_mask, config, base_config
):
    prices = np.zeros(base_config.N_SKUS)
    for i in range(base_config.N_SKUS):
        start_price = base_config.INITIAL_PRICES[i]
        end_price = base_config.COSTS[i]
        expiry = base_config.EXPIRY_EPOCHS[i]
        if t >= expiry:
            prices[i] = end_price
        else:
            prices[i] = (
                start_price - (start_price - end_price) * (t / expiry)
                if expiry > 0
                else end_price
            )
    return prices


def fixed_pricing_policy(
    t, prev_prices, current_inventory, available_skus_mask, config, base_config
):
    return base_config.INITIAL_PRICES


# --- 5. MAIN SIMULATION ENGINE ---
# (Unchanged - run_simulation_with_policy function remains the same)
def run_simulation_with_policy(policy_func, config, base_config):
    inventory_history = np.zeros((base_config.K_EPOCHS + 1, base_config.N_SKUS))
    profit_history = np.zeros(base_config.K_EPOCHS)
    inventory_history[0, :] = base_config.INITIAL_INVENTORY
    current_prices = base_config.INITIAL_PRICES

    spoiled_inventory = np.zeros(base_config.N_SKUS)
    stockout_epochs = np.zeros(base_config.N_SKUS)

    for t in range(base_config.K_EPOCHS):
        current_inventory = inventory_history[t, :]

        for i in range(base_config.N_SKUS):
            if t == base_config.EXPIRY_EPOCHS[i]:
                spoiled_inventory[i] = current_inventory[i]
            if current_inventory[i] <= 0 and t < base_config.EXPIRY_EPOCHS[i]:
                stockout_epochs[i] += 1

        remaining_epochs = base_config.EXPIRY_EPOCHS - t
        available_skus_mask = (current_inventory > 0) & (remaining_epochs > 0)

        if not np.any(available_skus_mask):
            break

        optimal_prices = policy_func(
            t,
            current_prices,
            current_inventory,
            available_skus_mask,
            config,
            base_config,
        )
        sim_prices = np.where(available_skus_mask, optimal_prices, 999)
        current_prices = optimal_prices

        realized_sales = np.zeros(base_config.N_SKUS)
        num_arrivals = np.random.poisson(base_config.LAMBDA)

        if num_arrivals > 0 and np.any(available_skus_mask):
            basket_utils, valid_basket_indices = calculate_basket_utilities(
                sim_prices,
                available_skus_mask,
                config,
                base_config,
                use_ablated_gamma=False,
            )
            # Clip utilities before exp to prevent overflow/underflow
            safe_basket_utils = np.clip(basket_utils, -700, 700)
            exp_utils = np.exp(safe_basket_utils)
            denominator = 1.0 + np.sum(exp_utils)

            if denominator == 0 or np.isinf(denominator) or np.isnan(denominator):
                basket_probs = np.zeros_like(exp_utils)
                prob_no_purchase = 1.0
            else:
                basket_probs = exp_utils / denominator
                prob_no_purchase = 1.0 / denominator

            full_probs = np.append(basket_probs, prob_no_purchase)
            # Ensure probabilities sum to 1, handle potential floating point issues
            full_probs = np.maximum(0, full_probs)  # Ensure non-negative
            prob_sum = np.sum(full_probs)
            if prob_sum > 0:
                full_probs /= prob_sum
            else:
                # If all probabilities are zero (e.g., extreme prices), default to 'no purchase'
                full_probs = np.zeros_like(full_probs)
                full_probs[-1] = 1.0

            all_baskets = get_all_baskets(base_config.N_SKUS)
            valid_baskets = [all_baskets[i] for i in valid_basket_indices]
            choice_indices = list(range(len(valid_baskets))) + [-1]

            # Check if probability vector length matches choices
            if len(full_probs) == len(choice_indices):
                chosen_outcomes = np.random.choice(
                    choice_indices, size=num_arrivals, p=full_probs
                )
                for outcome in chosen_outcomes:
                    if outcome != -1:
                        for item_idx in valid_baskets[outcome]:
                            realized_sales[item_idx] += 1
            else:
                # Fallback if lengths mismatch (shouldn't happen with correct logic)
                print(
                    f"Warning: Probability vector length mismatch at t={t}. Skipping sales."
                )

        realized_sales = np.minimum(realized_sales, current_inventory)

        revenue = np.sum(realized_sales * current_prices)
        procurement_cost = np.sum(realized_sales * base_config.COSTS)
        commission = revenue * base_config.ETA_COMMISSION
        profit_history[t] = revenue - procurement_cost - commission

        inventory_history[t + 1, :] = current_inventory - realized_sales

    final_inventory = inventory_history[-1, :]
    total_salvage = np.sum(final_inventory * base_config.SALVAGE_VALUES)
    total_profit = np.sum(profit_history) + total_salvage

    total_initial_inventory = np.sum(base_config.INITIAL_INVENTORY)
    spoilage_rate = (
        np.sum(spoiled_inventory) / total_initial_inventory
        if total_initial_inventory > 0
        else 0
    )
    # Correct stockout calculation: average epochs stocked out over the item's lifespan
    lifespan_epochs = np.maximum(1, base_config.EXPIRY_EPOCHS)  # Use max(1, T_i)
    per_sku_stockout_rates = stockout_epochs / lifespan_epochs
    avg_stockout_rate = np.mean(per_sku_stockout_rates)  # Average rate across SKUs

    return {
        "profit_history": profit_history,
        "total_profit": total_profit,
        "spoilage_rate": spoilage_rate,
        "stockout_rate": avg_stockout_rate,
    }


def generate_mock_data(config, num_samples=100):
    print("Generating mock historical data for LL plot...")
    historical_data = []
    available_mask = np.array([True, True, True])

    class MockConfig:
        pass

    mock_config = MockConfig()
    mock_config.ALPHAS = config.ALPHAS_TRUE
    mock_config.BETAS = config.BETAS_TRUE
    for _ in range(num_samples):
        prices = config.INITIAL_PRICES + np.random.uniform(-0.5, 0.5, config.N_SKUS)
        prices = np.maximum(0.1, prices)
        prob_dict, _ = calculate_demand_for_mle(
            prices, available_mask, mock_config, config
        )
        if not prob_dict:
            continue  # Skip if calculation failed
        baskets = list(prob_dict.keys())
        probabilities = list(prob_dict.values())
        # Ensure probabilities sum to 1 before choice
        probabilities = np.maximum(0, probabilities)
        prob_sum = np.sum(probabilities)
        if prob_sum > 0:
            probabilities /= prob_sum
        else:
            probabilities = np.zeros_like(probabilities)
            if probabilities.size > 0:
                probabilities[-1] = 1.0  # Default to no purchase
            else:
                continue  # Cannot choose if no baskets possible

        if len(probabilities) == len(baskets):  # Check length consistency
            chosen_basket_index = np.random.choice(len(baskets), p=probabilities)
            chosen_basket = baskets[chosen_basket_index]
            historical_data.append((chosen_basket, prices))
        else:
            print(
                "Warning: Probability/Basket length mismatch in mock data generation."
            )

    print(f"Generated {len(historical_data)} mock transactions.")
    return historical_data


def calculate_demand_for_mle(prices, available_skus_mask, config, base_config):
    all_baskets = get_all_baskets(base_config.N_SKUS)
    basket_utilities = []
    valid_baskets_indices = []
    for i, basket in enumerate(all_baskets):
        if not all(available_skus_mask[item_idx] for item_idx in basket):
            continue
        valid_baskets_indices.append(i)
        item_utility = sum(
            config.ALPHAS[idx] - config.BETAS[idx] * prices[idx] for idx in basket
        )
        interaction_utility = sum(
            base_config.GAMMA_ESTIMATED[i, j] for i, j in combinations(basket, 2)
        )
        basket_utilities.append(item_utility + interaction_utility)

    # Clip utilities before exp to prevent overflow
    safe_basket_utils = np.clip(basket_utilities, -700, 700)
    exp_utils = np.exp(safe_basket_utils)
    denominator = 1.0 + np.sum(exp_utils)

    if denominator == 0 or np.isinf(denominator) or np.isnan(denominator):
        return {}, -np.inf

    basket_probs = exp_utils / denominator
    prob_dict = {}
    valid_baskets = [all_baskets[i] for i in valid_baskets_indices]
    total_prob = 0
    for i, basket in enumerate(valid_baskets):
        prob_dict[tuple(sorted(basket))] = basket_probs[i]
        total_prob += basket_probs[i]
    prob_dict[()] = max(0, 1.0 - total_prob)  # Ensure non-negative
    return prob_dict, np.log(denominator)


def calculate_log_likelihood(params, item_index, historical_data, base_config):
    alpha_item, beta_item = params

    class MockConfig:
        pass

    mle_config = MockConfig()
    mle_config.ALPHAS = base_config.ALPHAS_TRUE.copy()
    mle_config.BETAS = base_config.BETAS_TRUE.copy()
    mle_config.ALPHAS[item_index] = alpha_item
    mle_config.BETAS[item_index] = beta_item
    total_log_likelihood = 0
    available_mask = np.array([True, True, True])
    for chosen_basket, prices in historical_data:
        prob_dict, log_sum_exp = calculate_demand_for_mle(
            prices, available_mask, mle_config, base_config
        )
        if np.isinf(log_sum_exp):
            return -1e12  # Return large negative instead of -inf
        chosen_basket_tuple = tuple(sorted(chosen_basket))
        # Use a small epsilon for log(0)
        log_prob_chosen_basket = np.log(prob_dict.get(chosen_basket_tuple, 1e-12))
        total_log_likelihood += log_prob_chosen_basket
    # Return large negative if nan/inf
    return total_log_likelihood if np.isfinite(total_log_likelihood) else -1e12


def plot_likelihood_surface(historical_data, base_config, item_index_to_plot):
    item_name = base_config.SKU_NAMES[item_index_to_plot]
    print(f"\n--- 📈 Calculating Log-Likelihood surface for item: {item_name} ---")
    fixed_alphas = base_config.ALPHAS_TRUE
    fixed_betas = base_config.BETAS_TRUE
    alpha_range = np.linspace(
        fixed_alphas[item_index_to_plot] - 1.0,
        fixed_alphas[item_index_to_plot] + 1.0,
        40,
    )
    beta_range = np.linspace(
        max(0.1, fixed_betas[item_index_to_plot] - 1.0),
        fixed_betas[item_index_to_plot] + 1.0,
        40,
    )  # Ensure beta > 0
    log_likelihood_surface = np.zeros((len(beta_range), len(alpha_range)))
    max_ll = -np.inf
    mle_params = (0, 0)
    for i, beta_val in enumerate(beta_range):
        for j, alpha_val in enumerate(alpha_range):
            if beta_val <= 0:
                ll = -np.inf
            else:
                params = (alpha_val, beta_val)
                ll = calculate_log_likelihood(
                    params, item_index_to_plot, historical_data, base_config
                )
            log_likelihood_surface[i, j] = ll
            if ll > max_ll:
                max_ll = ll
                mle_params = (alpha_val, beta_val)
    print(f"Plotting LL surface...")
    mle_alpha, mle_beta = mle_params
    plt.figure(figsize=(10, 8))
    # Filter out -inf before plotting
    plot_ll = np.where(np.isinf(log_likelihood_surface), np.nan, log_likelihood_surface)
    min_ll_finite = np.nanmin(plot_ll)
    plot_ll = np.where(
        np.isnan(plot_ll), min_ll_finite - 100, plot_ll
    )  # Replace nan with a low value
    contours = plt.contourf(alpha_range, beta_range, plot_ll, levels=50, cmap="viridis")
    plt.colorbar(contours, label="Log-Likelihood")
    plt.plot(
        mle_alpha,
        mle_beta,
        "r+",
        markersize=15,
        label=f"Max Likelihood (MLE)\nAlpha={mle_alpha:.2f}, Beta={mle_beta:.2f}",
    )
    plt.plot(
        base_config.ALPHAS_TRUE[item_index_to_plot],
        base_config.BETAS_TRUE[item_index_to_plot],
        "wx",
        markersize=10,
        label=f"True Value (for demo)\nAlpha={base_config.ALPHAS_TRUE[item_index_to_plot]:.2f}, Beta={base_config.BETAS_TRUE[item_index_to_plot]:.2f}",
    )
    plt.title(f"Log-Likelihood Surface for {item_name}")
    plt.xlabel(r"Baseline Utility ($\alpha_i$)")
    plt.ylabel(r"Price Sensitivity ($\beta_i$)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig("log_likelihood_surface.png", dpi=300)
    print("Saved plot to 'log_likelihood_surface.png'")
    plt.show()


def run_log_likelihood_plot(base_config):
    mock_data = generate_mock_data(base_config, num_samples=200)
    if mock_data:  # Only plot if data generation succeeded
        plot_likelihood_surface(mock_data, base_config, item_index_to_plot=0)
    else:
        print("Skipping LL plot due to errors in mock data generation.")


def process_mc_results(all_mc_results):
    summary = {}
    if not all_mc_results:
        return summary  # Handle empty results
    policy_names = all_mc_results[0].keys()
    for policy_name in policy_names:
        # Filter out potential None results if a run failed
        valid_runs = [
            run[policy_name] for run in all_mc_results if run[policy_name] is not None
        ]
        if not valid_runs:
            summary[policy_name] = {
                "profit_mean": np.nan,
                "profit_std": np.nan,
                "spoilage_mean": np.nan,
                "spoilage_std": np.nan,
                "stockout_mean": np.nan,
                "stockout_std": np.nan,
                "cum_profit_mean": [],
                "cum_profit_std": [],
            }
            continue

        all_profits = [run["total_profit"] for run in valid_runs]
        all_spoilage = [run["spoilage_rate"] for run in valid_runs]
        all_stockout = [run["stockout_rate"] for run in valid_runs]
        # Pad shorter histories with their last value if simulations ended early
        max_len = max(len(run["profit_history"]) for run in valid_runs)
        padded_histories = []
        for run in valid_runs:
            history = run["profit_history"]
            padded_history = np.pad(history, (0, max_len - len(history)), "edge")
            padded_histories.append(np.cumsum(padded_history))
        all_cum_profits = np.array(padded_histories)

        summary[policy_name] = {
            "profit_mean": np.mean(all_profits),
            "profit_std": np.std(all_profits),
            "spoilage_mean": np.mean(all_spoilage),
            "spoilage_std": np.std(all_spoilage),
            "stockout_mean": np.mean(all_stockout),
            "stockout_std": np.std(all_stockout),
            "cum_profit_mean": np.mean(all_cum_profits, axis=0),
            "cum_profit_std": np.std(all_cum_profits, axis=0),
        }
    return summary


def print_kpi_table_mc(summary_results, policy_order):
    df = pd.DataFrame(summary_results).T
    # Ensure all expected policies are present, add row with NaNs if missing
    df = df.reindex(policy_order)
    df = df.fillna(
        {
            "profit_mean": np.nan,
            "profit_std": np.nan,
            "spoilage_mean": np.nan,
            "spoilage_std": np.nan,
            "stockout_mean": np.nan,
            "stockout_std": np.nan,
        }
    )

    baseline_profit = df.loc["Fixed Prices", "profit_mean"]
    if pd.isna(baseline_profit) or baseline_profit == 0:
        df["Uplift"] = np.nan
    else:
        df["Uplift"] = (df["profit_mean"] - baseline_profit) / baseline_profit

    df["Profit"] = df.apply(
        lambda row: (
            f"${row['profit_mean']:,.2f} ± ${row['profit_std']:,.2f}"
            if pd.notna(row["profit_mean"])
            else "N/A"
        ),
        axis=1,
    )
    df["Uplift (%)"] = df["Uplift"].apply(
        lambda x: f"{x:+.1%}" if pd.notna(x) else "N/A"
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
    print(df[["Profit", "Uplift (%)", "Spoilage Rate (%)", "Stockout Rate (%)"]])


def plot_results_mc(summary_results, config, policy_styles, policy_order, filename):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12, 8))
    # Determine max length from valid cumulative profit arrays
    max_len = 0
    for name in policy_order:
        if (
            name in summary_results
            and len(summary_results[name]["cum_profit_mean"]) > max_len
        ):
            max_len = len(summary_results[name]["cum_profit_mean"])
    if max_len == 0:
        max_len = config.K_EPOCHS  # Fallback
    epochs = range(max_len)

    for name in policy_order:
        if name not in summary_results or pd.isna(summary_results[name]["profit_mean"]):
            print(f"Skipping plot for {name} due to missing data.")
            continue
        results = summary_results[name]
        mean_curve = results["cum_profit_mean"]
        std_curve = results["cum_profit_std"]
        # Ensure curves match the epoch length
        if len(mean_curve) < max_len:
            mean_curve = np.pad(mean_curve, (0, max_len - len(mean_curve)), "edge")
            std_curve = np.pad(std_curve, (0, max_len - len(std_curve)), "edge")

        color, style, width = policy_styles.get(name)
        ax.plot(
            epochs,
            mean_curve,
            color=color,
            linestyle=style,
            linewidth=width,
            label=f"{name} (Avg. Profit: ${results['profit_mean']:.2f})",
        )
        ax.fill_between(
            epochs,
            mean_curve - std_curve,
            mean_curve + std_curve,
            color=color,
            alpha=0.15,
        )
    ax.set_title(f"Mean Cumulative Profit ({config.N_MC_RUNS} Monte Carlo Runs)")
    ax.set_xlabel("Time Epoch")
    ax.set_ylabel("Cumulative Profit ($)")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"\nSaved Monte Carlo comparison plot to '{filename}'")
    plt.show()


def run_main_simulation(base_config):
    """Wrapper function to run the main policy comparison."""
    # --- THIS DICTIONARY NOW INCLUDES ALL FIVE POLICIES ---
    policies = {
        "ADP-based Policy": adp_based_policy,
        "Heuristic Policy": heuristic_pricing_policy,  # Added Heuristic
        "Myopic Policy": myopic_pricing_policy,
        "Linear Decay": linear_decay_pricing_policy,
        "Fixed Prices": fixed_pricing_policy,
    }
    # --- ADJUSTED ORDER AND STYLES FOR FIVE POLICIES ---
    policy_order = [
        "ADP-based Policy",
        "Heuristic Policy",
        "Myopic Policy",
        "Linear Decay",
        "Fixed Prices",
    ]
    policy_styles = {
        "ADP-based Policy": ("C0", "-", 2.5),
        "Heuristic Policy": (
            "C4",
            "--",
            2.0,
        ),  # Added style for Heuristic (e.g., magenta dash)
        "Myopic Policy": ("C1", "-.", 2.0),
        "Linear Decay": (
            "C2",
            "--",
            2.0,
        ),  # Changed style slightly to differentiate from Heuristic
        "Fixed Prices": ("C3", ":", 2.0),
    }
    # ----------------------------------------------------

    all_mc_results = []

    print(f"\n Starting Main Monte Carlo Simulation ({base_config.N_MC_RUNS} runs) ---")
    for i in range(base_config.N_MC_RUNS):
        print(f"  Running MC iteration {i+1}/{base_config.N_MC_RUNS}...")
        run_config = sample_new_config(base_config)

        run_results = {}
        for name, func in policies.items():
            try:  # Add error handling for each simulation run
                run_results[name] = run_simulation_with_policy(
                    func, run_config, base_config
                )
            except Exception as e:
                print(f"Error during simulation for {name} in run {i+1}: {e}")
                run_results[name] = None  # Mark run as failed
        all_mc_results.append(run_results)

    summary_results = process_mc_results(all_mc_results)

    print("\n-Main Simulation Summary (for Table 2 - Now includes Heuristic) ---")
    print_kpi_table_mc(summary_results, policy_order)

    # This plot will now show all five policies
    plot_results_mc(
        summary_results,
        base_config,
        policy_styles,
        policy_order,
        "monte_carlo_profit_comparison.png",
    )


def _run_main_simulation(base_config):
    policies = {
        "ADP-based Policy": adp_based_policy,
        "Myopic Policy": myopic_pricing_policy,
        "Linear Decay": linear_decay_pricing_policy,
        "Fixed Prices": fixed_pricing_policy,
    }
    policy_order = ["ADP-based Policy", "Myopic Policy", "Linear Decay", "Fixed Prices"]
    policy_styles = {
        "ADP-based Policy": ("C0", "-", 2.5),
        "Myopic Policy": ("C1", "-.", 2.0),
        "Linear Decay": ("C2", "--", 2.0),
        "Fixed Prices": ("C3", ":", 2.0),
    }
    all_mc_results = []
    print(
        f"\n- Starting Main Monte Carlo Simulation ({base_config.N_MC_RUNS} runs) ---"
    )
    for i in range(base_config.N_MC_RUNS):
        print(f"  Running MC iteration {i+1}/{base_config.N_MC_RUNS}...")
        run_config = sample_new_config(base_config)
        run_results = {}
        for name, func in policies.items():
            try:  # Add error handling for each simulation run
                run_results[name] = run_simulation_with_policy(
                    func, run_config, base_config
                )
            except Exception as e:
                print(f"Error during simulation for {name} in run {i+1}: {e}")
                run_results[name] = None  # Mark run as failed
        all_mc_results.append(run_results)
    summary_results = process_mc_results(all_mc_results)
    print("\n--- 📊 Main Simulation Summary (for Table 2) ---")
    print_kpi_table_mc(summary_results, policy_order)
    plot_results_mc(
        summary_results,
        base_config,
        policy_styles,
        policy_order,
        "monte_carlo_profit_comparison.png",
    )


# --- 8. STUDY 3: MODIFIED - 5 POLICY COMPARISON (BAR CHART) ---


def run_five_policy_comparison_bar(base_config):
    """Runs the comparison for 5 policies and generates ablationstudies.png."""
    policies = {
        "ADP-based Policy": adp_based_policy,
        "Heuristic Policy": heuristic_pricing_policy,  # Include Heuristic
        "Myopic Policy": myopic_pricing_policy,
        "Linear Decay": linear_decay_pricing_policy,
        "Fixed Prices": fixed_pricing_policy,
    }
    # Define order for the bar chart
    policy_order = [
        "ADP-based Policy",
        "Heuristic Policy",
        "Myopic Policy",
        "Linear Decay",
        "Fixed Prices",
    ]

    all_mc_results = []

    print(
        f"\n---Starting 5-Policy Comparison ({base_config.N_MC_RUNS} runs for ablationstudies.png) ---"
    )
    for i in range(base_config.N_MC_RUNS):
        print(f"  Running MC iteration {i+1}/{base_config.N_MC_RUNS}...")
        run_config = sample_new_config(base_config)

        run_results = {}
        for name, func in policies.items():
            try:
                run_results[name] = run_simulation_with_policy(
                    func, run_config, base_config
                )
            except Exception as e:
                print(f"Error during simulation for {name} in run {i+1}: {e}")
                run_results[name] = None
        all_mc_results.append(run_results)

    summary_results = process_mc_results(all_mc_results)

    print("\n--- 📊 5-Policy Comparison Summary (for ablationstudies.png) ---")
    # Use the same KPI table function
    print_kpi_table_mc(summary_results, policy_order)

    # Plotting for 5 Policies (Bar Chart)
    plot_five_policy_bar_chart(summary_results, policy_order)


def plot_five_policy_bar_chart(summary_results, policy_order):
    """Creates a bar chart comparing the 5 policies, saved as ablationstudies.png."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12, 7))  # Wider figure for 5 bars

    labels = [name.replace(" ", "\n").replace("-based", "") for name in policy_order]
    profits = []
    errors = []
    colors = ["C0", "C4", "C1", "C2", "C3"]  # Added C4 for Heuristic

    # Handle potentially missing data
    for name in policy_order:
        if name in summary_results and pd.notna(summary_results[name]["profit_mean"]):
            profits.append(summary_results[name]["profit_mean"])
            errors.append(summary_results[name]["profit_std"])
        else:
            profits.append(0)  # Plot zero if data is missing
            errors.append(0)
            print(f"Warning: Missing data for {name} in bar chart.")

    bars = ax.bar(labels, profits, yerr=errors, capsize=5, color=colors)

    ax.set_ylabel("Average Total Profit ($)", fontsize=12)
    ax.set_title(
        f"Comparison of All Five Pricing Policies ({SimulationConfig.N_MC_RUNS} Runs)",
        fontsize=16,
        fontweight="bold",
    )

    for bar in bars:
        yval = bar.get_height()
        error = errors[bars.index(bar)] if errors else 0
        # Adjust text position based on error bar
        text_y = yval + error + np.sign(yval) * 5 if yval != 0 else 5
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


# --- 9. STUDY 4: SENSITIVITY ANALYSIS ---
# (Functions remain the same: run_sensitivity_analysis, plot_sensitivity_results)
def run_sensitivity_analysis(base_config):
    print(
        f"\n--Starting Sensitivity Analysis ({base_config.N_MC_RUNS} runs per setting) ---"
    )
    lambda_range = np.linspace(5, 15, 11)
    beta_multipliers = np.linspace(0.5, 1.5, 11)
    gamma_multipliers = np.linspace(0.5, 1.5, 11)
    results = {
        "lambda": {"values": [], "uplift": []},
        "beta": {"values": [], "uplift": []},
        "gamma": {"values": [], "uplift": []},
    }
    policies_to_test = {"ADP": adp_based_policy, "Fixed": fixed_pricing_policy}

    # Analyze Lambda
    print("Analyzing Demand Rate (λ)...")
    for lmbda in lambda_range:
        temp_base_config = copy.deepcopy(base_config)
        temp_base_config.LAMBDA = lmbda
        run_profits = {name: [] for name in policies_to_test}
        for _ in range(temp_base_config.N_MC_RUNS):
            run_config = sample_new_config(temp_base_config)
            for name, func in policies_to_test.items():
                try:
                    result_dict = run_simulation_with_policy(
                        func, run_config, temp_base_config
                    )
                    run_profits[name].append(result_dict["total_profit"])
                except Exception as e:
                    print(f"Error in sensitivity (lambda={lmbda}, policy={name}): {e}")
                    run_profits[name].append(np.nan)  # Mark failure

        avg_profit_adp = np.nanmean(run_profits["ADP"])
        avg_profit_fixed = np.nanmean(run_profits["Fixed"])
        if (
            avg_profit_fixed != 0
            and pd.notna(avg_profit_adp)
            and pd.notna(avg_profit_fixed)
        ):
            uplift = (avg_profit_adp - avg_profit_fixed) / avg_profit_fixed
        else:
            uplift = np.nan
        results["lambda"]["values"].append(lmbda)
        results["lambda"]["uplift"].append(uplift)

    # Analyze Beta
    print("Analyzing Price Sensitivity (β)...")
    for multiplier in beta_multipliers:
        temp_base_config = copy.deepcopy(base_config)
        temp_base_config.BETAS_MEAN = base_config.BETAS_MEAN * multiplier
        run_profits = {name: [] for name in policies_to_test}
        for _ in range(temp_base_config.N_MC_RUNS):
            run_config = sample_new_config(temp_base_config)
            for name, func in policies_to_test.items():
                try:
                    result_dict = run_simulation_with_policy(
                        func, run_config, temp_base_config
                    )
                    run_profits[name].append(result_dict["total_profit"])
                except Exception as e:
                    print(
                        f"Error in sensitivity (beta={multiplier}, policy={name}): {e}"
                    )
                    run_profits[name].append(np.nan)

        avg_profit_adp = np.nanmean(run_profits["ADP"])
        avg_profit_fixed = np.nanmean(run_profits["Fixed"])
        if (
            avg_profit_fixed != 0
            and pd.notna(avg_profit_adp)
            and pd.notna(avg_profit_fixed)
        ):
            uplift = (avg_profit_adp - avg_profit_fixed) / avg_profit_fixed
        else:
            uplift = np.nan
        results["beta"]["values"].append(multiplier)
        results["beta"]["uplift"].append(uplift)

    # Analyze Gamma
    print("Analyzing Interaction Strength (γ)...")
    for multiplier in gamma_multipliers:
        temp_base_config = copy.deepcopy(base_config)
        temp_base_config.GAMMA_MEAN = base_config.GAMMA_MEAN * multiplier
        run_profits = {name: [] for name in policies_to_test}
        for _ in range(temp_base_config.N_MC_RUNS):
            run_config = sample_new_config(temp_base_config)
            for name, func in policies_to_test.items():
                try:
                    result_dict = run_simulation_with_policy(
                        func, run_config, temp_base_config
                    )
                    run_profits[name].append(result_dict["total_profit"])
                except Exception as e:
                    print(
                        f"Error in sensitivity (gamma={multiplier}, policy={name}): {e}"
                    )
                    run_profits[name].append(np.nan)

        avg_profit_adp = np.nanmean(run_profits["ADP"])
        avg_profit_fixed = np.nanmean(run_profits["Fixed"])
        if (
            avg_profit_fixed != 0
            and pd.notna(avg_profit_adp)
            and pd.notna(avg_profit_fixed)
        ):
            uplift = (avg_profit_adp - avg_profit_fixed) / avg_profit_fixed
        else:
            uplift = np.nan
        results["gamma"]["values"].append(multiplier)
        results["gamma"]["uplift"].append(uplift)

    print("Sensitivity analysis complete.")
    plot_sensitivity_results(results)


def plot_sensitivity_results(results):
    fig, axs = plt.subplots(1, 3, figsize=(20, 6))
    plt.style.use("seaborn-v0_8-whitegrid")
    params = ["lambda", "beta", "gamma"]
    titles = [
        "Impact of Demand Rate (λ)",
        "Impact of Price Sensitivity (β)",
        "Impact of Interaction Strength (γ)",
    ]
    xlabels = [
        "Demand Arrival Rate (λ)",
        "Price Sensitivity Multiplier",
        "Interaction Strength Multiplier",
    ]
    markers = ["o", "s", "^"]
    colors = ["C0", "C1", "C2"]

    for i, param in enumerate(params):
        # Filter out NaN values before plotting
        valid_indices = ~np.isnan(results[param]["uplift"])
        values = np.array(results[param]["values"])[valid_indices]
        uplift = np.array(results[param]["uplift"])[valid_indices]

        if len(values) > 0:  # Only plot if there's valid data
            axs[i].plot(
                values, uplift, marker=markers[i], linestyle="-", color=colors[i]
            )
            axs[i].set_title(titles[i], fontsize=14)
            axs[i].set_xlabel(xlabels[i], fontsize=12)
            axs[i].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
            if i == 0:
                axs[i].set_ylabel("Avg. Profit Uplift (ADP vs. Fixed)", fontsize=12)
        else:
            axs[i].set_title(titles[i] + " (No data)", fontsize=14)
            axs[i].set_xlabel(xlabels[i], fontsize=12)
            print(
                f"Warning: No valid data to plot for sensitivity analysis of {param}."
            )

    fig.suptitle(
        "Sensitivity Analysis of ADP Policy Performance (vs. Fixed Policy)",
        fontsize=18,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("sensitivity_analysis.png", dpi=300)
    print("\nSaved sensitivity analysis plot to 'sensitivity_analysis.png'")
    plt.show()


# --- 10. MAIN EXECUTION ---
if __name__ == "__main__":

    base_config = SimulationConfig()

    # --- PART 1: Generate Log-Likelihood Plot ---
    # run_log_likelihood_plot(base_config)

    # --- PART 2: Run Sensitivity Analysis ---
    # run_sensitivity_analysis(base_config)

    # --- PART 3: Run 5-Policy Comparison Bar Chart ---
    # This generates 'ablationstudies.png' comparing ADP, Heuristic, Myopic, Linear Decay, Fixed
    # run_five_policy_comparison_bar(base_config)

    # --- PART 4: Run Main Policy Comparison (Cumulative Profit Plot) ---
    # This generates the main KPI table and 'monte_carlo_profit_comparison.png'
    run_main_simulation(base_config)

    print("\n-All simulations done ....")

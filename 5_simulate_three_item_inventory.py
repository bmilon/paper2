import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve, minimize
from itertools import combinations
import warnings  # Import warnings

# Suppress runtime warnings for cleaner output
warnings.filterwarnings("ignore", category=RuntimeWarning)
# Optional: Format pandas output if used (though not strictly needed here)
# import pandas as pd
# pd.set_option('display.float_format', '{:,.2f}'.format)


class SimulationConfig:
    """A container for all simulation parameters."""

    N_SKUS = 3
    K_EPOCHS = 100
    LAMBDA = 10.0
    RHO_SAFETY_FACTOR = 0.95  # Needed for Heuristic
    DELTA_MAX_PRICE_CHANGE = 0.50
    ETA_COMMISSION = 0.10  # Platform commission from paper (Eq 6)

    SKU_NAMES = ["Milk", "Butter", "Bread"]
    INITIAL_INVENTORY = np.array([100, 80, 120])
    EXPIRY_EPOCHS = np.array([48, 150, 72])
    COSTS = np.array([2.0, 3.0, 1.5])
    SALVAGE_VALUES = np.array([-0.5, 0.5, 0.0])

    # For one_shot_sim, these are the fixed parameters used
    ALPHAS = np.array([2.5, 2.0, 2.2])
    BETAS = np.array([1.5, 1.0, 1.2])
    GAMMA = np.array([[0.0, 0.2, 0.5], [0.2, 0.0, 1.2], [0.5, 1.2, 0.0]])
    INITIAL_PRICES = np.array([3.5, 4.5, 2.8])

    # Derived parameter for ADP Heuristic
    INITIAL_MARGINS = (INITIAL_PRICES - COSTS) * (1 - ETA_COMMISSION)


def get_all_baskets(n_skus):
    """Generates a list of all 2^N - 1 possible baskets."""
    sku_indices = list(range(n_skus))
    baskets = []
    for i in range(1, n_skus + 1):
        for combo in combinations(sku_indices, i):
            baskets.append(list(combo))
    return baskets


def calculate_basket_utilities(prices, available_skus_mask, config):
    """
    Calculates utilities for all available baskets.
    Uses parameters directly from the single 'config' object.
    """
    all_baskets = get_all_baskets(config.N_SKUS)
    basket_utilities = []
    valid_baskets_indices = []

    gamma_matrix = config.GAMMA  # Use the gamma from the config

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

    # Clip utilities before returning to prevent potential overflow later
    return np.clip(np.array(basket_utilities), -700, 700), valid_baskets_indices


def calculate_expected_demand(prices, available_skus_mask, config):
    """
    Calculates the expected demand D_i(p_t) for all items.
    Uses parameters directly from the single 'config' object.
    """
    basket_utils, valid_basket_indices = calculate_basket_utilities(
        prices, available_skus_mask, config
    )

    # Check if basket_utils is empty (e.g., no items available)
    if basket_utils.size == 0:
        return np.zeros(config.N_SKUS)

    exp_utils = np.exp(basket_utils)  # Utilities are already clipped
    denominator = 1.0 + np.sum(exp_utils)

    if denominator == 0 or np.isinf(denominator) or np.isnan(denominator):
        return np.zeros(config.N_SKUS)  # Avoid division issues

    basket_probs = exp_utils / denominator

    expected_demand_per_arrival = np.zeros(config.N_SKUS)
    all_baskets = get_all_baskets(config.N_SKUS)
    valid_baskets = [all_baskets[i] for i in valid_basket_indices]

    for i, basket in enumerate(valid_baskets):
        for item_idx in basket:
            expected_demand_per_arrival[item_idx] += basket_probs[i]

    return expected_demand_per_arrival * config.LAMBDA


# --- 3. PRICING POLICY FUNCTIONS (Corrected Signatures/Calls) ---


def adp_based_policy(
    t, prev_prices, current_inventory, available_skus_mask, config, base_config=None
):  # Added base_config default
    """ADP Policy - uses the single config object."""
    # If base_config wasn't passed (as in one_shot_sim), use config
    if base_config is None:
        base_config = config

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
        # Pass only the necessary config
        expected_demand = calculate_expected_demand(prices, available_skus_mask, config)

        profit_margin = (1 - config.ETA_COMMISSION) * prices - config.COSTS
        immediate_profit = np.sum(profit_margin * expected_demand * available_skus_mask)
        opportunity_cost = np.sum(w_t_plus_1 * expected_demand * available_skus_mask)
        total_value = immediate_profit - opportunity_cost
        return -total_value

    lower_bound = np.maximum(0, prev_prices - config.DELTA_MAX_PRICE_CHANGE)
    upper_bound = prev_prices + config.DELTA_MAX_PRICE_CHANGE
    bounds = list(zip(lower_bound, upper_bound))
    initial_guess = prev_prices
    try:
        result = minimize(objective, initial_guess, method="SLSQP", bounds=bounds)
        final_prices = (
            np.maximum(0, result.x) if result.success else np.maximum(0, prev_prices)
        )
    except Exception:
        final_prices = np.maximum(0, prev_prices)
    return final_prices


def heuristic_pricing_policy(
    t, prev_prices, current_inventory, available_skus_mask, config, base_config=None
):  # Added base_config default
    """Heuristic Policy - uses the single config object."""
    if base_config is None:
        base_config = config  # Use config if base_config not passed

    remaining_epochs = config.EXPIRY_EPOCHS - t
    tau = np.maximum(1, remaining_epochs)
    target_demand = np.zeros_like(current_inventory)
    active_mask = available_skus_mask & (tau > 0)
    if hasattr(config, "RHO_SAFETY_FACTOR"):
        target_demand[active_mask] = (
            config.RHO_SAFETY_FACTOR * current_inventory[active_mask] / tau[active_mask]
        )
    else:
        target_demand[active_mask] = current_inventory[active_mask] / tau[active_mask]

    def objective_function(prices):
        prices = np.maximum(0, prices)
        # Pass only the necessary config
        expected_demand = calculate_expected_demand(prices, available_skus_mask, config)
        error = (expected_demand - target_demand) * available_skus_mask
        return error  # fsolve finds roots

    initial_guess = prev_prices
    try:
        unconstrained_prices, infodict, ier, mesg = fsolve(
            objective_function, initial_guess, full_output=True
        )
        if ier != 1:
            unconstrained_prices = prev_prices
    except Exception:
        unconstrained_prices = prev_prices
    lower_bound = np.maximum(0, prev_prices - config.DELTA_MAX_PRICE_CHANGE)
    upper_bound = prev_prices + config.DELTA_MAX_PRICE_CHANGE
    prices = np.clip(unconstrained_prices, lower_bound, upper_bound)
    return np.maximum(0, prices)


def myopic_pricing_policy(
    t, prev_prices, current_inventory, available_skus_mask, config, base_config=None
):  # Added base_config default
    """Myopic Policy - uses the single config object."""
    if base_config is None:
        base_config = config  # Use config if base_config not passed

    def objective(prices):
        prices = np.maximum(0, prices)
        # Pass only the necessary config
        expected_demand = calculate_expected_demand(prices, available_skus_mask, config)
        profit_margin = (1 - config.ETA_COMMISSION) * prices - config.COSTS
        immediate_profit = np.sum(profit_margin * expected_demand * available_skus_mask)
        return -immediate_profit

    lower_bound = np.maximum(0, prev_prices - config.DELTA_MAX_PRICE_CHANGE)
    upper_bound = prev_prices + config.DELTA_MAX_PRICE_CHANGE
    bounds = list(zip(lower_bound, upper_bound))
    initial_guess = prev_prices
    try:
        result = minimize(objective, initial_guess, method="SLSQP", bounds=bounds)
        final_prices = (
            np.maximum(0, result.x) if result.success else np.maximum(0, prev_prices)
        )
    except Exception:
        final_prices = np.maximum(0, prev_prices)
    return final_prices


def linear_decay_pricing_policy(
    t, prev_prices, current_inventory, available_skus_mask, config, base_config=None
):  # Added base_config default
    """Linear Decay - uses the single config object."""
    if base_config is None:
        base_config = config  # Use config if base_config not passed

    prices = np.zeros(config.N_SKUS)
    for i in range(config.N_SKUS):
        start_price = config.INITIAL_PRICES[i]
        end_price = config.COSTS[i]
        expiry = config.EXPIRY_EPOCHS[i]
        # Handle expiry=0 case
        if expiry <= 0:
            prices[i] = end_price
        elif t >= expiry:
            prices[i] = end_price
        else:
            prices[i] = start_price - (start_price - end_price) * (t / expiry)
    return prices


def fixed_pricing_policy(
    t, prev_prices, current_inventory, available_skus_mask, config, base_config=None
):  # Added base_config default
    """Fixed Prices - uses the single config object."""
    if base_config is None:
        base_config = config  # Use config if base_config not passed
    return config.INITIAL_PRICES


# --- 4. MAIN SIMULATION ENGINE (Corrected Calls) ---


def run_simulation_with_policy(policy_func, config):
    inventory_history = np.zeros((config.K_EPOCHS + 1, config.N_SKUS))
    price_history = np.zeros((config.K_EPOCHS, config.N_SKUS))
    profit_history = np.zeros(config.K_EPOCHS)
    inventory_history[0, :] = config.INITIAL_INVENTORY
    current_prices = config.INITIAL_PRICES

    spoiled_inventory = np.zeros(config.N_SKUS)
    stockout_epochs = np.zeros(config.N_SKUS)

    for t in range(config.K_EPOCHS):
        current_inventory = inventory_history[t, :]

        for i in range(config.N_SKUS):
            if t == config.EXPIRY_EPOCHS[i]:
                spoiled_inventory[i] = current_inventory[i]
            # Stockout definition: inventory hits 0 *before* expiry
            if current_inventory[i] <= 0 and t < config.EXPIRY_EPOCHS[i]:
                stockout_epochs[i] += 1  # Count epochs it remains stocked out

        remaining_epochs = config.EXPIRY_EPOCHS - t
        available_skus_mask = (current_inventory > 0) & (remaining_epochs > 0)

        if not np.any(available_skus_mask):
            # If nothing is available, fill remaining history and break
            price_history[t:, :] = np.nan
            profit_history[t:] = 0
            inventory_history[t + 1 :, :] = inventory_history[
                t, :
            ]  # Keep last inventory state
            break

        # Pass only the single 'config' object
        optimal_prices = policy_func(
            t, current_prices, current_inventory, available_skus_mask, config
        )

        sim_prices = np.where(
            available_skus_mask, optimal_prices, 999
        )  # Use placeholder for utility calc
        price_history[t, :] = np.where(
            available_skus_mask, optimal_prices, np.nan
        )  # Store NaN if unavailable
        current_prices = optimal_prices

        realized_sales = np.zeros(config.N_SKUS)
        num_arrivals = np.random.poisson(config.LAMBDA)
        if num_arrivals > 0 and np.any(available_skus_mask):
            # Pass only the single 'config' object
            basket_utils, valid_basket_indices = calculate_basket_utilities(
                sim_prices, available_skus_mask, config
            )

            if basket_utils.size > 0:  # Proceed only if there are valid baskets
                exp_utils = np.exp(basket_utils)  # Already clipped in utility function
                denominator = 1.0 + np.sum(exp_utils)
                if denominator == 0 or np.isinf(denominator) or np.isnan(denominator):
                    basket_probs = np.zeros_like(exp_utils)
                    prob_no_purchase = 1.0
                else:
                    basket_probs = exp_utils / denominator
                    prob_no_purchase = 1.0 / denominator

                full_probs = np.append(basket_probs, prob_no_purchase)
                full_probs = np.maximum(0, full_probs)
                prob_sum = np.sum(full_probs)
                if prob_sum > 0:
                    full_probs /= prob_sum
                else:
                    full_probs = np.zeros_like(full_probs)
                    full_probs[-1] = 1.0

                all_baskets = get_all_baskets(config.N_SKUS)
                valid_baskets = [all_baskets[i] for i in valid_basket_indices]
                choice_indices = list(range(len(valid_baskets))) + [-1]

                if len(full_probs) == len(choice_indices):
                    chosen_outcomes = np.random.choice(
                        choice_indices, size=num_arrivals, p=full_probs
                    )
                    for outcome in chosen_outcomes:
                        if outcome != -1:
                            for item_idx in valid_baskets[outcome]:
                                realized_sales[item_idx] += 1
                else:
                    print(
                        f"Warning: Prob/Choice length mismatch at t={t}. Skipping sales."
                    )
            # else: No valid baskets, realized_sales remains zero

        realized_sales = np.minimum(realized_sales, current_inventory)
        revenue = np.sum(
            realized_sales * current_prices * available_skus_mask
        )  # Use current_prices, mask sales if unavailable
        procurement_cost = np.sum(realized_sales * config.COSTS)
        commission = revenue * config.ETA_COMMISSION
        profit_history[t] = revenue - procurement_cost - commission
        inventory_history[t + 1, :] = current_inventory - realized_sales

    final_inventory = inventory_history[-1, :]
    total_salvage = np.sum(final_inventory * config.SALVAGE_VALUES)
    # Sum only the valid profit history entries (before potential early break)
    total_profit = np.sum(profit_history[: t + 1]) + total_salvage  # Use 't' from loop

    total_initial_inventory = np.sum(config.INITIAL_INVENTORY)
    spoilage_rate = (
        np.sum(spoiled_inventory) / total_initial_inventory
        if total_initial_inventory > 0
        else 0
    )
    lifespan_epochs = np.maximum(1, config.EXPIRY_EPOCHS)
    per_sku_stockout_rates = stockout_epochs / lifespan_epochs
    avg_stockout_rate = np.mean(per_sku_stockout_rates)

    # Pad price history if simulation ended early
    if t < config.K_EPOCHS - 1:
        price_history[t + 1 :, :] = np.nan

    return {
        "prices": price_history,
        "inventory": inventory_history,
        "profit": profit_history,
        "total_profit": total_profit,
        "spoilage_rate": spoilage_rate,
        "stockout_rate": avg_stockout_rate,
    }


# --- 5. RESULTS SUMMARY AND PLOTTING ---


def print_kpi_table(results_dict):
    print("\n--- 📊 Simulation Results Summary ---")
    if "Fixed Prices" not in results_dict or results_dict["Fixed Prices"] is None:
        print("Error: Fixed Prices policy results missing, cannot calculate uplift.")
        baseline_profit = 0
    else:
        baseline_profit = results_dict["Fixed Prices"]["total_profit"]

    header = f"{'Policy':<25} | {'Total Profit':>15} | {'Profit Uplift':>15} | {'Spoilage Rate':>15} | {'Stockout Rate':>15}"
    print(header)
    print("-" * len(header))

    policy_order = [
        "ADP-based Policy",
        "Heuristic Policy",
        "Myopic Policy",
        "Linear Decay",
        "Fixed Prices",
    ]
    for name in policy_order:
        if name in results_dict and results_dict[name] is not None:
            results = results_dict[name]
            profit = results["total_profit"]
            # Handle baseline profit being zero or negative
            uplift = (
                ((profit - baseline_profit) / abs(baseline_profit) * 100)
                if baseline_profit != 0
                else (np.inf if profit > 0 else (-np.inf if profit < 0 else 0))
            )
            spoilage = results["spoilage_rate"] * 100
            stockout = results["stockout_rate"] * 100
            row = f"{name:<25} | ${profit:>14,.2f} | {uplift:>14.1f}% | {spoilage:>14.1f}% | {stockout:>14.1f}%"
            print(row)
        else:
            print(f"{name:<25} | {'N/A':>15} | {'N/A':>15} | {'N/A':>15} | {'N/A':>15}")


def plot_results(results_dict, config):
    fig, axs = plt.subplots(3, 1, figsize=(12, 18), sharex=True)
    epochs_full = range(config.K_EPOCHS)  # Full range for plotting axis
    plt.style.use("seaborn-v0_8-whitegrid")

    # Plot 1: Prices for ADP Policy
    axs[0].set_title("Dynamic SKU Prices Over Time (ADP-based Policy)")
    axs[0].set_ylabel("Price ($)")
    axs[0].grid(True, which="both", linestyle="--", linewidth=0.5)
    plotted_expiry_labels = set()
    if (
        "ADP-based Policy" in results_dict
        and results_dict["ADP-based Policy"] is not None
    ):
        prices_adp = results_dict["ADP-based Policy"]["prices"]
        epochs_prices = range(prices_adp.shape[0])  # Actual length of price data
        for i in range(config.N_SKUS):
            (price_line,) = axs[0].plot(
                epochs_prices, prices_adp[:, i], label=f"{config.SKU_NAMES[i]} Price"
            )
            line_color = price_line.get_color()
            expiry_label = f"{config.SKU_NAMES[i]} Expiry"
            if expiry_label not in plotted_expiry_labels:
                axs[0].axvline(
                    x=config.EXPIRY_EPOCHS[i],
                    color=line_color,
                    linestyle="--",
                    alpha=0.6,
                    label=expiry_label,
                )
                plotted_expiry_labels.add(expiry_label)
            else:
                axs[0].axvline(
                    x=config.EXPIRY_EPOCHS[i],
                    color=line_color,
                    linestyle="--",
                    alpha=0.6,
                )
    else:
        print("Warning: ADP-based Policy results missing for price plot.")
    axs[0].legend()
    axs[0].set_xlim(0, config.K_EPOCHS)  # Ensure x-axis covers full range

    # Plot 2: Inventory for ADP Policy
    axs[1].set_title("Inventory Levels Over Time (ADP-based Policy)")
    axs[1].set_ylabel("Units in Stock")
    axs[1].grid(True, which="both", linestyle="--", linewidth=0.5)
    if (
        "ADP-based Policy" in results_dict
        and results_dict["ADP-based Policy"] is not None
    ):
        inventory_adp = results_dict["ADP-based Policy"]["inventory"]
        epochs_inv = range(
            inventory_adp.shape[0]
        )  # Actual length of inventory data (K+1)
        for i in range(config.N_SKUS):
            axs[1].plot(
                epochs_inv,
                inventory_adp[:, i],
                label=f"{config.SKU_NAMES[i]} Inventory",
            )
    else:
        print("Warning: ADP-based Policy results missing for inventory plot.")
    axs[1].legend()
    axs[1].set_xlim(0, config.K_EPOCHS)  # Ensure x-axis covers full range

    # Plot 3: COMPARATIVE Cumulative Profit
    axs[2].set_title("Comparative Cumulative Profit of Pricing Policies")
    axs[2].set_ylabel("Total Profit ($)")
    axs[2].set_xlabel("Time Epoch")
    axs[2].grid(True, which="both", linestyle="--", linewidth=0.5)

    policy_styles = {
        "ADP-based Policy": ("C0", "-", 2.5),
        "Heuristic Policy": ("C4", "--", 2.0),
        "Myopic Policy": ("C1", "-.", 2.0),
        "Linear Decay": ("C2", ":", 2.0),
        "Fixed Prices": ("C3", ":", 2.0),
    }
    policy_order = [
        "ADP-based Policy",
        "Heuristic Policy",
        "Myopic Policy",
        "Linear Decay",
        "Fixed Prices",
    ]

    for name in policy_order:
        if name in results_dict and results_dict[name] is not None:
            results = results_dict[name]
            color, style, width = policy_styles.get(name, ("k", "-", 1.5))
            profit_hist = results["profit"]
            epochs_profit = range(
                len(profit_hist)
            )  # Use actual length of profit history
            if len(profit_hist) > 0:  # Only plot if there's data
                cum_profit = np.cumsum(profit_hist)
                label = f'{name} (Total: ${results["total_profit"]:.2f})'
                axs[2].plot(
                    epochs_profit,
                    cum_profit,
                    label=label,
                    linestyle=style,
                    linewidth=width,
                    color=color,
                )
            else:
                print(f"Warning: Profit history for {name} is empty. Skipping plot.")
        else:
            print(f"Warning: Results for policy '{name}' not found. Skipping plot.")

    axs[2].legend()
    axs[2].set_xlim(0, config.K_EPOCHS)  # Ensure x-axis covers full range

    plt.tight_layout()
    plt.savefig("policy_comparison.png", dpi=300)
    print("\nSaved policy comparison plot to 'policy_comparison.png'")
    plt.show()


if __name__ == "__main__":
    config = SimulationConfig()

    policies = {
        "ADP-based Policy": adp_based_policy,
        "Heuristic Policy": heuristic_pricing_policy,
        "Myopic Policy": myopic_pricing_policy,
        "Linear Decay": linear_decay_pricing_policy,
        "Fixed Prices": fixed_pricing_policy,
    }

    all_results = {}
    for name, func in policies.items():
        print(f"\nRunning simulation with {name} policy...")
        try:  # Add error handling for the entire simulation run
            all_results[name] = run_simulation_with_policy(func, config)
        except Exception as e:
            print(f"ERROR: Simulation failed for policy '{name}': {e}")
            all_results[name] = None  # Mark as failed

    print_kpi_table(all_results)
    plot_results(all_results, config)

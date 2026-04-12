import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from itertools import combinations
import warnings

# Suppress runtime warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)


class Config:
    N_SKUS = 2
    SKU_NAMES = ["Milk", "Bread"]

    # Base parameters (from paper)
    ALPHAS = np.array([2.5, 2.2])
    BETAS = np.array([1.5, 1.0])
    COSTS = np.array([2.0, 1.5])
    ETA_COMMISSION = 0.10
    LAMBDA = 10.0  # Assumed arrival rate

    # We will vary this gamma
    GAMMA_MB = 0.0


def get_all_baskets(n_skus):
    sku_indices = list(range(n_skus))
    baskets = []
    for i in range(1, n_skus + 1):
        for combo in combinations(sku_indices, i):
            baskets.append(list(combo))
    return baskets


def calculate_basket_utilities(prices, available_skus_mask, config):
    """Calculates utilities for all available baskets."""
    all_baskets = get_all_baskets(config.N_SKUS)
    basket_utilities = []
    valid_baskets_indices = []

    # Get the gamma matrix for 2 SKUs
    gamma_matrix = np.array([[0.0, config.GAMMA_MB], [config.GAMMA_MB, 0.0]])

    for i, basket in enumerate(all_baskets):
        is_valid = all(available_skus_mask[item_idx] for item_idx in basket)
        if not is_valid:
            continue

        valid_baskets_indices.append(i)
        item_utility = 0
        interaction_utility = 0

        for item_idx in basket:
            item_utility += (
                config.ALPHAS[item_idx] - config.BETAS[item_idx] * prices[item_idx]
            )
        if len(basket) > 1:
            for item1, item2 in combinations(basket, 2):
                interaction_utility += gamma_matrix[item1, item2]

        basket_utilities.append(item_utility + interaction_utility)

    return np.array(basket_utilities), valid_baskets_indices


def calculate_expected_demand(prices, available_skus_mask, config):
    """Calculates the expected demand D_i(p_t) for all items."""
    basket_utils, valid_basket_indices = calculate_basket_utilities(
        prices, available_skus_mask, config
    )

    exp_utils = np.exp(basket_utils)
    denominator = 1.0 + np.sum(exp_utils)
    basket_probs = exp_utils / denominator

    expected_demand_per_arrival = np.zeros(config.N_SKUS)
    all_baskets = get_all_baskets(config.N_SKUS)
    valid_baskets = [all_baskets[i] for i in valid_basket_indices]

    for i, basket in enumerate(valid_baskets):
        for item_idx in basket:
            expected_demand_per_arrival[item_idx] += basket_probs[i]

    return expected_demand_per_arrival * config.LAMBDA


def get_max_myopic_profit(available_skus_mask, config):
    """
    Finds the optimal prices and max immediate profit
    given an availability mask.
    """

    def objective(prices):
        prices = np.maximum(0, prices)

        # Only calculate demand for available items
        expected_demand = calculate_expected_demand(prices, available_skus_mask, config)

        profit_margin = (1 - config.ETA_COMMISSION) * prices - config.COSTS

        immediate_profit = np.sum(profit_margin * expected_demand * available_skus_mask)

        return -immediate_profit  # Return negative for minimizer

    initial_guess = np.array([3.0, 2.0])
    bounds = []
    for i in range(config.N_SKUS):
        if available_skus_mask[i]:
            bounds.append((config.COSTS[i], 10.0))  # Price between cost and 10
        else:
            bounds.append((0.0, 0.0))  # Price is 0 if not available

    result = minimize(objective, initial_guess, method="SLSQP", bounds=bounds)

    max_profit = -result.fun
    return max_profit


def run_gamma_sensitivity():
    """
    Calculates the shadow price of Milk as a function of the
    Milk-Bread interaction parameter (gamma).
    """

    base_config = Config()

    # X-axis: Vary gamma from substitute to complement
    gamma_range = np.linspace(-2.0, 2.0, 21)

    # Y-axis: Store the shadow price
    shadow_prices = []

    for gamma in gamma_range:
        print(f"  Calculating for gamma = {gamma:.2f}...")
        base_config.GAMMA_MB = gamma

        mask_only_B = np.array([False, True])
        V_0_1 = get_max_myopic_profit(mask_only_B, base_config)

        mask_M_and_B = np.array([True, True])
        V_1_1 = get_max_myopic_profit(mask_M_and_B, base_config)

        # shadown price of Milk is the incremental profit from having Milk available when Bread is available
        shadow_price_M = V_1_1 - V_0_1
        shadow_prices.append(shadow_price_M)

    print("Analysis complete.")
    return gamma_range, shadow_prices


def plot_sensitivity_results(gamma_range, shadow_prices):
    """Plots the shadow price sensitivity."""

    plt.figure(figsize=(8, 6))
    plt.style.use("seaborn-v0_8-whitegrid")

    plt.plot(gamma_range, shadow_prices, marker="o", linestyle="-", color="C0")

    plt.axvline(x=0, color="k", linestyle="--", alpha=0.5)
    plt.text(
        -1.0,
        np.min(shadow_prices),
        "Substitutes\n($\gamma < 0$)",
        ha="center",
        style="italic",
        color="gray",
    )
    plt.text(
        1.0,
        np.min(shadow_prices),
        "Complements\n($\gamma > 0$)",
        ha="center",
        style="italic",
        color="gray",
    )

    plt.title("Sensitivity of Shadow Price to Interaction Strength", fontsize=16)
    plt.xlabel("Interaction Strength ($\gamma_{Milk, Bread}$)", fontsize=12)
    plt.ylabel("Shadow Price of Milk ($w_{Milk}$)", fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("gamma_sensitivity.png", dpi=300)
    print("\nSaved sensitivity plot to 'gamma_sensitivity.png'")
    plt.show()


if __name__ == "__main__":
    gamma_values, shadow_price_values = run_gamma_sensitivity()
    plot_sensitivity_results(gamma_values, shadow_price_values)

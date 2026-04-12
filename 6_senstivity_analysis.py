import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy.optimize import fsolve
from itertools import combinations
import warnings

# Suppress optimization warnings for a cleaner output
warnings.filterwarnings("ignore", category=RuntimeWarning)


class SimulationConfig:
    N_SKUS = 3
    K_EPOCHS = 100
    N_MONTE_CARLO_RUNS = (
        50  # Number of runs for each parameter setting for stable results
    )

    LAMBDA = 10.0  # This will be the default/central value
    RHO_SAFETY_FACTOR = 0.95
    DELTA_MAX_PRICE_CHANGE = 0.50

    SKU_NAMES = ["Milk", "Butter", "Bread"]
    INITIAL_INVENTORY = np.array([100, 80, 120])
    EXPIRY_EPOCHS = np.array([48, 150, 72])
    COSTS = np.array([2.0, 3.0, 1.5])
    SALVAGE_VALUES = np.array([-0.5, 0.5, 0.0])

    ALPHAS = np.array([2.5, 2.0, 2.2])
    BETAS = np.array([1.5, 1.0, 1.2])  # Default/central values
    GAMMA = np.array(
        [[0.0, 0.2, 0.5], [0.2, 0.0, 1.2], [0.5, 1.2, 0.0]]
    )  # Default/central values
    INITIAL_PRICES = np.array([3.5, 4.5, 2.8])


# --- 2. PRICING POLICIES & SIMULATION ENGINE ---
# These functions are required for the analysis but are unchanged from the previous script.
def dynamic_pricing_policy(
    t, prev_prices, current_inventory, available_skus_mask, config
):
    remaining_epochs = config.EXPIRY_EPOCHS - t
    tau = np.maximum(1, remaining_epochs)
    target_demand = (
        config.RHO_SAFETY_FACTOR * current_inventory / tau
    ) * available_skus_mask

    def objective_function(prices):
        expected_demand = calculate_expected_demand(prices, available_skus_mask, config)
        error = expected_demand - target_demand
        return error * available_skus_mask

    initial_guess = prev_prices
    unconstrained_prices, _, ier, _ = fsolve(
        objective_function, initial_guess, full_output=True
    )
    if ier != 1:
        unconstrained_prices = prev_prices
    lower_bound = np.maximum(0, prev_prices - config.DELTA_MAX_PRICE_CHANGE)
    upper_bound = prev_prices + config.DELTA_MAX_PRICE_CHANGE
    prices = np.clip(unconstrained_prices, lower_bound, upper_bound)
    return prices


def fixed_pricing_policy(
    t, prev_prices, current_inventory, available_skus_mask, config
):
    return config.INITIAL_PRICES


def get_all_baskets(n_skus):
    sku_indices = list(range(n_skus))
    baskets = []
    for i in range(1, n_skus + 1):
        for combo in combinations(sku_indices, i):
            baskets.append(list(combo))
    return baskets


def calculate_expected_demand(prices, available_skus_mask, config):
    all_baskets = get_all_baskets(config.N_SKUS)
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
            config.GAMMA[i, j] for i, j in combinations(basket, 2)
        )
        basket_utilities.append(item_utility + interaction_utility)

    exp_utils = np.exp(np.array(basket_utilities))
    denominator = 1.0 + np.sum(exp_utils)
    basket_probs = exp_utils / denominator

    expected_demand_per_arrival = np.zeros(config.N_SKUS)
    valid_baskets = [all_baskets[i] for i in valid_baskets_indices]
    for i, basket in enumerate(valid_baskets):
        for item_idx in basket:
            expected_demand_per_arrival[item_idx] += basket_probs[i]

    return expected_demand_per_arrival * config.LAMBDA


def run_simulation_with_policy(policy_func, config):
    inventory = config.INITIAL_INVENTORY.copy()
    current_prices = config.INITIAL_PRICES.copy()
    total_profit = 0

    for t in range(config.K_EPOCHS):
        remaining_epochs = config.EXPIRY_EPOCHS - t
        available_skus_mask = (inventory > 0) & (remaining_epochs > 0)

        if not np.any(available_skus_mask):
            break

        optimal_prices = policy_func(
            t, current_prices, inventory, available_skus_mask, config
        )
        current_prices = np.where(available_skus_mask, optimal_prices, current_prices)

        expected_demand = calculate_expected_demand(
            current_prices, available_skus_mask, config
        )
        realized_sales = np.random.poisson(expected_demand)
        realized_sales = np.minimum(realized_sales, inventory)

        revenue = np.sum(realized_sales * current_prices)
        cogs = np.sum(realized_sales * config.COSTS)
        total_profit += revenue - cogs
        inventory -= realized_sales

    total_profit += np.sum(inventory * config.SALVAGE_VALUES)
    return total_profit


# --- 3. SENSITIVITY ANALYSIS ENGINE (MODIFIED FOR MONTE CARLO) ---


def run_sensitivity_analysis():
    """Runs simulations across a range of parameter values."""
    base_config = SimulationConfig()

    # Define ranges for parameters
    lambda_range = np.linspace(5, 15, 11)  # Test demand rates from 5 to 15
    beta_multipliers = np.linspace(
        0.5, 1.5, 11
    )  # Test price sensitivity from 50% to 150% of base
    gamma_multipliers = np.linspace(
        0.5, 1.5, 11
    )  # Test interaction strength from 50% to 150% of base

    results = {
        "lambda": {"values": [], "uplift": []},
        "beta": {"values": [], "uplift": []},
        "gamma": {"values": [], "uplift": []},
    }

    print(
        f"--- 🔬 Performing Monte Carlo Sensitivity Analysis ({base_config.N_MONTE_CARLO_RUNS} runs per setting) ---"
    )

    # 1. Analyze Lambda (Demand Arrival Rate)
    print("Analyzing Demand Rate (λ)...")
    for lmbda in lambda_range:
        temp_config = SimulationConfig()
        temp_config.LAMBDA = lmbda

        run_uplifts = []
        for _ in range(temp_config.N_MONTE_CARLO_RUNS):
            profit_dynamic = run_simulation_with_policy(
                dynamic_pricing_policy, temp_config
            )
            profit_fixed = run_simulation_with_policy(fixed_pricing_policy, temp_config)
            uplift = (
                (profit_dynamic - profit_fixed) / profit_fixed
                if profit_fixed != 0
                else 0
            )
            run_uplifts.append(uplift)

        avg_uplift = np.mean(run_uplifts)
        results["lambda"]["values"].append(lmbda)
        results["lambda"]["uplift"].append(avg_uplift)
        print(f"  λ = {lmbda:.2f}, Avg. Uplift = {avg_uplift:.2%}")

    # 2. Analyze Beta (Price Sensitivity)
    print("Analyzing Price Sensitivity (β)...")
    for multiplier in beta_multipliers:
        temp_config = SimulationConfig()
        temp_config.BETAS = base_config.BETAS * multiplier

        run_uplifts = []
        for _ in range(temp_config.N_MONTE_CARLO_RUNS):
            profit_dynamic = run_simulation_with_policy(
                dynamic_pricing_policy, temp_config
            )
            profit_fixed = run_simulation_with_policy(fixed_pricing_policy, temp_config)
            uplift = (
                (profit_dynamic - profit_fixed) / profit_fixed
                if profit_fixed != 0
                else 0
            )
            run_uplifts.append(uplift)

        avg_uplift = np.mean(run_uplifts)
        results["beta"]["values"].append(multiplier)
        results["beta"]["uplift"].append(avg_uplift)
        print(f"  β-multiplier = {multiplier:.2f}, Avg. Uplift = {avg_uplift:.2%}")

    # 3. Analyze Gamma (Interaction Strength)
    print("Analyzing Interaction Strength ...")
    for multiplier in gamma_multipliers:
        temp_config = SimulationConfig()
        temp_config.GAMMA = base_config.GAMMA * multiplier

        run_uplifts = []
        for _ in range(temp_config.N_MONTE_CARLO_RUNS):
            profit_dynamic = run_simulation_with_policy(
                dynamic_pricing_policy, temp_config
            )
            profit_fixed = run_simulation_with_policy(fixed_pricing_policy, temp_config)
            uplift = (
                (profit_dynamic - profit_fixed) / profit_fixed
                if profit_fixed != 0
                else 0
            )
            run_uplifts.append(uplift)

        avg_uplift = np.mean(run_uplifts)
        results["gamma"]["values"].append(multiplier)
        results["gamma"]["uplift"].append(avg_uplift)
        print(f"  γ-multiplier = {multiplier:.2f}, Avg. Uplift = {avg_uplift:.2%}")

    print("Analysis complete.")
    return results


# --- 4. PLOTTING SENSITIVITY RESULTS ---


def plot_sensitivity_results(results):
    """Visualizes the impact of parameter changes on profit uplift."""
    fig, axs = plt.subplots(1, 3, figsize=(20, 6))
    plt.style.use("seaborn-v0_8-whitegrid")

    # Plot for Lambda
    axs[0].plot(
        results["lambda"]["values"],
        results["lambda"]["uplift"],
        marker="o",
        linestyle="-",
        color="C0",
    )
    axs[0].set_title("Impact of Demand Rate (λ)", fontsize=14)
    axs[0].set_xlabel("Demand Arrival Rate (λ)", fontsize=12)
    axs[0].set_ylabel("Avg. Profit Uplift vs. Static Policy", fontsize=12)
    axs[0].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))

    # Plot for Beta
    axs[1].plot(
        results["beta"]["values"],
        results["beta"]["uplift"],
        marker="s",
        linestyle="-",
        color="C1",
    )
    axs[1].set_title("Impact of Price Sensitivity (β)", fontsize=14)
    axs[1].set_xlabel("Price Sensitivity Multiplier", fontsize=12)
    axs[1].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))

    # Plot for Gamma
    axs[2].plot(
        results["gamma"]["values"],
        results["gamma"]["uplift"],
        marker="^",
        linestyle="-",
        color="C2",
    )
    axs[2].set_title("Impact of Interaction Strength (γ)", fontsize=14)
    axs[2].set_xlabel("Interaction Strength Multiplier", fontsize=12)
    axs[2].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))

    fig.suptitle(
        "Sensitivity Analysis of Dynamic Policy Performance (Monte Carlo Results)",
        fontsize=18,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("sensitivity_analysis.png", dpi=300)
    print("\nSaved sensitivity analysis plot to 'sensitivity_analysis.png'")
    plt.show()


# --- MAIN EXECUTION ---
if __name__ == "__main__":
    analysis_results = run_sensitivity_analysis()
    plot_sensitivity_results(analysis_results)

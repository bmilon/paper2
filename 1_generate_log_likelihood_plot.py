import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations
import warnings

"""
The aim of this script is the demonstrate the estimation of item-specific utility parameters (alpha, beta)
using Maximum Likelihood Estimation (MLE), assuming the interaction parameter gammaij is already known.
The generate_mock_data function takes a values for alpha, beta and generates mock historical data of
orders which looks liks ((1,), array([3.6225466 , 4.90273425, 2.38449145])). It says that the customer 
bought first item when the prices of all the three items was this.
"""
# Suppress runtime warnings for cleaner output
warnings.filterwarnings("ignore", category=RuntimeWarning)


# --- 1. CONFIGURATION AND MODEL PARAMETERS ---
class SimulationConfig:
    N_SKUS = 3
    LAMBDA = 10.0  # Not needed for MLE, but part of the class

    SKU_NAMES = ["Milk", "Butter", "Bread"]

    INITIAL_PRICES = np.array([3.5, 4.5, 2.8])

    # We assume the *true* parameters are unknown, but we use
    # some for generating mock data
    ALPHAS_TRUE = np.array([2.5, 2.0, 2.2])
    BETAS_TRUE = np.array([1.5, 1.0, 1.2])

    GAMMA_TRUE = np.array([[0.0, 0.2, 0.5], [0.2, 0.0, 1.2], [0.5, 1.2, 0.0]])

    # We assume these are our fixed estimates from Stage 1
    # For this script, we'll just use the correct gammas
    GAMMA_ESTIMATED = GAMMA_TRUE


# --- 2. DEMAND MODEL FUNCTIONS (from previous scripts) ---


def get_all_baskets(n_skus):
    sku_indices = list(range(n_skus))
    baskets = []
    for i in range(1, n_skus + 1):
        for combo in combinations(sku_indices, i):
            baskets.append(list(combo))
    return baskets


def calculate_expected_demand(prices, available_skus_mask, config, alphas, betas):
    """
    Modified demand function for MLE.
    Uses 'alphas' and 'betas' passed as arguments.
    """
    all_baskets = get_all_baskets(config.N_SKUS)
    basket_utilities = []
    valid_baskets_indices = []

    for i, basket in enumerate(all_baskets):
        if not all(available_skus_mask[item_idx] for item_idx in basket):
            continue
        valid_baskets_indices.append(i)

        # Use the provided alpha/beta parameters
        item_utility = sum(alphas[idx] - betas[idx] * prices[idx] for idx in basket)
        # Use the fixed, estimated gamma
        interaction_utility = sum(
            config.GAMMA_ESTIMATED[i, j] for i, j in combinations(basket, 2)
        )
        basket_utilities.append(item_utility + interaction_utility)

    exp_utils = np.exp(np.array(basket_utilities))
    denominator = 1.0 + np.sum(exp_utils)

    if denominator == 0 or np.isinf(denominator):
        return {}, -np.inf  # Return bad log-likelihood

    basket_probs = exp_utils / denominator

    # Create a probability dictionary for all baskets
    prob_dict = {}
    valid_baskets = [all_baskets[i] for i in valid_baskets_indices]

    total_prob = 0
    for i, basket in enumerate(valid_baskets):
        prob_dict[tuple(sorted(basket))] = basket_probs[i]
        total_prob += basket_probs[i]

    prob_dict[()] = 1.0 - total_prob  # 'No purchase' basket

    return prob_dict, np.log(denominator)  # Return probs and log_sum_exp


def generate_mock_data(config, num_samples=100):
    """Generates a fake historical dataset."""
    print("Generating mock historical data...")
    historical_data = []
    available_mask = np.array([True, True, True])  # Assume all items available

    for _ in range(num_samples):
        # Generate random prices for this transaction
        prices = config.INITIAL_PRICES + np.random.uniform(-0.5, 0.5, config.N_SKUS)
        prices = np.maximum(0.1, prices)  # Ensure non-zero

        # Get the "true" choice probabilities
        prob_dict, _ = calculate_expected_demand(
            prices, available_mask, config, config.ALPHAS_TRUE, config.BETAS_TRUE
        )

        baskets = list(prob_dict.keys())
        probabilities = list(prob_dict.values())

        # Simulate one customer's choice
        chosen_basket_index = np.random.choice(len(baskets), p=probabilities)
        chosen_basket = baskets[chosen_basket_index]

        historical_data.append((chosen_basket, prices))

    print(f"Generated {len(historical_data)} mock transactions.")
    return historical_data


def calculate_log_likelihood(
    params, item_index, historical_data, config, all_alphas, all_betas
):
    """
    Calculates the total log-likelihood for a given set of parameters for ONE item.
    """
    # Get parameters for the item we are testing
    alpha_item, beta_item = params

    # Create the full parameter vectors
    current_alphas = all_alphas.copy()
    current_betas = all_betas.copy()
    current_alphas[item_index] = alpha_item
    current_betas[item_index] = beta_item

    total_log_likelihood = 0
    available_mask = np.array([True, True, True])

    for chosen_basket, prices in historical_data:

        prob_dict, log_sum_exp = calculate_expected_demand(
            prices, available_mask, config, current_alphas, current_betas
        )

        if np.isinf(log_sum_exp):
            return -np.inf  # Invalid parameters

        # Get P(b_chosen)
        chosen_basket_tuple = tuple(sorted(chosen_basket))
        log_prob_chosen_basket = np.log(prob_dict.get(chosen_basket_tuple, 1e-9))

        total_log_likelihood += log_prob_chosen_basket

    return total_log_likelihood


# --- 5. PLOTTING FUNCTION ---


def plot_likelihood_surface(historical_data, config, item_index_to_plot):
    """
    Generates and plots the 2D log-likelihood surface.
    """
    item_name = config.SKU_NAMES[item_index_to_plot]
    print(f"Calculating Log-Likelihood surface for item: {item_name}")

    # We need *some* fixed values for the other items.
    # We'll use the "true" values as a stand-in.
    # In reality, you'd use the MLE estimates for them.
    fixed_alphas = config.ALPHAS_TRUE.copy()
    fixed_betas = config.BETAS_TRUE.copy()

    # Create a grid of values to test
    # Centered around the "true" value for demonstration
    alpha_range = np.linspace(
        fixed_alphas[item_index_to_plot] - 1.0,
        fixed_alphas[item_index_to_plot] + 1.0,
        40,
    )

    beta_range = np.linspace(
        fixed_betas[item_index_to_plot] - 1.0, fixed_betas[item_index_to_plot] + 1.0, 40
    )

    log_likelihood_surface = np.zeros((len(beta_range), len(alpha_range)))

    max_ll = -np.inf
    mle_params = (0, 0)

    # Calculate LL for each point on the grid
    for i, beta_val in enumerate(beta_range):
        for j, alpha_val in enumerate(alpha_range):
            if beta_val <= 0:  # Constrain beta > 0
                ll = -np.inf
            else:
                params = (alpha_val, beta_val)
                ll = calculate_log_likelihood(
                    params,
                    item_index_to_plot,
                    historical_data,
                    config,
                    fixed_alphas,
                    fixed_betas,
                )

            log_likelihood_surface[i, j] = ll

            if ll > max_ll:
                max_ll = ll
                mle_params = (alpha_val, beta_val)

    print(f"Plotting surface...")
    mle_alpha, mle_beta = mle_params

    # Create the plot
    plt.figure(figsize=(10, 8))
    contours = plt.contourf(
        alpha_range, beta_range, log_likelihood_surface, levels=50, cmap="viridis"
    )

    # Add a color bar
    plt.colorbar(contours, label="Log-Likelihood")

    # the mle estimate using sklearn's optimization
    plt.plot(
        mle_alpha,
        mle_beta,
        "r+",
        markersize=15,
        label=f"Max Likelihood (MLE)\nAlpha={mle_alpha:.2f}, Beta={mle_beta:.2f}",
    )

    # Mark the "true" value
    plt.plot(
        config.ALPHAS_TRUE[item_index_to_plot],
        config.BETAS_TRUE[item_index_to_plot],
        "wx",
        markersize=10,
        label=f"True Value (for demo)\nAlpha={config.ALPHAS_TRUE[item_index_to_plot]:.2f}, Beta={config.BETAS_TRUE[item_index_to_plot]:.2f}",
    )

    plt.title(f"Log-Likelihood Surface for {item_name}")
    plt.xlabel(r"Baseline Utility ($\alpha_i$)")
    plt.ylabel(r"Price Sensitivity ($\beta_i$)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig("log_likelihood_surface.png", dpi=300)
    print("Saved plot to 'log_likelihood_surface.png'")
    plt.show()


if __name__ == "__main__":
    config = SimulationConfig()

    mock_data = generate_mock_data(config, num_samples=200)

    plot_likelihood_surface(mock_data, config, item_index_to_plot=0)

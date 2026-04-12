import numpy as np
import matplotlib.pyplot as plt

# Time horizon
T = 10
t = np.arange(T + 1)
V0 = 100
beta = 0.95

# === Panel (a): Perishability effect ===
phi_non = 0.0
phi_med = 0.1
phi_high = 0.3

shadow_non = V0 * (beta * (1 - phi_non)) ** t
shadow_med = V0 * (beta * (1 - phi_med)) ** t
shadow_high = V0 * (beta * (1 - phi_high)) ** t

gamma = 0.3  # strength of substitution
phi = 0.1  # mild perishability for both

# Initialize shadow prices
shadow_A = np.zeros(T + 1)
shadow_B = np.zeros(T + 1)

shadow_A[0], shadow_B[0] = 100, 100

for t_idx in range(T):
    # As one product depletes (simulate depletion), its shadow price declines
    depletion_A = np.exp(-0.2 * t_idx)
    depletion_B = np.exp(-0.05 * t_idx)

    # Substitute effect: when A declines, B’s value rises slightly and vice versa
    shadow_A[t_idx + 1] = (
        beta * (1 - phi) * (shadow_A[t_idx] * depletion_A + gamma * shadow_B[t_idx])
    )
    shadow_B[t_idx + 1] = (
        beta * (1 - phi) * (shadow_B[t_idx] * depletion_B + gamma * shadow_A[t_idx])
    )

# === Plot ===
fig, axes = plt.subplots(1, 1, figsize=(12, 5))

# Panel (a): Perishability
axes.plot(t, shadow_non, label="Non-perishable (ϕ=0)")
axes.plot(t, shadow_med, label="Moderate (ϕ=0.1)")
axes.plot(t, shadow_high, label="High (ϕ=0.3)")
axes.set_xlabel("Time period t")
axes.set_ylabel("Shadow price ∂V_t/∂Q_{i,t}")
axes.set_title("(a) Effect of Perishability")
axes.legend()
axes.grid(True)


plt.grid(True)
plt.tight_layout()
plt.savefig("shadow_price.png", dpi=300)
print("\nSaved shadow plot to 'shadow_price.png'")
plt.show()

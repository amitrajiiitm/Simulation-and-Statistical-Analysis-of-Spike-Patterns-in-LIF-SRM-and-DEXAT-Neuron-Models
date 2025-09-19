import numpy as np
import matplotlib.pyplot as plt 
from scipy.stats import norm, gamma, lognorm 

# Simulation settings
T = 200  # ms
dt = 1.0  # ms
time = np.arange(0, T, dt)
n_trials = 100

# Neuron parameters
v_rest = -65.0
v_reset = -70.0
v_th_0 = -52.0

# Kernel time constants
refractory_decay = 5.0
epsilon_decay = 10.0
theta_decay = 50.0

# SRM Kernels
def eta(t):
    return -10 * np.exp(-t / refractory_decay) * (t >= 0)

def epsilon(t):
    return 5 * np.exp(-t / epsilon_decay) * (t >= 0)

def theta(t):
    return 5 * np.exp(-t / theta_decay) * (t >= 0)

# Varying Current via Gamma Distribution
gamma_shape = 2.0
gamma_scale = 10.0
input_currents = gamma.rvs(gamma_shape, scale=gamma_scale, size=n_trials)

# Storage
all_isis = []
all_spike_counts = []
raster_spikes = []

for trial in range(n_trials):
    I_input = input_currents[trial]

    # Simulate presynaptic Poisson-like spike trains
    np.random.seed(trial)
    spike_rate = I_input / 5
    n_spikes = min(int(spike_rate), len(time) // 2)
    pre_spike_train_0 = np.sort(np.random.choice(time, size=n_spikes, replace=False))
    pre_spike_train_1 = np.sort(np.random.choice(time, size=n_spikes, replace=False))
    presynaptic_spikes = {0: pre_spike_train_0, 1: pre_spike_train_1}
    weights = {0: 3.5, 1: 3.0}

    # Initialize variables
    u = np.zeros_like(time) + v_rest
    v_th = np.zeros_like(time) + v_th_0
    spike_times = []
    should_reset_next = False

    for t_idx, t in enumerate(time):
        if should_reset_next:
            u[t_idx] = v_reset
            v_th[t_idx] = v_th_0 + sum([theta(t - tf) for tf in spike_times])
            should_reset_next = False
            continue

        epsp_sum = sum(
            weights[j] * epsilon(t - spike)
            for j in presynaptic_spikes
            for spike in presynaptic_spikes[j]
        )
        refractory_sum = sum(eta(t - tf) for tf in spike_times)
        current_threshold = v_th_0 + sum(theta(t - tf) for tf in spike_times)
        potential = v_rest + epsp_sum + refractory_sum

        if potential >= current_threshold:
            spike_times.append(t)
            u[t_idx] = 30
            v_th[t_idx] = v_th_0 + sum(theta(t - tf) for tf in spike_times)
            should_reset_next = True
        else:
            u[t_idx] = potential
            v_th[t_idx] = current_threshold

    # ISI and spike count recording
    if len(spike_times) > 1:
        isis = np.diff(spike_times)
        all_isis.extend(isis)
    all_spike_counts.append(len(spike_times))
    raster_spikes.append(spike_times)

# Plot and save distributions
def plot_distribution(data, title, filename):
    if len(data) < 5:
        print(f"[⚠️] Not enough data to fit distribution for: {title}")
        return

    data = np.array(data)
    data = data[np.isfinite(data)]

    plt.figure(figsize=(8, 5))
    bins = np.linspace(min(data), max(data), 30)
    plt.hist(data, bins=bins, density=True, alpha=0.6, label='Data')

    x_margin = (max(data) - min(data)) * 0.1
    x_vals = np.linspace(min(data) - x_margin, max(data) + x_margin, 300)

    print(f"[ℹ️] {title} — count: {len(data)}, mean: {np.mean(data):.2f}, std: {np.std(data):.2f}")

    try:
        mu, std = norm.fit(data)
        plt.plot(x_vals, norm.pdf(x_vals, mu, std), label='Normal', linestyle='--')
    except Exception as e:
        print(f"[❌] Normal fit error: {e}")

    try:
        a, loc, scale = gamma.fit(data)
        gamma_pdf = gamma.pdf(x_vals, a, loc=loc, scale=scale)
        if np.any(np.isfinite(gamma_pdf)):
            plt.plot(x_vals, gamma_pdf, label='Gamma', linestyle='-.')
    except Exception as e:
        print(f"[❌] Gamma fit error: {e}")

    try:
        positive_data = data[data > 0]
        if len(positive_data) > 3:
            shape, loc, scale = lognorm.fit(positive_data, floc=0)
            lognorm_pdf = lognorm.pdf(x_vals, shape, loc=loc, scale=scale)
            if np.any(np.isfinite(lognorm_pdf)):
                plt.plot(x_vals, lognorm_pdf, label='Log-normal', linestyle=':')
    except Exception as e:
        print(f"[❌] Log-normal fit error: {e}")

    plt.title(title)
    plt.xlabel("Value")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()

# Save ISI Distribution
plot_distribution(
    all_isis,
    "Inter-Spike Interval (ISI) Distribution — SRM with Gamma Input",
    "SRM_Gamma_Input_ISI_Distribution.png"
)

# Save Spike Count Distribution
plot_distribution(
    all_spike_counts,
    "Spike Count per Trial Distribution — SRM with Gamma Input",
    "SRM_Gamma_Input_Spike_Count_Distribution.png"
)

# Raster Plot and save
plt.figure(figsize=(10, 6))
plt.eventplot(raster_spikes, colors='black', lineoffsets=1, linelengths=0.8)
plt.title("Raster Plot of Spikes Across Trials — SRM with Gamma Input")
plt.xlabel("Time (ms)")
plt.ylabel("Trial Index")
plt.grid(True)
plt.tight_layout()
plt.savefig("SRM_Gamma_Input_Raster_Plot.png")
plt.show()
import numpy as np 
import matplotlib.pyplot as plt  
import seaborn as sns
from scipy.stats import norm, gamma, lognorm

# Time settings
T = 200  # ms
dt = 1.0
time = np.arange(0, T, dt)

# Neuron parameters
v_rest = -65.0
v_reset = -70.0
v_th_0 = -52.0

# Kernel decay constants
refractory_decay = 5.0
epsilon_decay = 10.0
theta_decay = 50.0

# Kernels
def eta(t): return -10 * np.exp(-t / refractory_decay) * (t >= 0)
def epsilon(t): return 5 * np.exp(-t / epsilon_decay) * (t >= 0)
def theta(t): return 5 * np.exp(-t / theta_decay) * (t >= 0)

# SRM Simulation for given injected current
def simulate_srm(I_injected):
    presynaptic_spikes = {
        0: [20, 40, 50, 65, 80, 95, 110, 120, 140, 160],
        1: [25, 45, 60, 75, 100, 115, 130, 150, 170]
    }
    weights = {0: 3.5, 1: 3.0}
    u = np.zeros_like(time) + v_rest
    v_th = np.zeros_like(time) + v_th_0
    spike_times = []
    should_reset_next = False

    for t_idx, t in enumerate(time):
        if should_reset_next:
            u[t_idx] = v_reset
            v_th[t_idx] = v_th_0 + sum(theta(t - tf) for tf in spike_times)
            should_reset_next = False
            continue

        epsp_sum = sum(
            weights[j] * epsilon(t - spike)
            for j in presynaptic_spikes
            for spike in presynaptic_spikes[j]
        )
        refractory_sum = sum(eta(t - tf) for tf in spike_times)
        current_threshold = v_th_0 + sum(theta(t - tf) for tf in spike_times)
        potential = v_rest + epsp_sum + refractory_sum + I_injected

        if potential >= current_threshold:
            spike_times.append(t)
            u[t_idx] = 30
            v_th[t_idx] = v_th_0 + sum(theta(t - tf) for tf in spike_times)
            should_reset_next = True
        else:
            u[t_idx] = potential
            v_th[t_idx] = current_threshold

    return spike_times

# Log-normal current values
np.random.seed(0)
num_trials = 100
mu_ln, sigma_ln = 1.0, 0.5
currents = np.random.lognormal(mean=mu_ln, sigma=sigma_ln, size=num_trials)

# Run simulations and collect spike data
all_spike_counts = []
all_avg_isis = []
raster_data = []

for I in currents:
    spikes = simulate_srm(I)
    spike_count = len(spikes)
    isi = np.diff(spikes) if len(spikes) > 1 else []
    avg_isi = np.mean(isi) if len(isi) > 0 else 0

    all_spike_counts.append(spike_count)
    all_avg_isis.append(avg_isi)
    raster_data.append(spikes)

# Plotting: Continuous Data (ISI)
def plot_distribution_continuous(data, title, filename):
    data = [x for x in data if x > 0]  # Remove 0 or invalid ISIs
    plt.figure(figsize=(8, 5))

    sns.histplot(data, bins=40, kde=True, stat="density", color='gray', label='Data Histogram')

    x = np.linspace(min(data), max(data), 500)

    # Fit distributions
    mu, std = norm.fit(data)
    shape_g, loc_g, scale_g = gamma.fit(data)
    shape_l, loc_l, scale_l = lognorm.fit(data, floc=0)

    print(f"\nISI Distribution Fits:")
    print("Normal:", mu, std)
    print("Gamma:", shape_g, loc_g, scale_g)
    print("Log-normal:", shape_l, loc_l, scale_l)

    plt.plot(x, norm.pdf(x, mu, std), 'r-', lw=2, label='Normal')
    plt.plot(x, gamma.pdf(x, shape_g, loc_g, scale_g), 'g-', lw=2, label='Gamma')
    plt.plot(x, lognorm.pdf(x, shape_l, loc_l, scale_l), 'b-', lw=2, label='Log-normal')

    plt.title(title)
    plt.xlabel("Average ISI")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()
    plt.close()

# Plotting: Discrete Data (Spike Count)
def plot_distribution_discrete(data, title, filename):
    plt.figure(figsize=(8, 5))

    values, counts = np.unique(data, return_counts=True)
    probs = counts / np.sum(counts)

    plt.bar(values, probs, color='gray', alpha=0.6, label='Empirical PMF')

    x = np.linspace(min(values), max(values), 500)

    mu, std = norm.fit(data)
    shape_g, loc_g, scale_g = gamma.fit(data)
    shape_l, loc_l, scale_l = lognorm.fit(data, floc=0)

    print(f"\nSpike Count Distribution Fits:")
    print("Normal:", mu, std)
    print("Gamma:", shape_g, loc_g, scale_g)
    print("Log-normal:", shape_l, loc_l, scale_l)

    plt.plot(x, norm.pdf(x, mu, std), 'r-', lw=2, label='Normal')
    plt.plot(x, gamma.pdf(x, shape_g, loc_g, scale_g), 'g-', lw=2, label='Gamma')
    plt.plot(x, lognorm.pdf(x, shape_l, loc_l, scale_l), 'b-', lw=2, label='Log-normal')

    plt.title(title)
    plt.xlabel("Spike Count")
    plt.ylabel("Probability")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()
    plt.close()

# Raster Plot
def plot_raster(data, title, filename):
    plt.figure(figsize=(10, 6))
    plt.eventplot(data, colors='red', lineoffsets=1, linelengths=0.8)
    plt.title(title)
    plt.xlabel("Time (ms)")
    plt.ylabel("Trial #")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()
    plt.close()

# ---- Save All Plots ---- #
plot_distribution_continuous(
    all_avg_isis,
    "ISI Distribution - SRM Model with Log-normal Input",
    "srm_log_normal_isi_distribution.png"
)

plot_distribution_discrete(
    all_spike_counts,
    "Spike Count Distribution - SRM Model with Log-normal Input",
    "srm_log_normal_spike_count_distribution.png"
)

plot_raster(
    raster_data,
    "Raster Plot - SRM Model with Log-normal Input",
    "srm_log_normal_raster_plot.png"
)

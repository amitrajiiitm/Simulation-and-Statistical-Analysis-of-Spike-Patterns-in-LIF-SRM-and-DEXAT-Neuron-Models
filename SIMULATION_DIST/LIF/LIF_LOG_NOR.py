import numpy as np  
import matplotlib.pyplot as plt  
from scipy.stats import norm, gamma, lognorm  

# Time parameters
dt = 0.1
T = 50
time = np.arange(0, T, dt)

# Neuron parameters
tau_m = 20
R = 1
v_rest = -70
v_th0 = -55
theta0 = 5
tau_theta = 200
reset_potential = v_rest

# Sample currents from a Log-normal distribution
num_samples = 1000
np.random.seed(0)
mean_log = 5.0       # log-space mean
sigma_log = 0.6      # log-space std deviation
currents = np.random.lognormal(mean=mean_log, sigma=sigma_log, size=num_samples)
currents = np.clip(currents, 1, None)  # Avoid very small or zero current

# Storage
spike_counts = []
average_ISIs = []
raster_data = []

# Simulate neuron for each input current
for I in currents:
    v = np.full_like(time, v_rest, dtype=np.float64)
    v_th = np.full_like(time, v_th0, dtype=np.float64)
    spike_times = []

    for t in range(1, len(time)):
        dv = (R * I - (v[t - 1] - v_rest)) / tau_m * dt
        v[t] = v[t - 1] + dv
        v_th[t] = v_th0 + sum(theta0 * np.exp(-(time[t] - tf) / tau_theta) for tf in spike_times)

        if v[t] >= v_th[t]:
            spike_times.append(time[t])
            v[t] = reset_potential

    spike_counts.append(len(spike_times))
    average_ISIs.append(np.mean(np.diff(spike_times)) if len(spike_times) > 1 else 0)
    raster_data.append(spike_times)

# Convert to arrays
spike_counts = np.array(spike_counts)
average_ISIs = np.array(average_ISIs)

# Filter valid data
valid_ISIs = average_ISIs[average_ISIs > 0]
valid_spike_counts = spike_counts[spike_counts > 0]

# Distribution stats and fitting
def get_distribution_stats(data, dist_name, fit_func):
    params = fit_func(data, floc=0)
    if dist_name == "Normal":
        mean, std = np.mean(data), np.std(data)
        stats = {
            "μ": f"{mean:.2f}",
            "σ": f"{std:.2f}",
            "min": f"{np.min(data):.2f}",
            "max": f"{np.max(data):.2f}"
        }
        return stats, norm.pdf, (mean, std)
    elif dist_name == "Gamma":
        shape, loc, scale = params
        stats = {
            "shape": f"{shape:.2f}",
            "scale": f"{scale:.2f}",
            "min": f"{np.min(data):.2f}",
            "max": f"{np.max(data):.2f}"
        }
        return stats, gamma.pdf, (shape, 0, scale)
    elif dist_name == "Log-normal":
        shape, loc, scale = params
        stats = {
            "σ": f"{shape:.2f}",
            "scale": f"{scale:.2f}",
            "min": f"{np.min(data):.2f}",
            "max": f"{np.max(data):.2f}"
        }
        return stats, lognorm.pdf, (shape, 0, scale)

# Plotting ISI Distribution
plt.figure(figsize=(8, 5))
distributions = [("Normal", norm.fit), ("Gamma", gamma.fit), ("Log-normal", lognorm.fit)]
x_vals_isi = np.linspace(np.min(valid_ISIs) * 0.9, np.max(valid_ISIs) * 1.1, 1000)
for name, fit_func in distributions:
    stats, pdf_func, pdf_params = get_distribution_stats(valid_ISIs, name, fit_func)
    plt.plot(x_vals_isi, pdf_func(x_vals_isi, *pdf_params), label=f"{name}")
    print(f"\n[ISIs] {name} Distribution:")
    for key, value in stats.items():
        print(f"{key}: {value}")

plt.title("ISI Distribution - LIF Model with Log-normal Current Input")
plt.xlabel("Inter-Spike Interval (ms)")
plt.ylabel("Probability Density")
plt.legend()
plt.tight_layout()
plt.savefig("lif_log_normal_isi_distribution.png")
plt.show()
plt.close()

# Plotting Spike Count Distribution
plt.figure(figsize=(8, 5))
x_vals_counts = np.linspace(np.min(valid_spike_counts) * 0.9, np.max(valid_spike_counts) * 1.1, 1000)
for name, fit_func in distributions:
    stats, pdf_func, pdf_params = get_distribution_stats(valid_spike_counts, name, fit_func)
    plt.plot(x_vals_counts, pdf_func(x_vals_counts, *pdf_params), label=f"{name}")
    print(f"\n[Spike Counts] {name} Distribution:")
    for key, value in stats.items():
        print(f"{key}: {value}")

plt.title("Spike Count Distribution - LIF Model with Log-normal Current Input")
plt.xlabel("Spike Count")
plt.ylabel("Probability Density")
plt.legend()
plt.tight_layout()
plt.savefig("lif_log_normal_spike_count_distribution.png")
plt.show()
plt.close()

# Plotting Raster Plot
plt.figure(figsize=(10, 6))
for i, spikes in enumerate(raster_data[::50]):
    plt.vlines(spikes, i + 0.5, i + 1.5, color='black')

plt.title("Raster Plot - LIF Model with Log-normal Current Input")
plt.xlabel("Time (ms)")
plt.ylabel("Neuron Index (every 50th sample)")
plt.tight_layout()
plt.savefig("lif_log_normal_raster_plot.png")
plt.show()
plt.close()    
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
spike_potential = 50
reset_potential = v_rest

# Choose the current distribution
num_samples = 1000
np.random.seed(0)

# 1. Normal distribution for input current
currents = np.random.normal(loc=500, scale=100, size=num_samples)
currents = np.clip(currents, 1, None)  # Ensure current is positive

# Storage
spike_counts = []
average_ISIs = []
raster_data = []

# Simulate Adaptive LIF Neuron for sampled currents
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

# Filter out zeros for distributions
valid_ISIs = average_ISIs[average_ISIs > 0]
valid_spike_counts = spike_counts[spike_counts > 0]

# Helper function for distribution fitting and statistics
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

distributions = [("Normal", norm.fit), ("Gamma", gamma.fit), ("Log-normal", lognorm.fit)]

# --------- Plot 1: ISI Distribution ---------
fig1, ax1 = plt.subplots(figsize=(10, 6))
x_vals_isi = np.linspace(np.min(valid_ISIs) * 0.9, np.max(valid_ISIs) * 1.1, 1000)

for name, fit_func in distributions:
    stats, pdf_func, pdf_params = get_distribution_stats(valid_ISIs, name, fit_func)
    ax1.plot(x_vals_isi, pdf_func(x_vals_isi, *pdf_params), label=f"{name}")
    print(f"\n[ISIs] {name} Distribution:")
    for key, value in stats.items():
        print(f"{key}: {value}")

ax1.set_title("Inter-Spike Interval (ISI) Distributions", pad=20)
ax1.set_xlabel("ISI (ms)")
ax1.set_ylabel("Probability Density")
ax1.legend()
fig1.tight_layout()
fig1.savefig("LIF_ISI_Distribution_Normal_Input.png", dpi=300)

# --------- Plot 2: Spike Count Distribution ---------
fig2, ax2 = plt.subplots(figsize=(10, 6))
x_vals_counts = np.linspace(np.min(valid_spike_counts) * 0.9, np.max(valid_spike_counts) * 1.1, 1000)

for name, fit_func in distributions:
    stats, pdf_func, pdf_params = get_distribution_stats(valid_spike_counts, name, fit_func)
    ax2.plot(x_vals_counts, pdf_func(x_vals_counts, *pdf_params), label=f"{name}")
    print(f"\n[Spike Counts] {name} Distribution:")
    for key, value in stats.items():
        print(f"{key}: {value}")

ax2.set_title("Spike Count Distributions", pad=20)
ax2.set_xlabel("Spike Count")
ax2.set_ylabel("Probability Density")
ax2.legend()
fig2.tight_layout()
fig2.savefig("LIF_Spike_Count_Distribution_Normal_Input.png", dpi=300)

# --------- Plot 3: Raster Plot ---------
fig3, ax3 = plt.subplots(figsize=(12, 8))
for i, spikes in enumerate(raster_data[::50]):  # every 50th neuron
    ax3.vlines(spikes, i + 0.5, i + 1.5, color='black')

ax3.set_title("Raster Plot of Spiking Activity (LIF Model, Normal Input)", pad=20)
ax3.set_xlabel("Time (ms)")
ax3.set_ylabel("Neuron Index (sampled)")
ax3.invert_yaxis()  # Optional for visual clarity
fig3.tight_layout()
fig3.savefig("LIF_Raster_Plot_Normal_Input.png", dpi=300)

# Show all figures
plt.show()         
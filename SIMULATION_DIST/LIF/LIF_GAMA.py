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

# Sample input currents from a Gamma distribution
num_samples = 1000
np.random.seed(0)
shape_param = 5.0
scale_param = 100.0
currents = np.random.gamma(shape=shape_param, scale=scale_param, size=num_samples)
currents = np.clip(currents, 1, None)  # Ensure positive currents

# Storage
spike_counts = []
average_ISIs = []
raster_data = []

# Simulate Adaptive LIF Neuron for each current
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
valid_ISIs = average_ISIs[average_ISIs > 0]
valid_spike_counts = spike_counts[spike_counts > 0]

# Distribution fitting helper
def get_distribution_stats(data, dist_name, fit_func):
    params = fit_func(data, floc=0)
    if dist_name == "Normal":
        mean, std = np.mean(data), np.std(data)
        stats = {"μ": f"{mean:.2f}", "σ": f"{std:.2f}", "min": f"{np.min(data):.2f}", "max": f"{np.max(data):.2f}"}
        return stats, norm.pdf, (mean, std)
    elif dist_name == "Gamma":
        shape, loc, scale = params
        stats = {"shape": f"{shape:.2f}", "scale": f"{scale:.2f}", "min": f"{np.min(data):.2f}", "max": f"{np.max(data):.2f}"}
        return stats, gamma.pdf, (shape, 0, scale)
    elif dist_name == "Log-normal":
        shape, loc, scale = params
        stats = {"σ": f"{shape:.2f}", "scale": f"{scale:.2f}", "min": f"{np.min(data):.2f}", "max": f"{np.max(data):.2f}"}
        return stats, lognorm.pdf, (shape, 0, scale)

# Define distributions
distributions = [("Normal", norm.fit), ("Gamma", gamma.fit), ("Log-normal", lognorm.fit)]

# ----------------- Plot 1: ISI Distribution -----------------
fig1, ax1 = plt.subplots(figsize=(10, 6))
x_vals_isi = np.linspace(np.min(valid_ISIs) * 0.9, np.max(valid_ISIs) * 1.1, 1000)

for name, fit_func in distributions:
    stats, pdf_func, pdf_params = get_distribution_stats(valid_ISIs, name, fit_func)
    ax1.plot(x_vals_isi, pdf_func(x_vals_isi, *pdf_params), label=name)
    print(f"\n[ISI] {name} Distribution:")
    for k, v in stats.items():
        print(f"{k}: {v}")

ax1.set_title("Inter-Spike Interval (ISI) Distribution - LIF Model with Gamma Input")
ax1.set_xlabel("ISI (ms)")
ax1.set_ylabel("Probability Density")
ax1.legend()
fig1.tight_layout()
fig1.savefig("LIF_ISI_Distribution_Gamma_Input.png", dpi=300)

# ----------------- Plot 2: Spike Count Distribution -----------------
fig2, ax2 = plt.subplots(figsize=(10, 6))
x_vals_counts = np.linspace(np.min(valid_spike_counts) * 0.9, np.max(valid_spike_counts) * 1.1, 1000)

for name, fit_func in distributions:
    stats, pdf_func, pdf_params = get_distribution_stats(valid_spike_counts, name, fit_func)
    ax2.plot(x_vals_counts, pdf_func(x_vals_counts, *pdf_params), label=name)
    print(f"\n[Spike Count] {name} Distribution:")
    for k, v in stats.items():
        print(f"{k}: {v}")

ax2.set_title("Spike Count Distribution - LIF Model with Gamma Input")
ax2.set_xlabel("Spike Count")
ax2.set_ylabel("Probability Density")
ax2.legend()
fig2.tight_layout()
fig2.savefig("LIF_Spike_Count_Distribution_Gamma_Input.png", dpi=300)

# ----------------- Plot 3: Raster Plot -----------------
fig3, ax3 = plt.subplots(figsize=(12, 8))
for i, spikes in enumerate(raster_data[::50]):
    ax3.vlines(spikes, i + 0.5, i + 1.5, color='black')

ax3.set_title("Raster Plot - LIF Model with Gamma Input")
ax3.set_xlabel("Time (ms)")
ax3.set_ylabel("Neuron Index (sampled)")
ax3.invert_yaxis()
fig3.tight_layout()
fig3.savefig("LIF_Raster_Plot_Gamma_Input.png", dpi=300)

# Show all plots
plt.show()
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, gamma, lognorm

# Time and neuron parameters
dt = 0.1
T = 1000
time = np.arange(0, T, dt)

tau_m = 20
R = 1
v_rest = -70
v_th_base = -55
spike_potential = 30
reset_potential = v_rest

# DEXAT adaptation params
tau_b1, tau_b2 = 10, 100
beta1, beta2 = 120, 60
rho1 = np.exp(-dt / tau_b1)
rho2 = np.exp(-dt / tau_b2)

# Input current from Normal distribution
np.random.seed(42)
num_neurons = 1000
mu_current = 300
sigma_current = 100
currents = np.random.normal(loc=mu_current, scale=sigma_current, size=num_neurons)
currents = np.clip(currents, a_min=0.01, a_max=None)

# Collect results
num_spikes_list, avg_isi_list, raster_spikes = [], [], []

for I in currents:
    v = np.full_like(time, v_rest)
    v_th = np.full_like(time, v_th_base)
    b1 = np.zeros_like(time)
    b2 = np.zeros_like(time)
    spike_times = []

    for t in range(1, len(time)):
        dv = (R * I - (v[t - 1] - v_rest)) / tau_m * dt
        v[t] = v[t - 1] + dv
        v_th[t] = v_th_base + beta1 * b1[t - 1] + beta2 * b2[t - 1]

        if v[t] >= v_th[t]:
            spike_times.append(time[t])
            b1[t] = rho1 * b1[t - 1] + (1 - rho1)
            b2[t] = rho2 * b2[t - 1] + (1 - rho2)
            v[t] = reset_potential
        else:
            b1[t] = rho1 * b1[t - 1]
            b2[t] = rho2 * b2[t - 1]

    num_spikes = len(spike_times)
    num_spikes_list.append(num_spikes)
    avg_isi = np.mean(np.diff(spike_times)) if num_spikes > 1 else 0
    avg_isi_list.append(avg_isi)
    raster_spikes.append(spike_times)

# Filter out zero values
num_spikes_array = np.array(num_spikes_list)
avg_isi_array = np.array(avg_isi_list)

valid_isis = avg_isi_array[avg_isi_array > 0]
valid_spikes = num_spikes_array[num_spikes_array > 0]

# Summary stats function
def print_stats(data, name):
    stats = {
        "mean": np.mean(data),
        "std": np.std(data),
        "min": np.min(data),
        "max": np.max(data),
        "median": np.median(data),
        "var": np.var(data)
    }
    print(f"\n{name} stats:")
    for k, v in stats.items():
        print(f"{k.title()}: {v:.2f}")
    return stats

isi_stats = print_stats(valid_isis, "ISI")
spike_stats = print_stats(valid_spikes, "Spike Count")

# 1. ISI Distribution
x1 = np.linspace(isi_stats['min'] * 0.9, isi_stats['max'] * 1.1, 1000)
plt.figure(figsize=(10, 6))
plt.hist(valid_isis, bins=50, density=True, alpha=0.6, label='Histogram', color='lightblue')
plt.plot(x1, norm.pdf(x1, isi_stats['mean'], isi_stats['std']), label='Normal')
plt.plot(x1, gamma.pdf(x1, a=2, scale=isi_stats['std']), label='Gamma')
plt.plot(x1, lognorm.pdf(x1, s=0.5, scale=np.exp(np.mean(np.log(valid_isis)))), label='Log-normal')
plt.title("ISI Distribution NORMAL Input Currents")
plt.xlabel("Average ISI (ms)")
plt.ylabel("PDF")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("isi_distribution.png")  # Save plot
plt.show()

# 2. Spike Count Distribution
x2 = np.linspace(spike_stats['min'] * 0.9, spike_stats['max'] * 1.1, 1000)
plt.figure(figsize=(10, 6))
plt.hist(valid_spikes, bins=50, density=True, alpha=0.6, label='Histogram', color='salmon')
plt.plot(x2, norm.pdf(x2, spike_stats['mean'], spike_stats['std']), label='Normal')
plt.plot(x2, gamma.pdf(x2, a=2, scale=spike_stats['std']), label='Gamma')
plt.plot(x2, lognorm.pdf(x2, s=0.5, scale=np.exp(np.mean(np.log(valid_spikes)))), label='Log-normal')
plt.title("Spike Count Distribution NORMAL Input Currents")
plt.xlabel("Spike Count")
plt.ylabel("PDF")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("spike_count_distribution.png")  # Save plot
plt.show()

# 3. Raster Plot
plt.figure(figsize=(12, 6))
for i, spikes in enumerate(raster_spikes[:100]):
    plt.vlines(spikes, i + 0.5, i + 1.5)
plt.title("Raster Plot Normal Input Currents")
plt.xlabel("Time (ms)")
plt.ylabel("Neuron Index")
plt.gca().invert_yaxis()
plt.grid(True)
plt.tight_layout()
plt.savefig("raster_plot.png")  # Save plot
plt.show()
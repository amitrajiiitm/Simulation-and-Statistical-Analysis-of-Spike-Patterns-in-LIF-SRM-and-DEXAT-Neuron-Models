import numpy as np  
import matplotlib.pyplot as plt  
from scipy.stats import norm, gamma, lognorm  

# Time parameters
dt = 0.1  # ms
T = 1000  # ms
time = np.arange(0, T, dt)

# Neuron parameters
tau_m = 20
R = 1
v_rest = -70
v_th_base = -55
spike_potential = 30
reset_potential = v_rest

# DEXAT adaptation parameters
tau_b1 = 10
tau_b2 = 100
beta1 = 120
beta2 = 60
rho1 = np.exp(-dt / tau_b1)
rho2 = np.exp(-dt / tau_b2)

# Sample input currents from a Log-Normal distribution
np.random.seed(42)
num_neurons = 1000
mu_ln = 3.0     # mean of log
sigma_ln = 0.5  # std dev of log
currents = np.random.lognormal(mean=mu_ln, sigma=sigma_ln, size=num_neurons)

# Storage
num_spikes_list = []
avg_isi_list = []
raster_spikes = []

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
    if num_spikes > 1:
        isis = np.diff(spike_times)
        avg_isi = np.mean(isis)
    else:
        avg_isi = 0
    avg_isi_list.append(avg_isi)
    raster_spikes.append(spike_times)

# Convert to arrays and filter out zeros
num_spikes_array = np.array(num_spikes_list)
avg_isi_array = np.array(avg_isi_list)
valid_isis = avg_isi_array[avg_isi_array > 0]
valid_spikes = num_spikes_array[num_spikes_array > 0]

# Utility function to print and return stats
def get_stats(data, name):
    stats = {
        'mean': np.mean(data),
        'std': np.std(data),
        'min': np.min(data),
        'max': np.max(data),
        'median': np.median(data),
        'var': np.var(data)
    }
    print(f"\n--- {name} Statistics ---")
    for k, v in stats.items():
        print(f"{k.capitalize()}: {v:.2f}")
    return stats

isi_stats = get_stats(valid_isis, "ISI")
spike_stats = get_stats(valid_spikes, "Spike Count")

# 1. ISI Distribution Plot
plt.figure(figsize=(10, 6))
x1 = np.linspace(isi_stats['min'] * 0.95, isi_stats['max'] * 1.05, 1000)
plt.hist(valid_isis, bins=50, density=True, alpha=0.6, label='Histogram', color='skyblue')
plt.plot(x1, norm.pdf(x1, isi_stats['mean'], isi_stats['std']), label='Normal', linewidth=2)
plt.plot(x1, gamma.pdf(x1, a=2, scale=isi_stats['std']), label='Gamma', linewidth=2)
plt.plot(x1, lognorm.pdf(x1, s=0.5, scale=np.exp(np.mean(np.log(valid_isis)))), label='Log-normal', linewidth=2)
plt.title("ISI Distribution - DEXAT Neuron (Log-Normal Input)")
plt.xlabel("Average ISI (ms)")
plt.ylabel("PDF")
plt.legend()
plt.grid(True)
textstr_isi = '\n'.join((
    f"Normal - Mean: {isi_stats['mean']:.2f}, Std: {isi_stats['std']:.2f}",
    f"Gamma - Min: {isi_stats['min']:.2f}, Max: {isi_stats['max']:.2f}",
    f"Log-normal - Median: {isi_stats['median']:.2f}, Var: {isi_stats['var']:.2f}"
))
plt.text(0.95, 0.95, textstr_isi, transform=plt.gca().transAxes,
         fontsize=12, verticalalignment='top', horizontalalignment='right',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
plt.tight_layout()
plt.savefig("ISI_Distribution_DEXAT_LogNormal.png")
plt.show()

# 2. Spike Count Distribution Plot
plt.figure(figsize=(10, 6))
x2 = np.linspace(spike_stats['min'] * 0.95, spike_stats['max'] * 1.05, 1000)
plt.hist(valid_spikes, bins=50, density=True, alpha=0.6, label='Histogram', color='orange')
plt.plot(x2, norm.pdf(x2, spike_stats['mean'], spike_stats['std']), label='Normal', linewidth=2)
plt.plot(x2, gamma.pdf(x2, a=2, scale=spike_stats['std']), label='Gamma', linewidth=2)
plt.plot(x2, lognorm.pdf(x2, s=0.5, scale=np.exp(np.mean(np.log(valid_spikes)))), label='Log-normal', linewidth=2)
plt.title("Spike Count Distribution - DEXAT Neuron (Log-Normal Input)")
plt.xlabel("Number of Spikes")
plt.ylabel("PDF")
plt.legend()
plt.grid(True)
textstr_spikes = '\n'.join((
    f"Normal - Mean: {spike_stats['mean']:.2f}, Std: {spike_stats['std']:.2f}",
    f"Gamma - Min: {spike_stats['min']:.2f}, Max: {spike_stats['max']:.2f}",
    f"Log-normal - Median: {spike_stats['median']:.2f}, Var: {spike_stats['var']:.2f}"
))
plt.text(0.95, 0.95, textstr_spikes, transform=plt.gca().transAxes,
         fontsize=12, verticalalignment='top', horizontalalignment='right',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
plt.tight_layout()
plt.savefig("Spike_Count_Distribution_DEXAT_LogNormal.png")
plt.show()

# 3. Raster Plot
plt.figure(figsize=(12, 6))
for i, spikes in enumerate(raster_spikes[:100]):
    plt.vlines(spikes, i + 0.5, i + 1.5)
plt.title("Raster Plot - DEXAT Neuron (Log-Normal Input Currents)")
plt.xlabel("Time (ms)")
plt.ylabel("Neuron Index")
plt.gca().invert_yaxis()
plt.grid(True)
plt.tight_layout()
plt.savefig("Raster_Plot_DEXAT_LogNormal.png")
plt.show()      
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Simulation parameters
k = 10000  # Number of molecules
I0 = 415  # Average intensity value
sigma = 100  # Standard deviation

# Generating data according to a normal distribution
luminescence_values = np.random.normal(loc=I0, scale=sigma, size=k)

# Power distribution for group sizes
alpha = 2.0  # Exponent coefficient
max_group_size = 6

# Calculation of probabilities according to the power distribution
probabilities = np.array([n**-alpha for n in range(1, max_group_size + 1)])
probabilities /= probabilities.sum()

# Drawing of group sizes
group_sizes = np.random.choice(range(1, max_group_size + 1), size=k, p=probabilities)

# Grouping of luminescence values
groups = []
used_indices = set()
i = 0
while i < k:
    if i in used_indices:
        i += 1
        continue
    group_size = group_sizes[i]
    selected_indices = [j for j in range(i, min(i + group_size, k)) if j not in used_indices]
    if selected_indices:
        groups.append(luminescence_values[selected_indices])
        used_indices.update(selected_indices)
    i += group_size

# Counting the number of groups of different sizes
unique, counts = np.unique([len(g) for g in groups], return_counts=True)
group_counts = dict(zip(unique, counts))

# Displaying the number of 1-, 2-, 3-, 4-, and 5-element objects
for size in range(1, max_group_size + 1):
    print(f'Number of {size}-element group: {group_counts.get(size, 0)}')

# Calculation of intensity sums in each group
sum_intensities = [np.sum(group) for group in groups]

# Creating an intensity value histogram
plt.figure(figsize=(8, 5))
plt.hist(luminescence_values, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
plt.axvline(I0, color='red', linestyle='dashed', linewidth=2, label=f'I0 = {I0}')
plt.xlabel("Luminescence intensity")
plt.ylabel("Number of molecules")
plt.title("Luminescence intensity simulation")
plt.legend()
plt.grid()
plt.show()

# Creating a histogram of group intensity sums
plt.figure(figsize=(8, 6))
plt.hist(sum_intensities, bins=80, color='steelblue', alpha=0.6, edgecolor='black')
plt.xlabel('Luminescence intensity [counts]')
plt.ylabel('Counts')
plt.title('Histogram of luminescence intensities')
plt.grid()
plt.subplots_adjust(top=0.85)
plt.show()

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import j1
from scipy.fftpack import fft2, ifft2, fftshift

# Parameters
wavelength = 600e-9
NA = 1.3
magnification = 100
sensor_pixel_size = 6.5e-6
gridsize = 100
size = 1.2e-6

step = size / gridsize
x = np.linspace(-size / 2, size / 2, gridsize)
y = np.linspace(-size / 2, size / 2, gridsize)
X, Y = np.meshgrid(x, y)

# The radius of the first minimum of the Airy function (Rayleigh criterion)
R = 1.22 * wavelength / (2 * NA)


def psf_function(X, Y, wavelength, NA):
    r = np.sqrt(X ** 2 + Y ** 2)
    k = (2 * np.pi) / wavelength
    r_scaled = k * NA * r

    with np.errstate(divide='ignore', invalid='ignore'):
        psf = (2 * j1(r_scaled) / r_scaled) ** 2
    psf[r == 0] = 1  # Uniknięcie NaN w środku Airy'ego
    return psf


# PSF calculation
PSF = psf_function(X, Y, wavelength, NA)


# Creating an input image (several Dirac delta functions arranged symmetrically)
def generate_delta_pattern(gridsize, num_points, distance_nm, step):
    delta = np.zeros((gridsize, gridsize))
    distance_pixels = int(distance_nm / step)
    center = gridsize // 2
    angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False)

    for angle in angles:
        x_offset = int(np.cos(angle) * distance_pixels / 2)
        y_offset = int(np.sin(angle) * distance_pixels / 2)
        delta[center + y_offset, center + x_offset] = 1

    return delta


num_points = 2  # Number of symmetric sources
source_distance = 150e-9  # Distance between sources in meters

delta = generate_delta_pattern(gridsize, num_points, source_distance, step)
# Fourier transform of PSF and input image
PSF_fft = fft2(fftshift(PSF))
delta_fft = fft2(delta)

# Multiplication in the inverse space (interference in the spatial domain)
image_fft = PSF_fft * delta_fft
image_filtered = np.abs(ifft2(image_fft))

# Plotting a graph
im = plt.imshow(
    image_filtered,
    cmap='inferno',
    extent=[-size / 2 * 1e6, size / 2 * 1e6, -size / 2 * 1e6, size / 2 * 1e6],
    vmax=2.0
)

plt.xlabel('Position X [µm]', fontsize=16)
plt.ylabel('Position Y [µm]', fontsize=16)

plt.show()
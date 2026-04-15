import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.gridspec import GridSpec


image_path = "input_image.jpg"         
img = cv2.imread(image_path)
if img is None:
    print("Error: Could not load image. Check the file path.")
    exit()
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)



rows, cols = img_gray.shape
crow, ccol = rows // 2, cols // 2
f = np.fft.fft2(img_gray)
fshift = np.fft.fftshift(f)




fig = plt.figure(figsize=(14, 9))
fig.subplots_adjust(bottom=0.25, top=0.92, left=0.05, right=0.95, hspace=0.25, wspace=0.2)
gs = GridSpec(2, 3, figure=fig, hspace=0.25, wspace=0.15)

     #Axes of images
ax_orig = fig.add_subplot(gs[0, 0])
ax_s_smooth = fig.add_subplot(gs[0, 1])
ax_s_sharpen = fig.add_subplot(gs[0, 2])
ax_f_smooth = fig.add_subplot(gs[1, 0])
ax_f_sharpen = fig.add_subplot(gs[1, 1])
ax_empty = fig.add_subplot(gs[1, 2])   
ax_empty.axis('off')

axes = [ax_orig, ax_s_smooth, ax_s_sharpen, ax_f_smooth, ax_f_sharpen]
for ax in axes:
    ax.axis('off')



titles = ["Original", "Smooth\n(Spatial)", "Sharpen\n(Spatial)",
          "Smooth\n(Freq)", "Sharpen\n(Freq)"]
for ax, title in zip(axes, titles):
    ax.set_title(title, fontsize=11, fontweight='bold', pad=8)



kernel_size = 9
sharp_alpha = 1.5
sharp_beta = -0.5
lowpass_radius = 50
highpass_radius = 50




def spatial_smooth(img, ksize):
    return cv2.GaussianBlur(img, (ksize, ksize), 0)

def spatial_sharpen(img, ksize, alpha, beta):
    blurred = cv2.GaussianBlur(img, (ksize, ksize), 0)
    return cv2.addWeighted(img, alpha, blurred, beta, 0)

def freq_filter(radius, is_highpass=False):
    """Return filtered RGB image using precomputed fshift"""
    Y, X = np.ogrid[:rows, :cols]
    dist = np.sqrt((X - ccol)**2 + (Y - crow)**2)
    if is_highpass:
        mask = dist > radius
    else:
        mask = dist <= radius
    fshift_filtered = fshift * mask
    f_ishift = np.fft.ifftshift(fshift_filtered)
    img_back = np.abs(np.fft.ifft2(f_ishift)).astype(np.uint8)
    return cv2.cvtColor(img_back, cv2.COLOR_GRAY2RGB)



def update(val=None):
    # Get values
    k = int(kernel_slider.val)
    if k % 2 == 0: k += 1
    a = alpha_slider.val
    b = beta_slider.val
    r_low = int(lowpass_slider.val)
    r_high = int(highpass_slider.val)
    
    # for spatial
    smooth_spat = spatial_smooth(img_rgb, k)
    sharpen_spat = spatial_sharpen(img_rgb, k, a, b)
    
    # forFrequency 
    smooth_freq = freq_filter(r_low, is_highpass=False)
    sharpen_freq = freq_filter(r_high, is_highpass=True)
    
   

    ax_orig.imshow(img_rgb)
    ax_s_smooth.imshow(smooth_spat)
    ax_s_sharpen.imshow(sharpen_spat)
    ax_f_smooth.imshow(smooth_freq)
    ax_f_sharpen.imshow(sharpen_freq)
    
    fig.canvas.draw_idle()



slider_width = 0.6
slider_left = 0.2
slider_height = 0.03
ax_kernel   = plt.axes([0.20, 0.15, 0.60, 0.03])
ax_alpha    = plt.axes([0.20, 0.13, 0.60, 0.03])
ax_beta     = plt.axes([0.20, 0.11, 0.60, 0.03])
ax_lowpass  = plt.axes([0.20, 0.09, 0.60, 0.03])
ax_highpass = plt.axes([0.20, 0.07, 0.60, 0.03])

kernel_slider   = Slider(ax_kernel,   'Kernel size', 3, 31, valinit=kernel_size, valstep=2)
alpha_slider    = Slider(ax_alpha,    'Sharp α (orig)', 0.5, 2.5, valinit=sharp_alpha, valstep=0.05)
beta_slider     = Slider(ax_beta,     'Sharp β (blur)', -1.0, 0.0, valinit=sharp_beta, valstep=0.05)
lowpass_slider  = Slider(ax_lowpass,  'Low‑pass cutoff', 5, 150, valinit=lowpass_radius, valstep=1)
highpass_slider = Slider(ax_highpass, 'High‑pass cutoff', 5, 150, valinit=highpass_radius, valstep=1)

kernel_slider.on_changed(update)
alpha_slider.on_changed(update)
beta_slider.on_changed(update)
lowpass_slider.on_changed(update)
highpass_slider.on_changed(update)

#    button
ax_reset = plt.axes([0.8, 0.01, 0.1, 0.04])
button = Button(ax_reset, 'Reset')
def reset(event):
    kernel_slider.reset()
    alpha_slider.reset()
    beta_slider.reset()
    lowpass_slider.reset()
    highpass_slider.reset()
button.on_clicked(reset)



update()
plt.show()
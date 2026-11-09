import PIL
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import os
import sys

matplotlib.use("Agg")

def main():
    trajectories = os.listdir("trajectory_data_cartpole_left")
    images = []

    for traj in trajectories[0:25]:
        arr = np.load(f"trajectory_data_cartpole_left/{traj}")
        print(arr['images'].shape)
        images.append(arr['images'][50])

    fig, axs = plt.subplots(5, 5)
    axs = axs.flatten()

    for i, ax in enumerate(axs):
        ax.imshow(images[i].squeeze(0), cmap='gray')
        ax.axis('off')
        

    plt.imsave("test_images.png", images)

if __name__ == "__main__":
    main()
    
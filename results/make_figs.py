import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path
import numpy as np


def combine_entity_plots_from_folders(folder1, folder2, output_file='combined_plot.png'):
    """
    Combine plots from each of two folders into a single figure with a separator line.
    Arranges 4 plots in a 2x2 grid above the line and 4 plots in a 2x2 grid below.

    Parameters:
    folder1 (str): Path to first folder containing 4 plots
    folder2 (str): Path to second folder containing 4 plots
    output_file (str): Name of output file (default: 'combined_plot.png')
    """

    # Get sorted list of image files from both folders
    folder1_path = Path(folder1)
    folder2_path = Path(folder2)

    # Support common image formats
    extensions = ['*.png', '*.jpg', '*.jpeg', '*.pdf', '*.svg']

    images1 = []
    images2 = []

    for ext in extensions:
        images1.extend(sorted(folder1_path.glob(ext)))
        images2.extend(sorted(folder2_path.glob(ext)))

    images1 = sorted(images1)
    images2 = sorted(images2)

    # Debug: print what was found
    print(f"Found {len(images1)} images in folder1:")
    for img in images1:
        print(f"  {img}")
    print(f"\nFound {len(images2)} images in folder2:")
    for img in images2:
        print(f"  {img}")

    if len(images1) == 0 or len(images2) == 0:
        print("\nError: No images found! Check your folder paths.")
        return

    if len(images1) != 4 or len(images2) != 4:
        print(f"\nWarning: Expected 4 images per folder, found {len(images1)} and {len(images2)}")

    # Create figure with 2x2 grids separated by a line
    # Grid structure: 2 rows (top grid) + separator + 2 rows (bottom grid)
    fig = plt.figure(figsize=(16, 14))
    gs = fig.add_gridspec(5, 2, height_ratios=[7, 7, 0.3, 7, 7],
                          hspace=0.01, wspace=0.02)

    # Plot images from folder 1 (top 2x2 grid)
    # Top row
    ax = fig.add_subplot(gs[0, 0])
    img = mpimg.imread(str(images1[0]))
    ax.imshow(img)
    ax.axis('off')

    ax = fig.add_subplot(gs[0, 1])
    img = mpimg.imread(str(images1[1]))
    ax.imshow(img)
    ax.axis('off')

    # Bottom row of top grid
    ax = fig.add_subplot(gs[1, 0])
    img = mpimg.imread(str(images1[2]))
    ax.imshow(img)
    ax.axis('off')

    ax = fig.add_subplot(gs[1, 1])
    img = mpimg.imread(str(images1[3]))
    ax.imshow(img)
    ax.axis('off')

    # Add separator line
    ax_sep = fig.add_subplot(gs[2, :])
    ax_sep.axhline(y=0.5, color='black', linewidth=1)
    ax_sep.set_xlim(0, 1)
    ax_sep.set_ylim(0, 1)
    ax_sep.axis('off')

    # Plot images from folder 2 (bottom 2x2 grid)
    # Top row of bottom grid
    ax = fig.add_subplot(gs[3, 0])
    img = mpimg.imread(str(images2[0]))
    ax.imshow(img)
    ax.axis('off')

    ax = fig.add_subplot(gs[3, 1])
    img = mpimg.imread(str(images2[1]))
    ax.imshow(img)
    ax.axis('off')

    # Bottom row
    ax = fig.add_subplot(gs[4, 0])
    img = mpimg.imread(str(images2[2]))
    ax.imshow(img)
    ax.axis('off')

    ax = fig.add_subplot(gs[4, 1])
    img = mpimg.imread(str(images2[3]))
    ax.imshow(img)
    ax.axis('off')

    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nCombined plot saved as {output_file}")
    plt.show()


import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path
import numpy as np


def combine_srl_plots_from_folders(folder1, folder2, output_file='combined_plot.png'):
    """
    Combine plots from each of two folders into a single figure with a separator line.
    Arranges 8 plots in a 2x4 grid above the line and 8 plots in a 2x4 grid below.

    Parameters:
    folder1 (str): Path to first folder containing 8 plots
    folder2 (str): Path to second folder containing 8 plots
    output_file (str): Name of output file (default: 'combined_plot.png')
    caption_top (str): Optional caption above the line (default: None)
    caption_bottom (str): Optional caption below the line (default: None)
    """

    # Get sorted list of image files from both folders
    folder1_path = Path(folder1)
    folder2_path = Path(folder2)

    # Support common image formats
    extensions = ['*.png', '*.jpg', '*.jpeg', '*.pdf', '*.svg']

    images1 = []
    images2 = []

    for ext in extensions:
        images1.extend(sorted(folder1_path.glob(ext)))
        images2.extend(sorted(folder2_path.glob(ext)))

    images1 = sorted(images1)
    images2 = sorted(images2)

    # Debug: print what was found
    print(f"Found {len(images1)} images in folder1:")
    for img in images1:
        print(f"  {img}")
    print(f"\nFound {len(images2)} images in folder2:")
    for img in images2:
        print(f"  {img}")

    if len(images1) == 0 or len(images2) == 0:
        print("\nError: No images found! Check your folder paths.")
        return

    if len(images1) != 8 or len(images2) != 8:
        print(f"\nWarning: Expected 8 images per folder, found {len(images1)} and {len(images2)}")

    # Create figure with 2x4 grids separated by a line
    # Grid structure: 2 rows (top grid) + separator + 2 rows (bottom grid)
    fig = plt.figure(figsize=(24, 10))
    gs = fig.add_gridspec(5, 4, height_ratios=[7, 7, 0.3, 7, 7],
                          hspace=0.01, wspace=0.02)

    # Plot images from folder 1 (top 2x4 grid)
    # Top row (images 0-3)
    for col in range(4):
        ax = fig.add_subplot(gs[0, col])
        img = mpimg.imread(str(images1[col]))
        ax.imshow(img)
        ax.axis('off')

    # Bottom row of top grid (images 4-7)
    for col in range(4):
        ax = fig.add_subplot(gs[1, col])
        img = mpimg.imread(str(images1[col + 4]))
        ax.imshow(img)
        ax.axis('off')

    # Add separator line
    ax_sep = fig.add_subplot(gs[2, :])
    ax_sep.axhline(y=0.5, color='black', linewidth=1)
    ax_sep.set_xlim(0, 1)
    ax_sep.set_ylim(0, 1)
    ax_sep.axis('off')

    # Plot images from folder 2 (bottom 2x4 grid)
    # Top row of bottom grid (images 0-3)
    for col in range(4):
        ax = fig.add_subplot(gs[3, col])
        img = mpimg.imread(str(images2[col]))
        ax.imshow(img)
        ax.axis('off')

    # Bottom row (images 4-7)
    for col in range(4):
        ax = fig.add_subplot(gs[4, col])
        img = mpimg.imread(str(images2[col + 4]))
        ax.imshow(img)
        ax.axis('off')

    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nCombined plot saved as {output_file}")
    #plt.show()



def combine_entities(folder, output_file='combined_plot.png', caption=None):
    """
    Combine 4 plots from a folder into a single 2x2 grid figure.

    Parameters:
    folder (str): Path to folder containing 4 plots
    output_file (str): Name of output file (default: 'combined_plot.png')
    caption (str): Optional caption above the plots (default: None)
    """

    # Get sorted list of image files from folder
    folder_path = Path(folder)
    extensions = ['*.png', '*.jpg', '*.jpeg', '*.pdf', '*.svg']

    images = []
    for ext in extensions:
        images.extend(sorted(folder_path.glob(ext)))

    images = sorted(images)

    # Debug: print what was found
    print(f"Found {len(images)} images in {folder}:")
    for img in images:
        print(f"  {img}")

    if len(images) == 0:
        print("\nError: No images found! Check your folder path.")
        return

    if len(images) != 4:
        print(f"\nWarning: Expected 4 images, found {len(images)}")

    # Take first 4 images
    images = images[:4]

    # Create figure with 2x2 grid
    fig = plt.figure(figsize=(12, 4))
    gs = fig.add_gridspec(2, 2, hspace=0.02, wspace=0.02)

    # Add caption if provided
    if caption:
        fig.suptitle(caption, fontsize=16, fontweight='bold', y=0.98)

    # Plot images in 2x2 grid
    # Top row
    ax = fig.add_subplot(gs[0, 0])
    img = mpimg.imread(str(images[0]))
    ax.imshow(img)
    ax.axis('off')

    ax = fig.add_subplot(gs[0, 1])
    img = mpimg.imread(str(images[1]))
    ax.imshow(img)
    ax.axis('off')

    # Bottom row
    ax = fig.add_subplot(gs[1, 0])
    img = mpimg.imread(str(images[2]))
    ax.imshow(img)
    ax.axis('off')

    ax = fig.add_subplot(gs[1, 1])
    img = mpimg.imread(str(images[3]))
    ax.imshow(img)
    ax.axis('off')

    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nCombined plot saved as {output_file}")
    plt.show()




#combine_entity_plots_from_folders('glob_plots/base/entities_last_layer', 'glob_plots/finetuned/entities_last_layer', 'glob_figs/entities_last_layer.png')
combine_srl_plots_from_folders('glob_plots/base/srls_last_layer', 'glob_plots/finetuned/srls_last_layer', 'glob_figs/srls_last_layer.png')
combine_entity_plots_from_folders('mbert_plots/base/ent_last_layer', 'mbert_plots/finetuned/ent_last_layer', 'mbert_figs/entities_last_layer.png')
combine_srl_plots_from_folders('mbert_plots/base/srls_last_layer', 'mbert_plots/finetuned/srls_last_layer', 'mbert_figs/srls_last_layer.png')
combine_entity_plots_from_folders('xlm_plots/base/ent_last_layer', 'xlm_plots/finetuned/ent_last_layer', 'xlm_figs/entities_last_layer.png')
combine_srl_plots_from_folders('xlm_plots/base/srls_last_layer', 'xlm_plots/finetuned/srls_last_layer', 'xlm_figs/srls_last_layer.png')

#combine_entities('glob_plots/base/entities', 'glob_figs/entities_base.png')
#combine_entities('mbert_plots/base/entities', 'mbert_figs/entities_base.png')
#combine_entities('xlm_plots/base/entities', 'xlm_figs/entities_base.png')
#combine_entities('robbert_plots/entities', 'robbert_figs/entities_base.png')
#combine_entities('bertje_plots/entities', 'bertje_figs/entities_base.png')
#combine_entities('gysbert_plots/entities', 'gysbert_figs/entities_base.png')

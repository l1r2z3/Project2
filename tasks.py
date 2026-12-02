"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    cmap_light = ListedColormap(['#d6e4ff', '#fce2cc', '#cce8d6'])
    cmap_bold = ['#2b5c8f', '#d95f02', '#1b9e77']

    ax.contourf(xx, yy, region, alpha=0.8, cmap=cmap_light, levels=[-0.5, 0.5, 1.5, 2.5], zorder=1)
    ax.scatter(X[:, 0], X[:, 1], c=np.array(cmap_bold)[y], edgecolors='none', s=25, linewidths=0.5, zorder=3)

    ax.set_xlabel('Petal length x3 (cm)')
    ax.set_ylabel('Petal width x4 (cm)')
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())

    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='setosa', markerfacecolor=cmap_bold[0], markersize=6),
        Line2D([0], [0], marker='o', color='w', label='versicolor', markerfacecolor=cmap_bold[1], markersize=6),
        Line2D([0], [0], marker='o', color='w', label='virginica', markerfacecolor=cmap_bold[2], markersize=6)
    ]
    ax.legend(handles=legend_elements, title='Observed species', loc='upper left', framealpha=0.9)
    


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    levels = np.linspace(0, 1, 11)
    for k,ax in enumerate(axes.flat):
        p_layer = probabilities[..., k]

        im=ax.contourf(xx, yy, p_layer, levels=levels, cmap='viridis', vmin=0, vmax=1, zorder=1)

        ax.set_title(f'P({class_names[k]})')
        ax.set_xlabel('Petal length (cm)')
        ax.set_ylabel('Petal width (cm)')

        fig = ax.figure
        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Predicted probability')
    


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap='coolwarm', edgecolors='none', s=30, alpha=1, zorder=3)

    x2_span = X[:, 0].max() - X[:, 0].min()
    x2_min = X[:, 0].min() - 0.05 * x2_span
    x2_max = X[:, 0].max() + 0.05 * x2_span

    x3_span = X[:, 1].max() - X[:, 1].min()
    x3_min = X[:, 1].min() - 0.05 * x3_span
    x3_max = X[:, 1].max() + 0.05 * x3_span

    x2_grid, x3_grid = np.meshgrid(np.linspace(x2_min, x2_max, 20), np.linspace(x3_min, x3_max, 20))
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4
    x4_grid_limited = np.where((x4_grid < 0.8) | (x4_grid > 2.8), np.nan, x4_grid)

    ax.plot_surface(x2_grid, x3_grid, x4_grid_limited, alpha=0.3, color='gray', edgecolor='none', zorder=1)

    ax.set_xlabel('Sepal width x2 (cm)')
    ax.set_ylabel('Petal length x3 (cm)')
    ax.set_zlabel('Petal width x4 (cm)')

    cmap = plt.get_cmap('coolwarm')
    color_0 = cmap(0.0) 
    color_1 = cmap(1.0)
    legend_elements = [
            Line2D([0], [0], marker='o', color='w', label='Versicolor(measured)', markerfacecolor = color_0, markersize=6),
            Line2D([0], [0], marker='o', color='w', label='Virginica(measured)', markerfacecolor = color_1, markersize=6)
        ]
    ax.legend(handles=legend_elements, loc='upper left', framealpha=0)

    fig = ax.figure          
    fig.tight_layout()

    # ax.set_xlim(2.0, 4.0)  
    # ax.set_ylim(3.0, 7.0)  
    # ax.set_zlim(0.8, 2.8)  
    

    ax.view_init(elev=15, azim=210)

    ax.set_box_aspect((1, 1, 0.7)) 

# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    x2_span = X[:, 0].max() - X[:, 0].min()
    x2_min = X[:, 0].min() - 0.05 * x2_span
    x2_max = X[:, 0].max() + 0.05 * x2_span

    x3_span = X[:, 1].max() - X[:, 1].min()
    x3_min = X[:, 1].min() - 0.05 * x3_span
    x3_max = X[:, 1].max() + 0.05 * x3_span

    x4_span = X[:, 2].max() - X[:, 2].min()
    x4_min = X[:, 2].min() - 0.05 * x4_span
    x4_max = X[:, 2].max() + 0.05 * x4_span

    x2_vals = np.linspace(x2_min, x2_max, 11)
    x3_vals = np.linspace(x3_min, x3_max, 15)
    x4_vals = np.linspace(x4_min, x4_max, 11)

    x2_grid, x3_grid, x4_grid = np.meshgrid(x2_vals, x3_vals, x4_vals)

    probes = np.c_[x2_grid.ravel(), x3_grid.ravel(), x4_grid.ravel()]

    p = model.predict_proba(probes)
    p_virginica = p[:, 1] 

    sc = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2], c=p_virginica, cmap='viridis', vmin=0, vmax=1, 
                    marker='s', s=10, alpha=0.6, zorder=1)

    colors = ["#ff0000", "#15ff00"]
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=np.array(colors)[y-1], edgecolors='k', s=30, alpha=1, zorder=3)

    ax.set_title(f'P(virginica) on a 3D prode grid')
    ax.set_xlabel('Sepal width x2 (cm)')
    ax.set_ylabel('Petal length x3 (cm)')
    ax.set_zlabel('Petal width x4 (cm)')

    fig = ax.figure
    cbar = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
    cbar.set_label('P(Virginica) at probe')

    legend_elements = [
            Line2D([0], [0], marker='o', color='w', label='Versicolor(measured)', markerfacecolor = colors[0], markersize=6),
            Line2D([0], [0], marker='o', color='w', label='Virginica(measured)', markerfacecolor = colors[1], markersize=6)
        ]
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0, 1), framealpha=0)

    fig = ax.figure          
    fig.tight_layout()

    x4_span = x4_grid.max() - x4_grid.min()
    x4_min = x4_grid.min() - 0.05 * x4_span
    x4_max = x4_grid.max() + 0.05 * x4_span
    ax.set_zlim(x4_min, x4_max)

    ax.set_box_aspect((1, 1, 0.7)) 

    #ax.view_init(elev=15, azim=195)
    
    


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")

def plot_3d_boundary_probability(ax, model, X, y):
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    colors = ["#ff0000", "#15ff00"]
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=np.array(colors)[y-1], edgecolors='k', s=30, alpha=1, zorder=3)

    x2_span = X[:, 0].max() - X[:, 0].min()
    x2_min = X[:, 0].min() - 0.05 * x2_span
    x2_max = X[:, 0].max() + 0.05 * x2_span

    x3_span = X[:, 1].max() - X[:, 1].min()
    x3_min = X[:, 1].min() - 0.05 * x3_span
    x3_max = X[:, 1].max() + 0.05 * x3_span

    x2_grid, x3_grid = np.meshgrid(np.linspace(x2_min, x2_max, 20), np.linspace(x3_min, x3_max, 20))
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4
    x4_grid_limited = np.where((x4_grid < 0.8) | (x4_grid > 2.8), np.nan, x4_grid)

    ax.plot_surface(x2_grid, x3_grid, x4_grid_limited, alpha=0.3, color='gray', edgecolor='none', zorder=1)

    cmap = plt.get_cmap('coolwarm')
    color_0 = cmap(0.0) 
    color_1 = cmap(1.0)
    legend_elements = [
            Line2D([0], [0], marker='o', color='w', label='Versicolor(measured)', markerfacecolor = color_0, markersize=6),
            Line2D([0], [0], marker='o', color='w', label='Virginica(measured)', markerfacecolor = color_1, markersize=6)
        ]
    ax.legend(handles=legend_elements, loc='upper left', framealpha=0)

    x2_vals = np.linspace(x2_min, x2_max, 11)
    x3_vals = np.linspace(x3_min, x3_max, 15)
    x4_vals = np.linspace(0.8, 2.8, 11)

    x2_grid, x3_grid, x4_grid = np.meshgrid(x2_vals, x3_vals, x4_vals)

    probes = np.c_[x2_grid.ravel(), x3_grid.ravel(), x4_grid.ravel()]
    
    p = model.predict_proba(probes)
    p_virginica = p[:, 1] 

    sc = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2], c=p_virginica, cmap='viridis', vmin=0, vmax=1, 
                        marker='s', s=10, alpha=0.6, zorder=1)

    ax.set_title(f'P(virginica) on a 3D prode grid')
    ax.set_xlabel('Sepal width x2 (cm)')
    ax.set_ylabel('Petal length x3 (cm)')
    ax.set_zlabel('Petal width x4 (cm)')

    fig = ax.figure
    cbar = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
    cbar.set_label('P(Virginica) at probe')

    fig = ax.figure          
    fig.tight_layout()

    ax.view_init(elev=15, azim=210)
    # ax.set_xlim(2.0, 4.0)  
    # ax.set_ylim(3.0, 7.0)  
    # ax.set_zlim(0.8, 2.8)  
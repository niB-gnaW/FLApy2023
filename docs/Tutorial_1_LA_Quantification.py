# -*- coding: utf-8 -*-

"""
Tutorial 1: Spatially Continuous Light Availability Quantification and Analysis
==============================================================================

This tutorial demonstrates how to use FLApy to:
1. Load a forest point cloud (.las) data.
2. Generate a Study Field Lattice (SFL) for voxel-based analysis.
3. Quantify Light Availability (LA) distribution.
4. Analyze Light Availability Heterogeneity (LAH) at a specific height (1.5m).
5. Visualize Canopy Height Model (CHM), LA spatial patterns, and LAH indicators.

"""

import os
import numpy as np
import matplotlib.pyplot as plt
import FLApy as fp

def main():
    # -------------------------------------------------------------------------
    # 1. Setup and Data Loading
    # -------------------------------------------------------------------------
    # Define the path to the demo data
    # Assuming the script is run from the docs folder or project root
    # Adjust path as necessary
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    las_file = os.path.join(base_dir, 'demo_Data', 'demoData.las')

    if not os.path.exists(las_file):
        print(f"Error: Data file not found at {las_file}")
        return

    print("Initializing Study Field Lattice...")
    site = fp.DataManagement.StudyFieldLattice()
    
    print(f"Reading LAS data: {las_file}")
    site.read_LasData(las_file)

    # -------------------------------------------------------------------------
    # 2. Generate Study Field Lattice (SFL)
    # -------------------------------------------------------------------------
    # Define the bounding box [min_x, max_x, min_y, max_y]
    # We use a small subset of the data for demonstration purposes to ensure quick execution.
    bbox = [100, 200, 100, 200]
    resolution = 1  # 1 meter resolution
    
    print("Generating SFL...")
    # obsType=3 means using user-defined spacing for observation points
    # We use a coarse spacing (10m horizontal, 5 vertical layers) to speed up calculation
    site.gen_SFL(bbox=bbox, resolution=resolution,
                  obsType=3, udXSpacing=1, udYSpacing=1, udZNum=2,
                    specificHeight=2)

    # -------------------------------------------------------------------------
    # 3. Calculate Light Availability (LA)
    # -------------------------------------------------------------------------
    print("Calculating Light Availability...")
    siteLA = fp.LAcalculator.LAcalculator(site)
    
    # computeBatch uses parallel processing. Adjust CPU_count as needed.
    # For this small demo, cores is sufficient.
    siteLA.computeBatch(CPU_count=30)

    # -------------------------------------------------------------------------
    # 4. Analyze Light Availability Heterogeneity (LAH)
    # -------------------------------------------------------------------------
    print("Analyzing LAH...")
    siteLAH = fp.LAHanalysis.LAH_analysis(siteLA)
    
    # Calculate all LAH indicators
    # givenHeight=1.5 specifies the height for horizontal analysis
    results = siteLAH.com_allLAH(givenHeight=1.5)
    
    print("\n--- LAH Analysis Results (Horizontal Scale at 1.5m) ---")
    print(f"Average LA: {siteLAH.LAH_Hor_average:.4f}")
    print(f"Standard Deviation: {siteLAH.LAH_Hor_std:.4f}")
    print(f"Coefficient of Variation (CV): {siteLAH.LAH_Hor_CV:.4f}")
    print(f"Spatial Autocorrelation (Moran's I): {siteLAH.LAH_Hor_SAC:.4f}")
    print(f"Diversity Index: {siteLAH.LAH_Hor_Diversity:.4f}")
    print(f"Gini Coefficient: {siteLAH.LAH_Hor_Gini:.4f}")

    # -------------------------------------------------------------------------
    # 5. Visualization
    # -------------------------------------------------------------------------
    
    # 5.1 Visualize Canopy Height Model (CHM)
    print("\nVisualizing Canopy Height Model (CHM)...")
    # CHM is calculated as DSM - DTM
    CHM = site.DSM - site.DTM
    
    plt.figure(figsize=(10, 8))
    CHM.plot(cmap='terrain')
    plt.title('Canopy Height Model (CHM)')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.show()

    # 5.2 Visualize LA Spatial Pattern at 1.5m
    print("Visualizing LA Spatial Pattern at 1.5m...")
    
    # Extract data from the SFL
    sfl_grid = siteLAH._inGrid
    z_normed = sfl_grid['Z_normed']
    la_values = sfl_grid['SVF_flat']
    points = sfl_grid.points
    
    # Filter points near 1.5m height (within a tolerance, e.g., +/- half resolution)
    # Since resolution is 1m, we look for points in the voxel layer corresponding to 1.5m
    # Note: Z_normed is height above ground.
    target_height = 1.5
    tolerance = resolution / 2
    mask = np.abs(z_normed - target_height) <= tolerance
    
    points_layer = points[mask]
    la_layer = la_values[mask]
    
    if len(points_layer) > 0:
        plt.figure(figsize=(10, 8))
        sc = plt.scatter(points_layer[:, 0], points_layer[:, 1], c=la_layer, cmap='viridis', s=10, marker='s')
        plt.colorbar(sc, label='Light Availability (SVF)')
        plt.title(f'Light Availability Spatial Distribution at {target_height}m Height')
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        plt.axis('equal')
        plt.show()
    else:
        print(f"No points found near height {target_height}m.")

    # 5.3 Visualize LAH Indicators (Summary Figures)
    print("Visualizing LAH Indicators...")
    fp.Visualization.vis_Figures(siteLAH)

if __name__ == '__main__':
    # This block is necessary for multiprocessing on Windows
    main()

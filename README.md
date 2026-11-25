# COMP3314 Group Project
A reproduction of the linear graph embedding methods (PCA, Fisherface, LPP, MFA) from Yan et al. (2007) on the ORL face dataset. 
<p align="right">
Hoe Young 3036385640<br>
Liu Yian 3036293744<br>
Tamim Sumaiya 3036087195<br>
Yu Chung Yau 3036388783<br>
</p>


## 1. Setup & Installation

Ensure you are in the **root directory** of the project, then run:

```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 2. How to Run
Run the experiments and generate visualizations from the root directory:
```bash
# 1. Run the experiments (saves data to ./results/)
python src/experiment.py

# 2. Generate visualizations (saves images to ./visuals/)
python src/visualization.py
```

## 3. Results
The best 1-Nearest-Neighbor accuracy and the optimal dimension (dim) for each gallery/probe split:
```
Algorithm    | G3/P7            | G4/P6            | G5/P5           
------------------------------------------------------------
PCA          |  77.9% (dim 43 ) |  85.8% (dim 35 ) |  92.0% (dim 40 )
Fisherface   |  82.5% (dim 34 ) |  89.6% (dim 36 ) |  91.5% (dim 19 )
LPP          |  58.2% (dim 64 ) |  67.5% (dim 71 ) |  77.0% (dim 80 )
MFA          |  83.9% (dim 43 ) |  91.7% (dim 47 ) |  96.5% (dim 51 )
```

>Note on discrepancies: Results are slightly lower than the original paper due to using scikit-learn's 64x64 raw dataset (lacking the original eye-alignment and histogram equalization), and the LPP drop is an expected vulnerability of unsupervised learning on unaligned data.

## 4. Visualization
After running the visualization script, the following plots are generated in the ./visuals/ folder:
**Projection 2D (First 2 dimensions):**
![Projection 2D](./visuals/proj2d.png)

**Accuracy vs. Dimension:**
![Accuracy vs Dimension](./visuals/acc_vs_dim.png)
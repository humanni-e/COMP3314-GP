# COMP3314 Group Project
A reproduction of the graph embedding methods (PCA, Fisherface, LPP, MFA, Bayesian Face, PCA+LDA, PCA+MFA, KDA, KMFA, DATER, TMFA) from Yan et al. (2007) on the ORL face dataset.
<p align="right">
Hoe Young<br>
Liu Yian<br>
Tamim Sumaiya<br>
Yu Chung Yau<br>
</p>

## Repository Structure
```text
.
├── data/
│   └── olivettifaces.mat  # Olivetti faces in file order, used by the k-search run
├── src/
│   ├── preprocessing.py   # Data loading and image preprocessing utilities
│   ├── experiment.py      # Linear methods and Bayesian Face experiments
│   ├── experiment_ext.py  # Kernel (KDA, KMFA) and tensor (DATER, TMFA) experiments
│   ├── experiment_ksearch.py  # Fixed, validation, and test-set choices of MFA (k1, k2)
│   └── visualization.py   # 2D projection and accuracy-vs-dimension plot generators
├── results/               # Saved experiment outputs (generated on run)
├── visuals/               # Generated figures (generated on run)
├── requirements.txt       # Python package dependencies
└── README.md
```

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
# 1. Run the linear & Bayesian Face experiments (saves data to ./results/)
python src/experiment.py

# 2. Run the kernel & tensor extensions (KDA, KMFA, DATER, TMFA)
python src/experiment_ext.py

# 3. Generate visualizations (saves images to ./visuals/)
python src/visualization.py

# 4. Compare fixed, validation, and test-set choices of MFA (k1, k2)
python src/experiment_ksearch.py
```

## 3. Results
The best 1-Nearest-Neighbor accuracy and the optimal dimension (dim) for each gallery/probe split:
```
Algorithm     | G3/P7            | G4/P6            | G5/P5           
--------------------------------------------------------------------
PCA           |  77.9% (dim 43 ) |  85.8% (dim 35 ) |  92.0% (dim 40 )
Fisherface    |  82.5% (dim 34 ) |  89.6% (dim 36 ) |  91.5% (dim 19 )
LPP           |  58.2% (dim 64 ) |  67.5% (dim 71 ) |  77.0% (dim 80 )
MFA           |  83.9% (dim 43 ) |  91.7% (dim 44 ) |  96.5% (dim 51 )
--------------------------------------------------------------------
Bayesian Face |  87.1% (dim -  ) |  91.7% (dim -  ) |  93.5% (dim -  )
PCA+LDA       |  83.2% (dim 38 ) |  89.2% (dim 38 ) |  94.0% (dim 30 )
PCA+MFA       |  87.1% (dim 46 ) |  90.4% (dim 29 ) |  96.5% (dim 49 )      
--------------------------------------------------------------------
KDA           |  84.6% (39)      |  88.3% (39)      |  93.5% (37)      
KMFA          |  87.5% (43)      |  90.8% (54)      |  96.5% (86)      
DATER         |  78.2% (20,10)   |  90.4% (15,10)   |  93.0% (18,8)    
TMFA          |  79.6% (20,20)   |  89.6% (10,8)    |  93.0% (10,8)
```

>Note on discrepancies: Results are slightly lower than Yan et al. (2007) due to using scikit-learn's unaligned 64x64 Olivetti faces without histogram equalization, single-split evaluation (seed=42), and trimmed hyperparameter/tensor search grids for runtime practicality. LPP's drop reflects unsupervised sensitivity on unaligned data, while overall trends and conclusions match the paper.

The k-search script is separate from the table above. It loads `data/olivettifaces.mat` in file order, shuffles once within each person, and scores five G8/P2 splits at dimension 39 with 1-nearest neighbor. PCA keeps N - Nc = 280 components. MFA is scored at the fixed pair (k1, k2) = (5, 40), at the pair chosen on a 6/2 split of the training images after reducing those 6 images per person to 200 components, and at the best pair on the test images. Mean accuracy ± standard deviation:

```
PCA                         94.5% ± 1.9
LDA                         97.8% ± 2.4
MFA, fixed k1=5, k2=40      97.8% ± 1.0
MFA, k from validation      94.2% ± 2.9
MFA, best test-set pair     97.8% ± 1.0
```

## 4. Visualization
After running the visualization script, the following plots are generated in the ./visuals/ folder:
**Projection 2D (First 2 dimensions):**
![Projection 2D](./visuals/proj2d.png)

**Accuracy vs. Dimension:**
![Accuracy vs Dimension](./visuals/acc_vs_dim.png)

## AI Assistance Disclosure
Parts of the extended method implementations, plotting utilities, and documentation drafts were developed with AI assistance (Gemini web interface models) and reviewed, debugged, tested, and verified by human. All experimental runs and reported results were generated and checked locally.
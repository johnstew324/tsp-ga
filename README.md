# Traveling Salesman Problem using Genetic Algorithms

A modular **Genetic Algorithm (GA)** implementation with **2-Opt local search** for solving the classic **Traveling Salesman Problem (TSP)**.  
This project explores evolutionary optimisation, parameter tuning, and hybrid local search strategies to achieve near-optimal TSP solutions.

---

## Project Overview
The **Traveling Salesman Problem (TSP)** asks for the shortest route visiting all cities exactly once and returning to the start.  
Exact methods scale poorly for the larger datasets. Hence, **heuristic approaches like GAs** are ideal for finding strong approximate solutions efficiently.

This project implements:
- **Genetic Algorithm** with modular design (selection, crossover, mutation, local search)
- **2-Opt Local Search** to refine elite individuals
- **Strong Parameter Tuning** for different dataset sizes (Berlin52, KroA100, PR1002)
- **Visual Convergence Plots** and **Fitness Tracking** for each dataset


## Methodology

### Genetic Algorithm Framework
1. **Population Initialisation:** Randomly generated permutations of city indices for diverse starting solutions.  
2. **Fitness Evaluation:** Total route distance via precomputed Euclidean distance matrix.  
3. **Selection:** Tournament and Roulette selection (Tournament performed best).  
4. **Crossover:** OX, PMX, CX, and ERX implemented and tested.  
5. **Mutation:** Swap, Inversion, Scramble, and Insertion operators evaluated.  
6. **Local Search (2-Opt):** Applied periodically to refine elite individuals.  
7. **Elitism & Replacement:** Top 10% preserved each generation for stable convergence.  

### Modular Design
Each operator is implemented as an independent module under `src/ga/`, allowing flexible experimentation and future extensions.

---


## Parameter Tuning

To find optimal configurations for each dataset, multiple runs were performed varying population size, mutation rate, crossover rate, and operators.


| Dataset | Optimal | Pop. Size | Elite | Tournament | Mutation | Crossover | Method | Best Fitness | Gap | Runtime (s) |
|----------|----------|-----------|--------|-------------|-----------|------------|----------|--------------|------|--------------|
| **Berlin52** | 7542 | 200 | 20 | 5 | 0.02 | 0.8 | ERX + Inversion | 7544.37 | **0.03%** | 588 |
| **KroA100**  | 21282 | 400 | 40 | 5 | 0.03 | 0.9 | PMX + Inversion | 21467.24 | **0.87%** | 1934 |
| **PR1002**   | 259045 | 1000 | 100 | 7 | 0.01 | 0.9 | PMX + Inversion | 2268491.66 | **775.71%** | 18768 |



---

## 📊 Results & Analysis
* Datasets from [TSPLIB](http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/)
* Optimal Results from [TSPLIB] (http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/STSP.html)

| Dataset | Optimal | Best Fitness | Gap | Runtime (s) |
|----------|----------|--------------|-----|--------------|
| **Berlin52** | 7542 | 7544.37 | 0.03% | 94.24 |
| **KroA100** | 21282 | 21467.24 | 0.87% | 926.81 |
| **PR1002** | 259045 | 2268491.66 | 775.71% | 3874.94 |

**Highlights**
- **Berlin52:** Near-optimal within 0.03% — 2-Opt dramatically improved convergence.
- **KroA100:** PMX crossover and inversion mutation achieved strong balance of diversity and refinement.
- **PR1002:** Computational limits restricted accuracy, but showed consistent convergence trends.

---


## Run Programe
**1. Clone the repository:** 
```bash
git clone https://github.com/johnstew324/tsp-ga.git
cd tsp-ga
```
**2. Install Depedencies (includes numpy, pandas, matplotlib):**
```bash
pip install -r requirements.txt 
```
**3. Run experiments (from project root):**
```bash
python -m src.scripts.berlin52_ga
python -m src.scripts.kroa100_ga
python -m src.scripts.pr1002_ga
```
**Output (Results):** 
* Plots 
* Optimal Paths Found 
* Metrics
* Found: in results folder (src/results) 

**4. Run hyperparameter tuning:** 
```bash
python -m berlin52_param_tuning.py
python -m kroa100_param_tuning.py
python -m pr1002_param_tuning.py

```
---

## Key Learnings
* 2-Opt Local Search provides significant improvements, especially for small/medium datasets.
* PMX Crossover outperforms ERX in larger instances, emphasising positional consistency.
* Tournament Selection consistently yields the best trade-off between exploration and exploitation.
* Scalability can be improved through parallelism or adaptive parameters (dynamic mutation/crossover rates).

---

## References
* [Sabba & Chikhi (2013)](https://doi.org/10.1007/978-3-642-30662-4_13)  
* [Viana et al. (2020)](https://doi.org/10.3390/s20185440)  
* [Noever & Baskaran (1992)](https://sfi-edu.s3.amazonaws.com/sfi-edu/production/uploads/sfi-com/dev/uploads/filer/2b/07/2b071152-def2-4475-8d18-3161db1bd7e3/92-07-032.pdf)  

# Traveling Salesman Problem using Genetic Algorithms

# Running the Code:
## Install Requirements
`pip install -r requirements.txt`
It includes numpy, pandas, matplotlib.

## **Parameter Tuning**
Each dataset has its own parameter tuning script to find optimal settings:
### 1. Berlin52 
`python berlin52_param_tuning.py`
### 2. KroA100 
`python kroa100_param_tuning.py`
### 3. PR1002
`pr1002_param_tuning.py`

 **Output:** the best parameters to be used in the GA implementations

## **Genetic Algorithms**
Run the main GAs using the optimal parameters found

`python berlin52_ga.py`    
`python kroa100_ga.py`    
`python pr1002_ga.py`

**Output:** 
* Evolution plot (.png)
* Best path found (.txt)
* Performance metrics in the console
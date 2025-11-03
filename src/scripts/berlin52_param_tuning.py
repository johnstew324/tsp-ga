from src.preprocessing.data_loader import TSPDataLoader
from src.ga.genetic_algorithm import GeneticAlgorithm
import numpy as np
import pandas as pd
import time

#3 runs for 200 generations each run 
def test_parameter_set(distance_matrix, params, generations=200, num_runs=3):
    results = []
    for _ in range(num_runs):
        ga = GeneticAlgorithm(
            distance_matrix=distance_matrix,
            population_size=params['population_size'],
            elite_size=params['elite_size'],
            tournament_size=params['tournament_size'],
            mutation_rate=params['mutation_rate'],
            crossover_rate=params['crossover_rate'],
            selection_method=params['selection_method'],
            crossover_method=params['crossover_method'],
            mutation_method=params['mutation_method']
        )
        result = ga.evolve(generations=generations)
        results.append(result['best_fitness'])
    # Return average, best and standard deviation of fitness
    return {
        'avg_fitness': np.mean(results),
        'best_fitness': min(results),
        'std_fitness': np.std(results)
    }

def quick_parameter_tuning():
    # Load Berlin52 dataset
    loader = TSPDataLoader('src/data/berlin52.tsp')
    distance_matrix = loader.load_data()
    
    
    # Base configuration
    #picked from common heuristics and research for genetic algorithms on TSP problems,
    base_params = {
        'population_size': 100,  
        'elite_size': 10, # 10% of pop
        'tournament_size': 5,
        'mutation_rate': 0.01,
        'crossover_rate': 0.8,
        'selection_method': 'tournament',
        'crossover_method': 'ERX',
        'mutation_method': 'inversion'
    }
    
    #test configurations
    test_configs = [
        # Base configuration test 
        base_params,
        
        # Test for larger population
        {**base_params, 
         'population_size': 200},
        
        # Test for higher mutation rate
        {**base_params, 
         'mutation_rate': 0.02},
        
        # Test using different crossover method
        {**base_params, 
         'crossover_method': 'PMX'},
        
        # Test cmbined changes of parameters including population size, elite size and mutation
        {**base_params, 
         'population_size': 200,
         'mutation_rate': 0.02,
         'elite_size': 20},
        
        # Test roulette wheel selection
        {**base_params, 
         'selection_method': 'roulette'},
        
        # Testing more aggressive mutation
        {**base_params, 
         'mutation_rate': 0.05,
         'mutation_method': 'scramble'},
        
        # testing larger population, elite size and lower mutation rate ( conservative approach)
        {**base_params,
         'population_size': 150,
         'elite_size': 15,
         'mutation_rate': 0.01},
    ]
    # enumerate through the all the set test configurations
    results = []
    for i, params in enumerate(test_configs, 1):
        print(f"\nTesting configuration {i}/{len(test_configs)}...")
        test_results = test_parameter_set(distance_matrix, params)
        results.append({
            **params,
            **test_results
        })
        print(f"Best fitness: {test_results['best_fitness']:.2f}")
    
    #converts the results to dataFrame and sort by performance
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('best_fitness')
    
    #gets best configuration
    best_config = results_df.iloc[0]
    
    # Print best parameters
    print("\nBest Parameters:")
    print(f"Best Fitness: {best_config['best_fitness']:.2f}")
    print(f"Population Size: {best_config['population_size']}")
    print(f"Elite Size: {best_config['elite_size']}")
    print(f"Tournament Size: {best_config['tournament_size']}")
    print(f"Mutation Rate: {best_config['mutation_rate']}")
    print(f"Crossover Rate: {best_config['crossover_rate']}")
    print(f"Selection Method: {best_config['selection_method']}")
    print(f"Crossover Method: {best_config['crossover_method']}")
    print(f"Mutation Method: {best_config['mutation_method']}")
    
    return dict(best_config)

if __name__ == "__main__":
    print("Starting Berlin52 parameter tuning...")
    start_time = time.time()
    best_params = quick_parameter_tuning()
    print(f"\nTotal tuning time: {time.time() - start_time:.2f} seconds")
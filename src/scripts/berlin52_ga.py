from src.preprocessing.data_loader import TSPDataLoader
from src.ga.genetic_algorithm import GeneticAlgorithm
from src.ga.local_search import two_opt_improvement
import matplotlib.pyplot as plt
import numpy as np
import time


#apply iteratiions of 2-opt with different starting points
class Berlin52GeneticAlgorithm(GeneticAlgorithm):
    def apply_intensive_local_search(self, route, current_best):
        best_route = route.copy()
        best_distance = self.calculate_fitness(route)
        
        # Try multiple starting points for 2-opt
        for i in range(3):  # Number of attempts
            perturbed_route = self.mutation_method(route.copy())
            improved_route, improved_distance = two_opt_improvement(
                perturbed_route, 
                self.distance_matrix,
                max_iterations=100
            )
            
            if improved_distance < best_distance:
                best_route = improved_route
                best_distance = improved_distance
        
        return best_route, best_distance
    
    def evolve(self, generations: int = 300) -> dict:
        population = self.initialize_population()
        best_fitness_history = []
        best_solution = None
        best_fitness = float('inf')
        generations_without_improvement = 0
        
        for gen in range(generations):
            # Calculate fitness for all individuals
            fitness_scores = [self.calculate_fitness(ind) for ind in population]
        
            gen_best_fitness = min(fitness_scores)
            
            #early stopping condition if no improvement for 25 generations for better runtime
            if gen > 50 and all(abs(gen_best_fitness - prev_best) < 0.001 
                               for prev_best in best_fitness_history[-25:]):
                print(f"No significant improvement for 25 generations, stopping at generation {gen}")
                break
            
            # Apply intensive local search every 25 generations
            if gen % 25 == 0 or generations_without_improvement > 10:
                current_best = population[fitness_scores.index(min(fitness_scores))]
                improved_route, improved_fitness = self.apply_intensive_local_search(
                    current_best, best_fitness)
                
                if improved_fitness < best_fitness:
                    best_solution = improved_route
                    best_fitness = improved_fitness
                    generations_without_improvement = 0
                    population[fitness_scores.index(max(fitness_scores))] = improved_route
            
            # Update best solution
            if gen_best_fitness < best_fitness:
                best_fitness = gen_best_fitness
                best_solution = population[fitness_scores.index(gen_best_fitness)]
                generations_without_improvement = 0
            else:
                generations_without_improvement += 1
            
            best_fitness_history.append(best_fitness)
            
            # Create new population
            new_population = []
            
            # implement elitism
            elite_indices = np.argsort(fitness_scores)[:self.elite_size]
            new_population.extend([population[i] for i in elite_indices])
            
            # Fill rest of population
            while len(new_population) < self.population_size:
                if np.random.random() < self.crossover_rate:
                    parent1 = self.selection_method(population)
                    parent2 = self.selection_method(population)
                    child = self.crossover_method(parent1, parent2)
                    
                    if np.random.random() < self.mutation_rate:
                        child = self.mutation_method(child)
                    
                    new_population.append(child)
                else:
                    new_population.append(self.selection_method(population))
                    
            population = new_population
            
            #print best fitness ever 25 generation
            if gen % 25 == 0:
                print(f"Generation {gen}: Best Fitness = {best_fitness:.2f}")
                
            # early stopping if we're very close to optimal
            if best_fitness < 7550:
                print("Found near-optimal solution, stopping early...")
                break
        
        return {
            'best_solution': best_solution,
            'best_fitness': best_fitness,
            'best_fitness_history': best_fitness_history
        }

def run_berlin52_ga(num_runs=3): # 3 runs 
    loader = TSPDataLoader('src/data/berlin52.tsp')
    distance_matrix = loader.load_data()
    
    #optimal parameters found from tuning
    params = {
        'distance_matrix': distance_matrix,
        'population_size': 200,
        'elite_size': 20,
        'tournament_size': 5,
        'mutation_rate': 0.02,
        'crossover_rate': 0.8,
        'selection_method': 'tournament',
        'crossover_method': 'ERX',
        'mutation_method': 'inversion'
    }
    
    print("Running Berlin52 GA with following parameters:")
    for key, value in params.items():
        if key != 'distance_matrix':
            print(f"{key}: {value}")
    
    best_overall_fitness = float('inf')
    best_overall_solution = None
    best_overall_history = None
    
    for run in range(num_runs):
        print(f"\nRun {run + 1}/{num_runs}")
        ga = Berlin52GeneticAlgorithm(**params)
        
        results = ga.evolve(generations=300)
        
        if results['best_fitness'] < best_overall_fitness:
            best_overall_fitness = results['best_fitness']
            best_overall_solution = results['best_solution']
            best_overall_history = results['best_fitness_history']
            
        print(f"Run {run + 1} best fitness: {results['best_fitness']:.2f}")
        
        #early stopping if we're very close to optimal
        if best_overall_fitness < 7550:
            print("Found near-optimal solution, stopping early...")
            break
    
    # Convert path to 1-based indexing
    path = [int(city + 1) for city in best_overall_solution]
    
    return best_overall_fitness, path, best_overall_history

if __name__ == "__main__":
    start_time = time.time()
    best_fitness, best_path, history = run_berlin52_ga()
    total_time = time.time() - start_time
    
    print("\nResults:")
    print("-" * 50)
    print(f"Best fitness found: {best_fitness:.2f}")
    print(f"Optimal solution is: 7,542")
    print(f"Gap to optimal: {((best_fitness - 7542) / 7542 * 100):.2f}%")
    print(f"Total execution time: {total_time:.2f} seconds")
    
    # Save path to file
    with open('berlin52_best_path.txt', 'w') as f:
        f.write(f"Best distance: {best_fitness:.2f}\n")
        f.write(f"Gap to optimal: {((best_fitness - 7542) / 7542 * 100):.2f}%\n")
        f.write(f"Path: [{', '.join(map(str, best_path))}]\n")
    
    print(f"\nBest path saved to 'berlin52_best_path.txt'")
    
    # plot
    plt.figure(figsize=(12, 6))
    plt.plot(history, label='Best Fitness', color='blue')
    plt.axhline(y=7542, color='r', linestyle='--', label='Optimal')
    plt.xlabel('Generation')
    plt.ylabel('Distance (fitness)')
    plt.title(f'Best Solution Found: {best_fitness:.2f}')
    plt.legend()
    plt.grid(True)
    plt.savefig('berlin52_evolution.png')
    plt.show()
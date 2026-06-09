"""
Evolutionary Algorithm for Keyframe-Based Locomotion in HalfCheetah-v5

Overview of my implementation:
    This script optimises a keyframe-based locomotion behavior for the HalfCheetah robot in the MuJoCo environment
(via Gymnasium) using an Evolutionary Algorithm (EA).

Each gene stores 6 torque values which are floats in [-1, 1] range and 1 duration value which is an integer in [MIN_DURATION, MAX_DURATION] range.

My code will follow this evolutionary algorithm cycle as taught to us in class:
    1. Initialisin the population
    2. Evaluate fitness of every individual
    3. Parent selection using one of the three methods
    4. Using crossover and mutation function we generate the offsprings
    5. Then evaluate offspring fitness
    6. Survivor selection using one of the three methods
    7. Repeat until termination criterai is met

Selection schemes implemented:
    fitness proportional selection  
    binary tournament selection
    truncation selection

We will implement one of the 9 possible combinations of selection methods in this code. In this code we are implementing the combination:
    Parent selection : Fitness Proportional
    Survivor selection : Fitness Proportional
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import copy
import os

# These are the parameters I am going to use with the respective chosen values
NUM_KEYFRAMES      = 5       # number of keyframes in one cycle
POP_SIZE           = 20      # Number of chromosomes in the population
NUM_GENERATIONS    = 40      # How many EA iterations to run
CROSSOVER_RATE     = 0.8     # Probability that two parents recombine
MUTATION_RATE      = 0.2     # Probability of mutating each gene value
TORQUE_MIN         = -1.0    # Lower bound for torque values
TORQUE_MAX         =  1.0    # Upper bound for torque values
DURATION_MIN       = 10      # Minimum keyframe duration in timesteps
DURATION_MAX       = 50      # Maximum keyframe duration in timesteps
TOURNAMENT_SIZE    = 2       # k for binary tournament which is usually 2
TRUNCATION_PERCENT = 0.5     # Top fraction kept in truncation selection
SEED               = 42      # Random seed for reproducibility
OUTPUT_DIR         = "."     # Where to save the best-keyframes text file



# 1. Initialisin the population
def initialise_population(pop_size: int, num_keyframes: int, rng: np.random.Generator) -> list[np.ndarray]:
     
    population = []
    for _ in range(pop_size):
        torques   = rng.uniform(TORQUE_MIN, TORQUE_MAX,
                                size=(num_keyframes, 6))    # Random torque values
        
        durations = rng.integers(DURATION_MIN, DURATION_MAX + 1,
                                 size=(num_keyframes, 1)).astype(float)     # Random integer durations
        
        chromosome = np.hstack([torques, durations])
        population.append(chromosome)
    return population


# 2. evaluating the fitness
def evaluate_fitness(chromosome: np.ndarray, env: gym.Env, seed: int = SEED) -> float:

    #our total reward is our fitness val in this case
    num_keyframes  = len(chromosome)
    observation, _ = env.reset(seed=seed)

    keyframe_idx   = 0
    remaining_steps = int(chromosome[keyframe_idx, -1])  # duration of 1st KF
    episode_reward  = 0.0

    while True:
        action = chromosome[keyframe_idx, :-1] # take out the 6 torque values

        observation, reward, terminated, truncated, _ = env.step(action)
        episode_reward += reward

        remaining_steps -= 1        #remaining steps for the current keyframe
        if remaining_steps == 0:
            keyframe_idx    = (keyframe_idx + 1) % num_keyframes
            remaining_steps = int(chromosome[keyframe_idx, -1])

        if terminated or truncated:
            break

    return episode_reward   #fitness value


def evaluate_population(population: list[np.ndarray], env: gym.Env) -> list[float]:

    # here we evaluate every indivisual in the population and return their fitness value
    fitness_values = []
    for i, chromosome in enumerate(population):
        fitness = evaluate_fitness(chromosome, env)
        fitness_values.append(fitness)
        
        #for indivisual printing
        #print(f"  Evaluating individual {i + 1}/{len(population)} " f"| reward = {fitness:.2f}")
    return fitness_values

# 3. selection methods:
#Fitness Proportional selction method:
def fitness_proportional_selection(population: list[np.ndarray],
                                   fitness_values: list[float],
                                   num_select: int,
                                   rng: np.random.Generator
                                   ) -> list[np.ndarray]:

#  Each individual's probability of being chosen is proportional to its fitness relative to the total fitness of the population.
    fitness_arr = np.array(fitness_values, dtype=float)

    # Shift so all values are positive
    min_fit = fitness_arr.min()
    if min_fit <= 0:
        fitness_arr = fitness_arr - min_fit + 1e-6  

    total_fitness  = fitness_arr.sum()
    probabilities  = fitness_arr / total_fitness  

    # Picked indices with replacement according to the computed probabilities
    chosen_indices = rng.choice(len(population), size=num_select,
                                replace=True, p=probabilities)

    selected = [copy.deepcopy(population[i]) for i in chosen_indices]   #deepcopy is made
    return selected


#Binary Tournament:
def binary_tournament_selection(population: list[np.ndarray],
                                 fitness_values: list[float],
                                 num_select: int,
                                 rng: np.random.Generator
                                 ) -> list[np.ndarray]:

# randomly pick TOURNAMENT_SIZE candidates from the population and the candidate with the highest fitness wins and is selected.
    selected = []
    for _ in range(num_select):
        competitor_indices = rng.integers(0, len(population), size=TOURNAMENT_SIZE)
        best_idx = max(competitor_indices, key=lambda idx: fitness_values[idx])
        selected.append(copy.deepcopy(population[best_idx]))
    return selected


# Truncation 

def truncation_selection(population: list[np.ndarray],
                          fitness_values: list[float],
                          num_select: int,
                          rng: np.random.Generator
                          ) -> list[np.ndarray]:

    # Sorting population indices from best to worst fitness
    sorted_indices = np.argsort(fitness_values)[::-1]

    num_elites = max(1, int(len(population) * TRUNCATION_PERCENT))
    elite_indices = sorted_indices[:num_elites]

    chosen_indices = rng.choice(elite_indices, size=num_select, replace=True)
    selected = [copy.deepcopy(population[i]) for i in chosen_indices]
    return selected


# Helper function for selection methods

def select(method: str, population: list[np.ndarray],
           fitness_values: list[float], num_select: int,
           rng: np.random.Generator) -> list[np.ndarray]:
    #  This function picks the correct selection function by name from one of "fitness_proportional", "binary_tournament", "truncation"
    if method == "fitness_proportional":
        return fitness_proportional_selection(population, fitness_values,
                                              num_select, rng)
    elif method == "binary_tournament":
        return binary_tournament_selection(population, fitness_values,
                                           num_select, rng)
    elif method == "truncation":
        return truncation_selection(population, fitness_values,
                                    num_select, rng)
    else:
        raise ValueError(f"Unknown selection method: '{method}'. "
                         "Choose from 'fitness_proportional', "
                         "'binary_tournament', 'truncation'.")


# 4. crossover
def crossover(parent1: np.ndarray, parent2: np.ndarray,
              rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    
#doing Single-point crossover
# A random cut point splits the keyframe sequence and each child gets the first portion from one parent and the remainder from the other.

    if rng.random() > CROSSOVER_RATE:
        return copy.deepcopy(parent1), copy.deepcopy(parent2)

    num_keyframes = len(parent1)
    cut = rng.integers(1, num_keyframes)

    child1 = np.vstack([parent1[:cut], parent2[cut:]])
    child2 = np.vstack([parent2[:cut], parent1[cut:]])

    return child1, child2

#5. mutation
#doing mutation gene by gene
#adding gaussian noise and mutating
def mutate(chromosome: np.ndarray,
           rng: np.random.Generator) -> np.ndarray:

    mutated = copy.deepcopy(chromosome)
    num_keyframes = len(mutated)

    for kf in range(num_keyframes):
        #Mutate torque values
        for j in range(6):
            if rng.random() < MUTATION_RATE:
                noise = rng.normal(0, 0.1)          #small Gaussian noise
                mutated[kf, j] = np.clip(mutated[kf, j] + noise,
                                         TORQUE_MIN, TORQUE_MAX)

        #Mutate duration value
        if rng.random() < MUTATION_RATE:
            noise = rng.integers(-5, 6)              # integer perturbation
            new_dur = int(mutated[kf, 6]) + noise
            mutated[kf, 6] = float(np.clip(new_dur,
                                           DURATION_MIN, DURATION_MAX))

    return mutated

# 6. running the experiment
def run_experiment(parent_selection_method: str,
                   survivor_selection_method: str,
                   pop_size: int = POP_SIZE,
                   num_generations: int = NUM_GENERATIONS,
                   num_keyframes: int = NUM_KEYFRAMES,
                   seed: int = SEED
                   ) -> tuple[np.ndarray, list[float]]:
    
    print("=" * 65)
    print(f"  EA Experiment")
    print(f"  Parent   selection : {parent_selection_method}")
    print(f"  Survivor selection : {survivor_selection_method}")
    print(f"  Population size    : {pop_size}")
    print(f"  Generations        : {num_generations}")
    print(f"  Keyframes          : {num_keyframes}")
    print("=" * 65)

    # random number generator 
    rng = np.random.default_rng(seed)

    # Gymnasium environment with no render for faster evaluation
    env = gym.make("HalfCheetah-v5")

    # 1 Initialise population
    print("\n 1] Initialising population …")
    population = initialise_population(pop_size, num_keyframes, rng)

    # 2: Evaluate initial fitness
    print("\n 2] Evaluating initial population …")
    fitness_values = evaluate_population(population, env)

    # Track the best solution
    best_idx        = int(np.argmax(fitness_values))
    best_chromosome = copy.deepcopy(population[best_idx])
    best_fitness    = fitness_values[best_idx]
    best_per_gen    = [best_fitness]          # convergence data

    print(f"\n  Initial best reward : {best_fitness:.2f}")

    # Main generational loop
    for gen in range(1, num_generations + 1):
        print(f"\n{'─' * 65}")
        print(f"  Generation {gen}/{num_generations}")
        print(f"{'─' * 65}")

        # 3: Parent selection
        num_parents = pop_size if pop_size % 2 == 0 else pop_size + 1
        parents = select(parent_selection_method,
                         population, fitness_values, num_parents, rng)

        # 4: Crossover and Mutation to produce offspring
        offspring = []
        for i in range(0, num_parents, 2):
            p1 = parents[i]
            p2 = parents[i + 1] if i + 1 < num_parents else parents[0]

            # Crossover
            child1, child2 = crossover(p1, p2, rng)

            # Mutation
            child1 = mutate(child1, rng)
            child2 = mutate(child2, rng)

            offspring.extend([child1, child2])

        # Keep exactly pop_size offspring
        offspring = offspring[:pop_size]

        # 5: Evaluate offspring fitness
        print(f"\n  Evaluating {len(offspring)} offspring …")
        offspring_fitness = evaluate_population(offspring, env)

        # 6: Survivor selection
        # Combine current population and the offspring into one 
        combined_pool    = population + offspring
        combined_fitness = fitness_values + offspring_fitness

        # Select pop_size survivors to form the next generation
        survivors = select(survivor_selection_method,
                           combined_pool, combined_fitness, pop_size, rng)

        # Re-evaluate survivors so fitness_values stays in sync
        # Buildig a lookup from id to fitness for efficiency
        id_to_fitness = {}
        for ind, fit in zip(combined_pool, combined_fitness):
            id_to_fitness[id(ind)] = fit

        # After deep-copy inside select() the ids differ, so we evaluate once more
        print(f"\n  Re-evaluating survivors …")
        survivor_fitness = evaluate_population(survivors, env)

        # Update population for next generation
        population    = survivors
        fitness_values = survivor_fitness

        # Track best solution
        gen_best_idx     = int(np.argmax(fitness_values))
        gen_best_fitness = fitness_values[gen_best_idx]

        if gen_best_fitness > best_fitness:
            best_fitness    = gen_best_fitness
            best_chromosome = copy.deepcopy(population[gen_best_idx])

        best_per_gen.append(best_fitness)
        print(f"\n  Generation {gen} best reward : {gen_best_fitness:.2f} "
              f"| All-time best : {best_fitness:.2f}")

    env.close()

    print("\n" + "=" * 65)
    print(f"  Experiment complete.")
    print(f"  Best reward found : {best_fitness:.2f}")
    print("=" * 65)

    return best_chromosome, best_per_gen


# 7. saving best key frames to text file
def save_best_keyframes(chromosome: np.ndarray,
                         filename: str = "best_keyframes.txt") -> None:

    filepath = os.path.join(OUTPUT_DIR, filename)
    K = len(chromosome)
    with open(filepath, "w") as f:
        f.write(f"{K}\n")
        for kf in chromosome:
            line = ", ".join(f"{v:.4f}" for v in kf)
            f.write(line + "\n")
    print(f"\n  Best keyframes saved to: {filepath}")


# makig the convergence plot
def plot_convergence(best_per_gen: list[float],
                     parent_method: str,
                     survivor_method: str,
                     filename: str = "convergence_plot.png") -> None:

    generations = list(range(len(best_per_gen)))

    plt.figure(figsize=(9, 5))
    plt.plot(generations, best_per_gen, marker="o", linewidth=2,
             color="royalblue", markersize=5, label="Best reward")
    plt.xlabel("Generation", fontsize=13)
    plt.ylabel("Episode Reward (Fitness)", fontsize=13)
    plt.title(
        f"EA Convergence – HalfCheetah-v5\n"
        f"Parent: {parent_method}  |  Survivor: {survivor_method}",
        fontsize=13
    )
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=11)
    plt.tight_layout()

    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=150)
    plt.show()
    print(f"\n  Convergence plot saved to: {filepath}")


# visualising the best keyframe and animation
def visualise_best(chromosome: np.ndarray, seed: int = SEED) -> None:
    print("\n  Launching visual playback of the best keyframe sequence …")
    print("  (Close the MuJoCo window to exit.)\n")

    env = gym.make("HalfCheetah-v5", render_mode="human")
    observation, _ = env.reset(seed=seed)

    num_keyframes   = len(chromosome)
    keyframe_idx    = 0
    remaining_steps = int(chromosome[keyframe_idx, -1])
    episode_reward  = 0.0

    while True:
        action = chromosome[keyframe_idx, :-1]
        observation, reward, terminated, truncated, _ = env.step(action)
        episode_reward += reward
        env.render()

        remaining_steps -= 1
        if remaining_steps == 0:
            keyframe_idx    = (keyframe_idx + 1) % num_keyframes
            remaining_steps = int(chromosome[keyframe_idx, -1])

        if terminated or truncated:
            print(f"  Visual episode reward: {episode_reward:.2f}")
            break

    env.close()


# main funcion

def main() -> None:

    PARENT_SELECTION_METHOD   = "fitness_proportional"
    SURVIVOR_SELECTION_METHOD = "fitness_proportional"

#calling all the function to do all the work one by one
    best_chromosome, best_per_gen = run_experiment(
        parent_selection_method   = PARENT_SELECTION_METHOD,
        survivor_selection_method = SURVIVOR_SELECTION_METHOD,
        pop_size                  = POP_SIZE,
        num_generations           = NUM_GENERATIONS,
        num_keyframes             = NUM_KEYFRAMES,
        seed                      = SEED,
    )

    print("\n  Best keyframe sequence:")
    print(f"  {'KF':<5} {'Torques (6 values)':<55} {'Duration'}")
    print("  " + "-" * 70)
    for i, kf in enumerate(best_chromosome):
        torques_str = ", ".join(f"{v:+.4f}" for v in kf[:-1])
        print(f"  {i:<5} {torques_str:<55} {int(kf[-1])}")

   
    print(f"\n  Final best episode reward : {best_per_gen[-1]:.2f}")
    label = f"{PARENT_SELECTION_METHOD}__{SURVIVOR_SELECTION_METHOD}"

    save_best_keyframes(best_chromosome,
                        filename=f"best_keyframes_{label}.txt")

    plot_convergence(best_per_gen,
                     parent_method   = PARENT_SELECTION_METHOD,
                     survivor_method = SURVIVOR_SELECTION_METHOD,
                     filename        = f"convergence_{label}.png")

    visualise_best(best_chromosome, seed=SEED)


if __name__ == "__main__":
    main()
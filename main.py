from collections import defaultdict
from enum import Enum
import matplotlib.pyplot as plt
import random


class Sex(Enum):
    MALE = 0
    FEMALE = 1


class Individual:
    def __init__(self, sex: Sex, has_beauty_gene=False, has_preference_gene=False, age=0):
        self.sex = sex
        self.has_beauty_gene = has_beauty_gene
        self.has_preference_gene = has_preference_gene
        self.age = age
        self.id = id(self)

    def __repr__(self):
        beauty = "Beautiful" if self.has_beauty_gene else "Plain"
        preference = "PrefBeauty" if self.has_preference_gene else "NoPref"
        return f"{self.sex.name}({beauty}, {preference}, Age:{self.age})"


class PopulationSimulator:
    def __init__(self, initial_population=1000, initial_beauty_gene_freq=0.6, initial_preference_gene_freq=0.4,
                 max_population=4000, max_age=6, breeding_age_min=2, breeding_age_max=5, offspring_per_mating=(1, 3),
                 base_survival_rate_per_year=0.85, beautiful_male_survival_rate_per_year=0.80, base_female_mate_probability=0.7, beautiful_pair_mate_rate_over_base=2.0,
                 pref_gene_sex_linked=False, beauty_gene_sex_linked=False, survival_factor_at_max_age=0.7, overpopulation_mate_factor=1/24000):
        self.males = []
        self.females = []
        self.generation = 0
        self.history = []

        self._initialize_population(initial_population, initial_beauty_gene_freq, initial_preference_gene_freq)

        self.max_population = max_population
        self.max_age = max_age
        self.breeding_age_min = breeding_age_min
        self.breeding_age_max = breeding_age_max
        self.offspring_per_mating = offspring_per_mating
        self.base_survival_rate_per_year = base_survival_rate_per_year
        self.beautiful_male_survival_rate_per_year = beautiful_male_survival_rate_per_year
        self.base_female_mate_probability = base_female_mate_probability
        self.beautiful_pair_mate_rate_over_base = beautiful_pair_mate_rate_over_base
        self.beauty_gene_sex_linked = beauty_gene_sex_linked
        self.pref_gene_sex_linked = pref_gene_sex_linked
        self.survival_factor_at_max_age = survival_factor_at_max_age
        self.overpopulation_mate_factor = overpopulation_mate_factor

    def _initialize_population(self, size: int, beauty_freq: float, preference_freq: float):
        """Initialize the population with random individuals"""
        for i in range(size):
            # Create males
            has_beauty = random.random() < beauty_freq
            has_preference = random.random() < preference_freq
            self.males.append(Individual(Sex.MALE, has_beauty, has_preference))

            # Create females
            has_beauty = random.random() < beauty_freq
            has_preference = random.random() < preference_freq
            self.females.append(Individual(Sex.FEMALE, has_beauty, has_preference))

    def _calculate_mating_probability(self, male: Individual, female: Individual):
        """Calculate mating probability based on genes"""
        if male.has_beauty_gene and female.has_preference_gene:
            return self.beautiful_pair_mate_rate_over_base
        return 1.0

    def _mate(self, male: Individual, female: Individual):
        """Create offspring from parents"""
        num_offspring = random.randint(self.offspring_per_mating[0], self.offspring_per_mating[1])
        offspring = []

        for _ in range(num_offspring):
            sex = Sex.MALE if random.random() < 0.5 else Sex.FEMALE

            # Inherit beauty gene
            if self.beauty_gene_sex_linked:
                has_beauty = male.has_beauty_gene
            else:
                has_beauty = male.has_beauty_gene if random.random() < 0.5 else female.has_beauty_gene

            # Inherit preference gene
            if self.pref_gene_sex_linked:
                has_preference = female.has_preference_gene
            else:
                has_preference = male.has_preference_gene if random.random() < 0.5 else female.has_preference_gene

            offspring.append(Individual(sex, has_beauty, has_preference))

        return offspring

    def _survival_check(self, individual):
        """Check if individual survives to next generation"""
        survival_rate = self.base_survival_rate_per_year
        if individual.sex == Sex.MALE and individual.has_beauty_gene:
            survival_rate = self.beautiful_male_survival_rate_per_year

        # Older individuals have lower survival
        age_factor = self.survival_factor_at_max_age + (1.0 - individual.age / self.max_age) * (1 - self.survival_factor_at_max_age)
        survival_rate *= age_factor

        return random.random() < survival_rate

    def _age_population_specific(self, inds: list[Individual]) -> list[Individual]:
        """Age the population and remove those who don't survive"""
        # Age and check survival
        new_inds = []
        for ind in inds:
            ind.age += 1
            if self._survival_check(ind) and ind.age <= self.max_age:
                new_inds.append(ind)
        return new_inds

    def _age_population(self):
        """Age the population and remove those who don't survive"""
        self.males = self._age_population_specific(self.males)
        self.females = self._age_population_specific(self.females)

    def calculate_female_mate_readiness_probability(self):
        overpopulation_factor = self.overpopulation_mate_factor * (len(self.males) + len(self.females))
        return self.base_female_mate_probability * (1 - overpopulation_factor)

    def _reproduce(self):
        """Perform mating and create new offspring"""
        new_offspring = []
        breeding_males = [m for m in self.males if self.breeding_age_min <= m.age <= self.breeding_age_max]
        breeding_females = [f for f in self.females if self.breeding_age_min <= f.age <= self.breeding_age_max]

        # Shuffle to randomize mating order
        random.shuffle(breeding_females)

        for female in breeding_females:
            if not breeding_males:  # No males left to mate with
                break
            if random.random() > self.calculate_female_mate_readiness_probability():
                continue

            # Calculate mating probabilities with all available males
            mating_probs = []
            for male in breeding_males:
                prob = self._calculate_mating_probability(male, female)
                mating_probs.append(prob)

            # Select male based on probabilities
            selected_male = random.choices(breeding_males, weights=mating_probs)[0]
            breeding_males.remove(selected_male)  # Remove to prevent double mating

            # Create offspring
            offspring = self._mate(selected_male, female)
            new_offspring.extend(offspring)

        self.new_offspring = new_offspring

        # Add new offspring to population
        for offspring in new_offspring:
            if offspring.sex == Sex.MALE:
                self.males.append(offspring)
            else:
                self.females.append(offspring)

    def _get_population_stats(self):
        """Calculate current population statistics"""
        stats = {
            'generation': self.generation,
            'total_males': len(self.males),
            'total_females': len(self.females),
            'total_population': len(self.males) + len(self.females),
            'beautiful_males': sum(1 for m in self.males if m.has_beauty_gene),
            'preference_females': sum(1 for f in self.females if f.has_preference_gene),
            'new_offspring': len(self.new_offspring),
            'beautiful_male_ratio': 0,
            'preference_female_ratio': 0
        }

        if stats['total_males'] > 0:
            stats['beautiful_male_ratio'] = stats['beautiful_males'] / stats['total_males']

        if stats['total_females'] > 0:
            stats['preference_female_ratio'] = stats['preference_females'] / stats['total_females']

        return stats

    def print_current_status(self):
        """Print current population status to terminal"""
        stats = self._get_population_stats()

        print(f"\n=== Generation {stats['generation']} ===")
        print(f"Total Population: {stats['total_population']}")
        print(f"Males: {stats['total_males']} | Females: {stats['total_females']}")
        print(f"Beautiful Males: {stats['beautiful_males']} ({stats['beautiful_male_ratio']:.1%})")
        print(f"Females with Beauty Preference: {stats['preference_females']} ({stats['preference_female_ratio']:.1%})")
        print(f"New offspring: {stats['new_offspring']}")

        # Age distribution
        male_ages = [m.age for m in self.males]
        female_ages = [f.age for f in self.females]
        if male_ages:
            print(f"Male Age Range: {min(male_ages)}-{max(male_ages)}")
        if female_ages:
            print(f"Female Age Range: {min(female_ages)}-{max(female_ages)}")

    def _extinct(self):
        amount_males = len(self.males)
        amount_females = len(self.females)
        amount_total = amount_males + amount_females
        if amount_total > self.max_population:
            random.shuffle(self.males)
            random.shuffle(self.females)
            self.males = self.males[:int(amount_males * self.max_population / amount_total)]
            self.females = self.females[:int(amount_females * self.max_population / amount_total)]

    def run_generation(self):
        """Run one generation of simulation"""
        self._age_population()
        self._reproduce()
        self._extinct()
        stats = self._get_population_stats()
        self.history.append(stats)
        self.generation += 1
        self.print_current_status()

    def plot_results(self):
        """Plot the simulation results"""
        if not self.history:
            print("No data to plot. Run some generations first.")
            return

        generations = [h['generation'] for h in self.history]
        total_pop = [h['total_population'] for h in self.history]
        beautiful_ratio = [h['beautiful_male_ratio'] for h in self.history]
        preference_ratio = [h['preference_female_ratio'] for h in self.history]

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))

        # Total population
        ax1.plot(generations, total_pop, 'b-', linewidth=2)
        ax1.set_title('Total Population Over Time')
        ax1.set_xlabel('Generation')
        ax1.set_ylabel('Population Size')
        ax1.grid(True, alpha=0.3)

        # Gene frequencies
        ax2.plot(generations, beautiful_ratio, 'r-', label='Beautiful Male Ratio', linewidth=2)
        ax2.plot(generations, preference_ratio, 'g-', label='Beauty Preference Ratio', linewidth=2)
        ax2.set_title('Gene Frequencies Over Time')
        ax2.set_xlabel('Generation')
        ax2.set_ylabel('Gene Frequency')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Sex ratio
        male_counts = [h['total_males'] for h in self.history]
        female_counts = [h['total_females'] for h in self.history]
        ax3.plot(generations, male_counts, 'blue', label='Males', linewidth=2)
        ax3.plot(generations, female_counts, 'red', label='Females', linewidth=2)
        ax3.set_title('Male vs Female Population')
        ax3.set_xlabel('Generation')
        ax3.set_ylabel('Count')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # Current generation breakdown
        current_stats = self._get_population_stats()
        categories = ['Beautiful\nMales', 'Plain\nMales', 'Preference\nFemales', 'No Preference\nFemales']
        counts = [
            current_stats['beautiful_males'],
            current_stats['total_males'] - current_stats['beautiful_males'],
            current_stats['preference_females'],
            current_stats['total_females'] - current_stats['preference_females']
        ]
        colors = ['lightcoral', 'lightblue', 'lightgreen', 'lightyellow']
        ax4.bar(categories, counts, color=colors, edgecolor='black')
        ax4.set_title('Current Population Composition')
        ax4.set_ylabel('Count')

        plt.tight_layout()
        plt.show()


def main():
    generations_to_run = 200
    experiments = [
        (
            """
            No beauty genes at all at start
            Prediction: Beauty liking gene should fluctuate around initial value
            """,
            lambda: PopulationSimulator(initial_beauty_gene_freq=0.0),
        ),
        (
            """
            No preference genes at all at start
            Prediction: Beauty gene should plummet to 0
            """,
            lambda: PopulationSimulator(initial_preference_gene_freq=0.0),
        ),
        (
            """
            Beauty has no effect on mating, but has slightly less survival rate (i.e. it's not a beauty in the eyes of females)
            Prediction: Beauty gene should plummet to 0
            Results: Correct
            """,
            lambda: PopulationSimulator(base_survival_rate_per_year=0.85, beautiful_male_survival_rate_per_year=0.83, beautiful_pair_mate_rate_over_base=1.0),
        ),
        (
            """
            Beauty has huge positive effect on mating, but no effect on survival rate
            Prediction: Beauty gene should rise to 1.0
            Results: Correct
            """,
            lambda: PopulationSimulator(base_survival_rate_per_year=0.85, beautiful_male_survival_rate_per_year=0.85, beautiful_pair_mate_rate_over_base=2.0),
        ),
        (
            """
            Beauty has huge positive effect on mating, but has slightly worse survival rate
            Prediction: Beauty gene should rise to 1.0
            Results: Correct
            """,
            lambda: PopulationSimulator(base_survival_rate_per_year=0.85, beautiful_male_survival_rate_per_year=0.83, beautiful_pair_mate_rate_over_base=2.0),
        ),
        (
            """
            Beauty has negative effect on mating (ugliness), but has slightly better survival rate
            Prediction: Should be the opposite effect to the "beauty" experiment
            Results: Correct
            """,
            lambda: PopulationSimulator(base_survival_rate_per_year=0.85, beautiful_male_survival_rate_per_year=0.87, beautiful_pair_mate_rate_over_base=0.5),
        ),
    ]

    print("Available experiments:")
    for i, (exp_desc, _) in enumerate(experiments):
        print(i + 1)
        print(exp_desc)
        print()
    print("Please, input the number for corresponding experiment (f.e. 2):")
    i = int(input())
    simulator = experiments[i - 1][1]()



    print("Starting Population Simulation")

    for i in range(generations_to_run):
        simulator.run_generation()
        if len(simulator.males) == 0 or len(simulator.females) == 0:
            print("\nPopulation extinction occurred!")
            break

    simulator.plot_results()

    print("\n=== FINAL ANALYSIS ===")
    final_stats = simulator._get_population_stats()
    print(f"After {final_stats['generation']} generations:")
    print(f"Final population: {final_stats['total_population']}")
    print(f"Beautiful male frequency: {final_stats['beautiful_male_ratio']:.1%}")
    print(f"Beauty preference frequency: {final_stats['preference_female_ratio']:.1%}")


if __name__ == "__main__":
    main()


from dataclasses import dataclass
from operator import attrgetter

from .solver import EigenResult
from .basis import HarmonicOscillatorBasisSet

## not include eigenvector; get it by block idx
@dataclass(slots=True)
class SingleParticleLevel:
    energy      : float
    parity      : int
    erqk        : int
    block_index : int

@dataclass(slots=True)
class HamiltonianResult:
    positive_result         : list[EigenResult]
    negative_result         : list[EigenResult]
    basis_set               : HarmonicOscillatorBasisSet
    single_particle_level   : list[SingleParticleLevel] | None = None

    def single_particle_level_get(self):
        self.single_particle_level = hamiltonian_results_postprocess(self.positive_result, self.negative_result)




def hamiltonian_results_postprocess(positive_results: list[EigenResult], negative_results: list[EigenResult]):
    energy_results = [SingleParticleLevel(result.eigenvalue, 1, 1, i) for i, result in enumerate(positive_results)]
    energy_results += [SingleParticleLevel(result.eigenvalue, -1, 1, i) for i, result in enumerate(negative_results)]
    
    energy_results.sort(key=attrgetter("energy"))
    return energy_results

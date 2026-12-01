# Python Examples

Each script runs independently and generates its own inputs. Run the commands from the repository root. Use a desktop Python environment for Matplotlib plots and animations.

## Physics exercises

```bash
python -m pip install numpy matplotlib scipy
python examples/physics/01_particle_in_a_box.py
```

| Example | What it does | Dependencies |
| --- | --- | --- |
| [1D heat conduction](physics/heat_conduction_1d.py) | Solves a steady heat equation with a finite-volume discretization. | NumPy, SciPy, Matplotlib |
| [P1 · Particle in a box](physics/01_particle_in_a_box.py) | Compares numerical and analytical energy levels and plots eigenfunctions. | NumPy, Matplotlib |
| [P2 · Double pendulum](physics/02_double_pendulum.py) | Integrates and animates double-pendulum motion. | NumPy, SciPy, Matplotlib |
| [P3 · Quantum harmonic oscillator](physics/03_quantum_harmonic_oscillator.py) | Computes and plots the lowest energy eigenstates. | NumPy, Matplotlib |
| [P4 · 2D Laplace equation](physics/04_laplace_equation_2d.py) | Solves for the potential on a square with Dirichlet boundary conditions. | NumPy, SciPy, Matplotlib |
| [P5 · Driven quantum well](physics/05_driven_quantum_well.py) | Tracks the wavefunction and state populations under a periodic drive. | NumPy, SciPy, Matplotlib |
| [P6 · Condensate breathing mode](physics/06_condensate_breathing_mode.py) | Simulates condensate motion after a trap quench. | NumPy, Matplotlib |
| [P7 · Lennard–Jones molecular dynamics](physics/07_lennard_jones_molecular_dynamics.py) | Simulates particles in a periodic 2D box and plots radial distribution, temperature, and pressure. | NumPy, Matplotlib |
| [P8 · Heisenberg spin chain](physics/08_heisenberg_spin_chain.py) | Diagonalizes the spin-chain Hamiltonian and computes specific heat and susceptibility. | NumPy, Matplotlib |

## Agent-based simulations

These examples compare nutrient-search strategies in a simulated bacterial population.

```bash
python -m pip install numpy matplotlib memory_profiler
python examples/agent-based/bacteria_local_search.py
```

| Example | Search mechanism | Dependencies |
| --- | --- | --- |
| [Immediate local search](agent-based/bacteria_local_search.py) | Searches nearby cells for nutrients. | NumPy, Matplotlib, `memory_profiler` |
| [Neighbourhood search](agent-based/bacteria_neighborhood_search.py) | Searches a configurable neighbourhood for nutrients. | NumPy, Matplotlib |
| [Global exhaustive search](agent-based/bacteria_global_search.py) | Searches the grid for the nearest nutrient source. | NumPy, Matplotlib, `memory_profiler` |
| [Approximate search with breadth-first updates](agent-based/bacteria_approximate_search.py) | Maintains a nutrient distance map using multi-source breadth-first search. | NumPy, Matplotlib, `memory_profiler` |

## Interactive dashboard

The [epidemic simulation dashboard](dashboards/epidemic_simulation_dashboard.py) runs in a browser. Install Dash 2.x because the script uses the Dash 2 server API.

```bash
python -m pip install numpy plotly "dash<3"
python examples/dashboards/epidemic_simulation_dashboard.py
```

With the script running, open [the dashboard](http://127.0.0.1:8051/) in a browser.

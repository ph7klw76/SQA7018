# SQA7018 Computational Methods

Course notes and Python examples for numerical methods, computational physics, scientific machine learning, and agent-based modelling.

![SQA7018 course image](https://github.com/user-attachments/assets/ab4cb565-f50f-4f9b-befe-7b5889872a7f)

## Study tracks

| Track | Topics |
| --- | --- |
| [Foundations](docs/README.md#foundations) | Computational thinking, power sets, and cellular automata |
| [Numerical methods](docs/README.md#numerical-methods) | Nonlinear fitting, Jacobians, covariance, and parameter uncertainty |
| [Computational physics](docs/README.md#computational-physics) | Quantum mechanics, Monte Carlo magnetism, and superconductivity |
| [Scientific machine learning](docs/README.md#scientific-machine-learning) | Equivariant networks and stationary-action-informed learning |
| [Case studies](docs/README.md#case-studies) | Drone package delivery |

The [course index](docs/README.md) lists all notes and further reading. The [examples guide](examples/README.md) covers the numbered physics exercises, agent-based simulations, and interactive dashboard.

## Run an example

From the repository root, run the particle-in-a-box exercise. It prints the first three energy levels and plots their eigenfunctions.

```bash
python -m pip install numpy matplotlib
python examples/physics/01_particle_in_a_box.py
```

## License

This repository is available under the [MIT license](LICENSE). Earlier file paths are available in the [previous layout](https://github.com/ph7klw76/SQA7018/tree/bcdbc6cafa6c542c5592da3e66eb602c62d64385).

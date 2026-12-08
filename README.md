# Neural Swarm Choreography

Neural Swarm Choreography studies formation control for simulated mobile agents. A shared neural network learns control actions from a classical expert and operates on local observations in MuJoCo.

A formation planner assigns target positions. The controller maps each agent's observation to a velocity command, and a shared low-level controller applies forces through MuJoCo actuators. Neural policies are evaluated in closed loop against classical baselines under matched experimental conditions.

## Demonstration

https://github.com/user-attachments/assets/e7667712-2e99-4f20-b0ae-39bce60773b8

The demonstration follows recorded simulation rollouts through formation tracking, disturbance response, and a failed 128-agent trial.

## Method

1. Generate expert demonstrations across independent simulation episodes.
2. Split data by episode and fit normalization on the training split only.
3. Train shared multilayer perceptrons by supervised regression.
4. Deploy the frozen policies in closed-loop simulations.
5. Compare controllers on paired seeds and scenario conditions.

The study includes two observation configurations: a target-focused model and a neighbor-aware model. Both use the same simulation and actuator interface as the classical controllers.

## Results

Each condition uses 20 environment seeds. The neural results below report three independently trained neighbor-aware models; the classical expert is evaluated once per environment seed.

| Scenario | Neural success | Expert success |
| --- | --- | --- |
| Dynamic ring | 20/20 for each model | 20/20 |
| Static grid | 18/20, 18/20, 17/20 | 20/20 |
| 128 agents, constant density | 0/20 for each model | 18/20 |

In the dynamic ring scenario, mean tracking RMSE was 0.0312, 0.0333, and 0.0317 m for the neural models, compared with 0.0265 m for the expert. Tracking is evaluated over the interval [10, 60) seconds; acquisition and full-episode error are reported separately.

Formation success does not imply collision-free motion. In the 128-agent constant-density condition, none of the neural or expert groups contained a collision-free episode. [Experimental results](docs/results.md) describe the evaluation and its limitations.

## Repository structure

```text
configs/             simulation, controller, dataset, training, and evaluation settings
src/hive/            simulation, planning, observations, policies, and evaluation
tests/               tests for the core pipeline
docs/results.md      experimental findings and limitations
```

## Setup

Python 3.11 or 3.12 is required. The following installation is intended for a fresh environment; a clean installation has not yet been independently verified for this release.

```bash
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install -e '.[test]'
python -m pytest
```

To inspect the available commands:

```bash
python -m hive.cli --help
```

The `generate-data`, `train`, `closed-loop`, and `evaluate` commands require paths to generated run directories. Use each command's `--help` option for its arguments. Generated datasets, trained checkpoints, and evaluation recordings are not included in this repository.

The frozen expert verification also checks Python, NumPy, and MuJoCo versions against its recorded environment: Python 3.12.0, NumPy 2.5.4, and MuJoCo 3.17.0. Two small expert-validation records are included because dataset generation verifies their original hashes. A different environment may fail this check.

## Limitations

- The neural controllers do not consistently generalize to every tested formation or population size.
- A successful formation score does not establish collision-free operation.
- The results are from simulation and do not establish performance on physical robots.
- The original experiment artifacts are not included in this source-only release.

## License

No license has been specified for this repository.

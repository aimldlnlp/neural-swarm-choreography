# Experimental results

The study used 20 paired environment seeds per condition and three independently trained neural models per observation configuration. Classical controllers were evaluated once per environment seed. The 16-agent scaling conditions reuse matching nominal grid episodes and are not independent experiments.

The nominal evaluation contains 800 records and the robustness evaluation 2,880 records. The final robustness audit checked 2,744 unique archives, all records, and 360 paired condition and seed groups. It checked stored contact totals and classifications but did not independently reconstruct contact onsets. The original raw artifacts are not distributed with this source release.

## Formation tracking and contacts

Dynamic tracking is evaluated over [10, 60) seconds. Acquisition and full-episode error are reported separately. For dynamic ring, the neighbor-aware models each succeeded in 20/20 episodes, as did the expert. Their mean tracking RMSEs were 0.0312, 0.0333, and 0.0317 m, compared with 0.0265 m for the expert.

For static grid, the neural models succeeded in 18/20, 18/20, and 17/20 episodes; the expert succeeded in 20/20. Neural groups recorded 25, 8, and 13 contact onsets, compared with 2 for the expert. For static spiral, each neural model succeeded in 20/20 episodes, while recording 35, 40, and 73 contact onsets. The expert succeeded in 20/20 with no contact onsets. Success does not require collision-free motion.

## Generalization and disturbance

At constant density with 128 agents, all three neural models succeeded in 0/20 episodes and the expert succeeded in 18/20. None of these four groups contained a collision-free episode. The neural mean steady-state RMSEs were 0.3005, 0.2919, and 0.2979 m; the expert mean was 0.0593 m.

The paired neural-minus-expert RMSE differences were 0.2412 m (95% bootstrap interval 0.1928 to 0.2845), 0.2326 m (0.1951 to 0.2699), and 0.2386 m (0.1978 to 0.2781). Each interval uses 1,000 resamples of environment seeds for one trained model. Three training seeds do not establish a population-level distribution over training runs.

On unseen dynamic flower, the neural models succeeded in 0/20, 19/20, and 20/20 episodes; the expert succeeded in 20/20. For one neural training seed, all 20 eligible trials recovered at each of the three disturbance magnitudes. Eligibility depends on the recorded recovery precondition, so this does not establish recovery from every initial state.

The dataset schedule confounds formation family with transition and disturbance type. Successful compact recordings omit individual substep force and velocity traces. Four damaged archives were restored to their original recorded hashes; the original cause of corruption was not established.

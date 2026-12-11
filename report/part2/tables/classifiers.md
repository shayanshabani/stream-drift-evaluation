| Name   | CapyMOA class                  | Non-default settings                 | Drift handling                                       |
|:-------|:-------------------------------|:-------------------------------------|:-----------------------------------------------------|
| HT     | HoeffdingTree                  | random_seed=1                        | no drift handling (baseline)                         |
| HAT    | HoeffdingAdaptiveTree          | random_seed=1                        | ADWIN in each node, replaces subtrees that get worse |
| KNN    | KNN                            | random_seed=1, k=3, window_size=1000 | implicit forgetting with a sliding window            |
| LB     | LeveragingBagging              | random_seed=1, ensemble_size=10      | ADWIN per member, resets the worst member on change  |
| ARF    | AdaptiveRandomForestClassifier | random_seed=1, ensemble_size=10      | warning/drift ADWIN per tree + background trees      |

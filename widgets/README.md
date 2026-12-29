# Optimization widgets

The interactive widgets in the Optimization courses (Modern Decision-Making) on MIT Learn. The courses load
each widget from this folder through GitHub Pages, so every link below opens the exact page learners see.

## 6.7200.1x Optimization: Optimization

| Widget | Where |
| --- | --- |
| [Market Ferry](https://codey-m.github.io/optimization/widgets/market-ferry/index.html) | Unit 1: Gradient descent, Unit overview |
| [Worked-solution figure](https://codey-m.github.io/optimization/widgets/widget-solution-figures.html) | Unit 1: Gradient descent, Lec. 2: Basic setup; Unit 2: Beyond gradient descent, Lec. 4: Applications |
| [Three runs from the same start](https://codey-m.github.io/optimization/widgets/widget-conditioning-replay.html) | Unit 1: Gradient descent, Lec. 2: Basic setup |
| [Change the reference and watch the budget move](https://codey-m.github.io/optimization/widgets/debrief-change-the-reference.html) | Unit 2: Beyond gradient descent, Problem Set 2 |

## 6.7200.2x Optimization: Online Learning

| Widget | Where |
| --- | --- |
| [Rush Hour · Ace’s traffic desk](https://codey-m.github.io/optimization/widgets/widget-rush-hour.html) | Unit 1: Full information, Lec. 2: Learning under full information; Unit 2: Bandit feedback and applications, Lec. 3: Bandit setting |
| [Beat the learning algorithm](https://codey-m.github.io/optimization/widgets/widget-beat-the-learner.html) | Unit 1: Full information, Lec. 2: Learning under full information |
| [What can you learn from one choice?](https://codey-m.github.io/optimization/widgets/widget-one-choice.html) | Unit 2: Bandit feedback and applications, Lec. 3: Bandit setting |

## 6.7200.3x Optimization: Dynamic Optimization

| Widget | Where |
| --- | --- |
| [How hard should you correct?](https://codey-m.github.io/optimization/widgets/widget-how-hard-to-correct.html) | Unit 1: Control, Lec. 2: Control basics |
| [Set A's action in two processes](https://codey-m.github.io/optimization/widgets/widget-policy-arrows.html) | Unit 2: Markov decision processes, Lec. 3: Markov decision processes: basics |
| [Is the shortcut worth it?](https://codey-m.github.io/optimization/widgets/widget-shortcut-worth-it.html) | Unit 2: Markov decision processes, Lec. 3: Markov decision processes: basics |
| [Worked-solution figure](https://codey-m.github.io/optimization/widgets/widget-solution-figures.html) | Unit 2: Markov decision processes, Lec. 4: Markov decision processes: applications |
| [See where the planner stops looking](https://codey-m.github.io/optimization/widgets/debrief-planner-lookahead.html) | Unit 2: Markov decision processes, Problem Set 2 |

## 6.7200.4x Optimization: Game Theory

| Widget | Where |
| --- | --- |
| [Would either player switch?](https://codey-m.github.io/optimization/widgets/widget-would-either-switch.html) | Unit 1: Equilibria and learning in games, Lec. 1: Setting and equilibria |
| [Worked-solution figure](https://codey-m.github.io/optimization/widgets/widget-solution-figures.html) | Unit 1: Equilibria and learning in games, Lec. 1: Setting and equilibria; Unit 1: Equilibria and learning in games, Lec. 2: Other equilibria, and learning in games |
| [What did your recommendation tell you?](https://codey-m.github.io/optimization/widgets/widget-recommendations.html) | Unit 1: Equilibria and learning in games, Lec. 2: Other equilibria, and learning in games |
| [Play Kuhn poker](https://codey-m.github.io/optimization/widgets/widget-kuhn-poker.html) | Unit 2: Extensive-form games, Lec. 3: Extensive-form games |
| [Kuhn poker checks](https://codey-m.github.io/optimization/widgets/kuhn-checks.html) | Unit 2: Extensive-form games, Lec. 3: Extensive-form games |
| [Pilot, Scout and Racer take on Ace](https://codey-m.github.io/optimization/widgets/widget-kuhn-bean-match.html) | Unit 2: Extensive-form games, Lec. 3: Extensive-form games |
| [How strong a magnet?](https://codey-m.github.io/optimization/widgets/widget-magnet-strength.html) | Unit 2: Extensive-form games, Lec. 4: Multi-agent deep reinforcement learning |
| [Replay or let customers respond](https://codey-m.github.io/optimization/widgets/widget-two-evaluators.html) | Unit 2: Extensive-form games, Problem Set 2 |

## How this folder works

Nothing here is edited by hand. Each widget is developed in the course repository, and that repository's
`_workfiles/practice/wire_widgets.py` copies it here and rewrites this README, except the pages listed under
Placed by hand below. Only pages a course uses live
here, with the asset folders they load (`characters/`, `lib/`). Builds not yet placed in a course wait in
`../demos/`. A push to `main` updates the live widget a minute or two later, with no course import. The
repository name is part of every widget address, so it must never change.

## Placed by hand

These pages have no source in the course repository yet, so a change to them is made here
directly. `market-ferry/index.html`.

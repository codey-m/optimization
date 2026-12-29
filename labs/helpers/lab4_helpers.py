"""Provided code for Lab 4, 6.7200.4x. The public copy in codey-m/optimization (labs/helpers/) is written by
make_lab4_helpers.py from the course repository; do not edit it by hand.

Both games use one layout. A player's information sets are rows, ordered so that a parent comes before its
children. parent[i] is the row of the player's previous decision (-1 at a root) and parent_action[i] is the
action taken there. A strategy is a (rows, actions) array whose rows sum to 1 over the legal actions, and a
gradient has the same shape: entry (i, a) is the player's expected payoff from the games that end with their
own last action being a at row i, weighted by how likely the opponent and chance are to reach them.
"""
import io
import json
import time
import zipfile

import numpy as np

SNAP = 1e-12     # regret increments this close to zero, relative to the row, are ties and count as zero
SMALL = 1e-20    # below this a row's weight counts as zero (the package's own threshold)

CONFIGS = {
    "C0": dict(label="CFR", rmplus=False, alternation=False, averaging="uniform"),
    "C1": dict(label="C0 + regret matching+", rmplus=True, alternation=False, averaging="uniform"),
    "C2": dict(label="C0 + alternating updates", rmplus=False, alternation=True, averaging="uniform"),
    "C3": dict(label="C0 + linear averaging", rmplus=False, alternation=False, averaging="linear"),
    "C4": dict(label="CFR+ (all three)", rmplus=True, alternation=True, averaging="linear"),
}


# ── games ──────────────────────────────────────────────────────────────────────────────────────────────────────

class Game:
    """parent, parent_action and legal are per player; gradient(x0, x1) returns (g0, g1, ev0)."""

    def uniform(self, p):
        return self.legal[p] / self.legal[p].sum(1, keepdims=True)

    def uniform_pair(self):
        return [self.uniform(0), self.uniform(1)]

    def rows(self, p):
        return len(self.parent[p])


class Kuhn(Game):
    """Kuhn poker, as in lecture 4.3. Player 0's rows: J, Q, K, then J, Q, K after check and bet. Player 1's
    rows: J, Q, K after a check, then J, Q, K after a bet. Action 0 is check or fold, action 1 bet or call."""

    name = "Kuhn poker"
    actions = ("check/fold", "bet/call")

    def __init__(self):
        self.keys = [["J", "Q", "K", "J, check, bet", "Q, check, bet", "K, check, bet"],
                     ["J, check", "Q, check", "K, check", "J, bet", "Q, bet", "K, bet"]]
        self.parent = [np.array([-1, -1, -1, 0, 1, 2]), np.full(6, -1)]
        self.parent_action = [np.array([-1, -1, -1, 0, 0, 0]), np.full(6, -1)]
        self.legal = [np.ones((6, 2), bool), np.ones((6, 2), bool)]
        terminals = []
        for c0 in range(3):
            for c1 in range(3):
                if c0 == c1:
                    continue
                s = 1 if c0 > c1 else -1
                terminals += [(c0, 0, c1, 0, s), (3 + c0, 0, c1, 1, -1), (3 + c0, 1, c1, 1, 2 * s),
                              (c0, 1, 3 + c1, 0, 1), (c0, 1, 3 + c1, 1, 2 * s)]
        self._terminals = terminals

    @staticmethod
    def equilibrium(alpha=1 / 6):
        """Kuhn's equilibrium family for player 0 (alpha from 0 to 1/3), with player 1's equilibrium reply."""
        x0 = np.array([[1 - alpha, alpha], [1, 0], [1 - 3 * alpha, 3 * alpha],
                       [1, 0], [2 / 3 - alpha, alpha + 1 / 3], [0, 1]])
        x1 = np.array([[2 / 3, 1 / 3], [1, 0], [0, 1], [1, 0], [2 / 3, 1 / 3], [0, 1]])
        return [x0, x1]

    def gradient(self, x0, x1):
        s0, s1 = _reach(x0, self.parent[0], self.parent_action[0]), _reach(x1, self.parent[1], self.parent_action[1])
        g0, g1 = np.zeros_like(s0), np.zeros_like(s1)
        for r0, a0, r1, a1, u in self._terminals:
            g0[r0, a0] += s1[r1, a1] * u / 6
            g1[r1, a1] -= s0[r0, a0] * u / 6
        return g0, g1, float((s0 * g0).sum())


class CornerPTTT(Game):
    """Abrupt phantom tic-tac-toe with both opening moves fixed: player 0 holds the center (cell 4), player 1 a
    corner (cell 0), and both know it. Cells are numbered 0 to 8 from the top left. The game comes from
    exp-a-spiel (Gabriele Farina, MIT license) with the course's patch."""

    name = "phantom tic-tac-toe, center against corner"
    OPENING = ([4], [0])

    def __init__(self):
        import eas
        self.eas = eas
        eas.set_pttt_opening(*self.OPENING, True)
        self.traverser = eas.CornerAbruptPtttTraverser()
        x0, x1 = self.traverser.construct_uniform_strategies()
        self.parent, self.parent_action, self.legal = [], [], []
        for p, x in ((0, x0), (1, x1)):
            n = x.shape[0]
            parent, action = np.empty(n, np.int64), np.empty(n, np.int64)
            for r in range(n):
                parent[r], action[r] = self.traverser.parent_index_and_action(p, r)
            parent[0], action[0] = -1, -1          # the package marks its root row as its own parent
            self.parent.append(parent)
            self.parent_action.append(action)
            self.legal.append(x > 0)

    def gradient(self, x0, x1):
        r = self.traverser.ev_and_exploitability(np.ascontiguousarray(x0, np.float64),
                                                 np.ascontiguousarray(x1, np.float64))
        return np.asarray(r.gradient[0]), np.asarray(r.gradient[1]), float(r.ev0)

    def package_values(self, x0, x1):
        """The package's own expected value and best-response values, for checking yours."""
        r = self.traverser.ev_and_exploitability(np.ascontiguousarray(x0, np.float64),
                                                 np.ascontiguousarray(x1, np.float64))
        return dict(ev0=float(r.ev0), br0=float(r.expl[1] + r.ev0), br1=float(r.expl[0] - r.ev0))

    def infoset(self, p, row):
        return self.traverser.infoset_desc(p, row)


def _reach(x, parent, parent_action):
    sf = np.array(x, float)
    for i in range(len(sf)):
        if parent[i] >= 0:
            sf[i] *= sf[parent[i], parent_action[i]]
    return sf


def behavioral(sf, legal):
    """Turn a sequence-form strategy back into a behavioral one: normalize each row; an unreachable row is uniform."""
    s = np.where(legal, sf, 0.0).sum(1, keepdims=True)
    return np.where(s > SMALL, sf / np.where(s > SMALL, s, 1.0), legal / legal.sum(1, keepdims=True))


# ── evaluation ─────────────────────────────────────────────────────────────────────────────────────────────────

def nash_conv(game, pair, best_response_value):
    """How much the two best responders gain together: zero exactly at an equilibrium."""
    g0, g1, ev0 = game.gradient(*pair)
    br0 = best_response_value(g0, game.parent[0], game.parent_action[0], game.legal[0])
    br1 = best_response_value(g1, game.parent[1], game.parent_action[1], game.legal[1])
    return br0 + br1


def head_to_head(game, a, b):
    """Strategy pair a's average payoff per game against pair b, each playing both seats once."""
    return 0.5 * (game.gradient(a[0], b[1])[2] - game.gradient(b[0], a[1])[2])


def head_to_head_table(game, pairs):
    names = list(pairs)
    n = len(names)
    table = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            table[i, j] = head_to_head(game, pairs[names[i]], pairs[names[j]])
            table[j, i] = -table[i, j]
    field = {names[i]: float(table[i].sum() / (n - 1)) for i in range(n)}
    return names, table, field


# ── CFR ────────────────────────────────────────────────────────────────────────────────────────────────────────

class Run:
    def __init__(self, config):
        self.config = config
        self.average, self.current = {}, {}
        self.seconds_per_traversal = None


def run_cfr(game, config, budgets, regret_matching, sequence_form, counterfactual_values, quiet=False):
    """Run one configuration of CFR, keeping the average and current strategies at each budget.

    A budget counts traversals: one traversal computes both players' gradients. With alternating updates a
    traversal updates one player, so each player is updated every other traversal; without, both every time.
    The average is taken in sequence form, weighted 1 per update (uniform) or t at a player's t-th update
    (linear), starting from the uniform strategy, as in exp-a-spiel's CfrSolver.
    """
    conf = CONFIGS[config] if isinstance(config, str) else config
    budgets = sorted(set(budgets))
    x = game.uniform_pair()
    regrets = [np.zeros_like(x[0]), np.zeros_like(x[1])]
    avg = [sequence_form(x[p], game.parent[p], game.parent_action[p]) for p in (0, 1)]
    weight = [1.0, 1.0]          # the uniform start counts as the first strategy
    updates = [1, 1]
    steps = 0
    run = Run(conf)
    started = time.time()
    for t in range(1, budgets[-1] + 1):
        g = game.gradient(x[0], x[1])[:2]
        for _ in range(1 if conf["alternation"] else 2):
            p = steps % 2
            cfv = counterfactual_values(g[p], x[p], game.parent[p], game.parent_action[p])
            legal = game.legal[p]
            r = np.where(legal, cfv - (x[p] * cfv).sum(1, keepdims=True), 0.0)
            scale = np.abs(np.where(legal, cfv, 0.0)).max(1, keepdims=True)
            r[np.abs(r) <= SNAP * scale] = 0.0
            regrets[p] = regrets[p] + r
            x[p] = regret_matching(regrets[p], legal)
            if conf["rmplus"]:                     # as exp-a-spiel does: the strategy first, then the clip
                regrets[p] = np.maximum(regrets[p], 0.0)
            updates[p] += 1
            w = 1.0 if conf["averaging"] == "uniform" else float(updates[p])
            weight[p] += w
            avg[p] = avg[p] + (w / weight[p]) * (sequence_form(x[p], game.parent[p], game.parent_action[p]) - avg[p])
            steps += 1
        if t in budgets:
            run.average[t] = [behavioral(avg[p], game.legal[p]) for p in (0, 1)]
            run.current[t] = [x[0].copy(), x[1].copy()]
    run.seconds_per_traversal = (time.time() - started) / budgets[-1]
    if not quiet:
        print(f"{config if isinstance(config, str) else conf['label']}: {budgets[-1]} traversals, "
              f"{run.seconds_per_traversal:.3f} s each")
    return run


def check_against_package(game, regret_matching, sequence_form, counterfactual_values, best_response_value):
    """Your functions against exp-a-spiel's own: best responses to the uniform strategy, and plain CFR's
    average after three traversals. Returns the largest differences."""
    u = game.uniform_pair()
    g0, g1, _ = game.gradient(*u)
    pkg = game.package_values(*u)
    br = max(abs(best_response_value(g0, game.parent[0], game.parent_action[0], game.legal[0]) - pkg["br0"]),
             abs(best_response_value(g1, game.parent[1], game.parent_action[1], game.legal[1]) - pkg["br1"]))
    eas = game.eas
    solver = eas.CornerAbruptPtttCfrSolver(game.traverser, eas.CfrConf(
        avg=eas.AveragingStrategy.UNIFORM, alternation=False, dcfr=False, rmplus=False, predictive=False))
    for _ in range(3):
        solver.step()
    theirs = solver.avg_bh()
    mine = run_cfr(game, "C0", [3], regret_matching, sequence_form, counterfactual_values, quiet=True).average[3]
    cfr = max(float(np.abs(mine[p] - np.asarray(theirs[p])).max()) for p in (0, 1))
    return dict(best_response=br, cfr=cfr)


# ── submission ─────────────────────────────────────────────────────────────────────────────────────────────────

def validate(game, pair):
    """The checks the grading service runs first. Returns a list of problems; empty means valid."""
    problems = []
    for p, x in enumerate(pair):
        x = np.asarray(x)
        shape = (game.rows(p), game.legal[p].shape[1])
        if x.shape != shape:
            problems.append(f"player {p}: shape {x.shape}, expected {shape}")
            continue
        if not np.isfinite(x).all():
            problems.append(f"player {p}: values that are not finite")
            continue
        if (x < 0).any() or (x > 1).any():
            problems.append(f"player {p}: values outside 0 to 1")
        if np.abs(x.sum(1) - 1).max() > 1e-9:
            problems.append(f"player {p}: rows that do not sum to 1")
        if (x[~game.legal[p]] != 0).any():
            problems.append(f"player {p}: probability on illegal actions")
    return problems


def certify(game, pair, budget, path="lab4_submission.zip"):
    """Write the submission file, only if every check passes."""
    problems = validate(game, pair)
    if problems:
        raise ValueError("Not written: " + "; ".join(problems))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in (0, 1):
            arr = io.BytesIO()
            np.save(arr, np.asarray(pair[p], np.float64))
            z.writestr(f"pl{p}.npy", arr.getvalue())
        z.writestr("run.json", json.dumps(dict(game="corner 4-0", config="C4", budget=int(budget))))
    with open(path, "wb") as f:
        f.write(buf.getvalue())
    print(f"Wrote {path} ({len(buf.getvalue()) / 1e6:.2f} MB): the average strategy after {budget} traversals.")
    return path


# ── display ────────────────────────────────────────────────────────────────────────────────────────────────────

def show_game(moves=(1, 2, 2, 8, 7)):
    """Play a short game from the fixed opening and show what each player knows after each probe."""
    import eas
    eas.set_pttt_opening(*CornerPTTT.OPENING, True)
    s = eas.CornerAbruptPtttState()
    mark, name = "XO", ("X (player 0)", "O (player 1)")
    held = [{4}, {0}]                       # the true board
    known = [{0}, {4}]                      # opponent cells each player knows about
    print("Opening: X holds the center (cell 4) and O the top-left corner (cell 0), and both know it.")
    print("Cells are numbered 0 to 8 from the top left. A probe of a taken cell fails, and the turn passes.\n")
    for cell in moves:
        if s.is_terminal():
            break
        p = s.player()
        seen = s.infoset_desc()
        landed = cell not in held[1 - p]
        s.next(cell)
        (held[p] if landed else known[p]).add(cell)
        outcome = "placed" if landed else f"already {mark[1 - p]}'s, so now {mark[p]} knows it"
        print(f"{name[p]} has seen {seen!r} and probes cell {cell}: {outcome}.")
    if s.is_terminal():
        w = s.winner()
        print("\n" + ("A draw." if w is None else f"{mark[w]} has three in a row and wins."))
    rows = [_board(held[0], held[1]), _board(held[0], known[0] & held[1]), _board(known[1] & held[0], held[1])]
    print("\n  true board   X's view   O's view")
    for line in zip(*rows):
        print("     " + "        ".join(line))
    print("\nIn an information-set string, '4*' means 'I placed a mark on cell 4' and '2.' means 'cell 2 was taken'.")


def _board(xs, os_):
    cells = ["X" if c in xs else "O" if c in os_ else "." for c in range(9)]
    return ["".join(cells[r * 3:r * 3 + 3]) for r in range(3)]


def print_ladder(runs, game, best_response_value, current=False):
    """NashConv of each run's average strategy at each budget, the current strategy's in brackets if asked."""
    budgets = sorted(next(iter(runs.values())).average)
    print(f"{'NashConv':34}" + "".join(f"{t:>16}" for t in budgets) + f"{'s per traversal':>18}")
    for name, run in runs.items():
        cells = []
        for t in budgets:
            a = nash_conv(game, run.average[t], best_response_value)
            c = f" ({nash_conv(game, run.current[t], best_response_value):.3f})" if current else ""
            cells.append(f"{a:.4f}{c}")
        print(f"{name + ' ' + run.config['label']:34}" + "".join(f"{s:>16}" for s in cells)
              + f"{run.seconds_per_traversal:>18.3f}")


def print_head_to_head(names, field, nash):
    """Strategies ranked by their mean head-to-head result against the others, with each one's NashConv.

    Two columns rescale to net points per 100 games, a win counting +1, a loss -1 and a draw 0: the strategy's own
    result against the field, and a best responder's result against the strategy over 100 games, 50 in each seat.
    The second is 50 x NashConv, because NashConv adds the best responder's gains in the two seats."""
    by_nash = {n: r for r, n in enumerate(sorted(names, key=lambda n: nash[n]), 1)}
    print(f"{'':16}{'against the field,':>20}{'':10}{'best responder,':>18}")
    print(f"{'rank':>4}  {'strategy':10}{'per 100 games':>20}{'NashConv':>10}{'per 100 games':>18}{'rank by NashConv':>18}")
    for r, n in enumerate(sorted(names, key=lambda n: -field[n]), 1):
        print(f"{r:>4}  {n:10}{100 * field[n]:>+20.2f}{nash[n]:>10.4f}{50 * nash[n]:>+18.2f}{by_nash[n]:>18}")


def plot_runs(runs, game, best_response_value, title):
    """NashConv of the average (solid) and current (dashed) strategy at each budget, one color per run."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for (name, run), color in zip(runs.items(), plt.rcParams["axes.prop_cycle"].by_key()["color"]):
        ts = sorted(run.average)
        ax.plot(ts, [nash_conv(game, run.average[t], best_response_value) for t in ts], "-o", color=color,
                label=f"{name} average")
        ax.plot(ts, [nash_conv(game, run.current[t], best_response_value) for t in ts], "--", color=color,
                label=f"{name} current")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("traversals")
    ax.set_ylabel("NashConv (lower is better)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    plt.show()


# ── microscope ─────────────────────────────────────────────────────────────────────────────────────────────────
# A look at what your functions do on one fixed specimen: Kuhn poker, player 0's six rows. Python runs your
# functions once on every setting the page offers, and the page only shows those results. Flags test properties
# any correct output has (rows sum to 1, children carry their parent's reach, ...), never a stored answer.

MICRO_TOL = 1e-9
MICRO_GRID = [round(-3 + 0.5 * i, 1) for i in range(13)]
MICRO_PLAYER0 = {   # behavioral strategies for player 0: rows J, Q, K, then J, Q, K after check and bet
    "Mixed": [[.7, .3], [.6, .4], [.2, .8], [.9, .1], [.75, .25], [.1, .9]],
    "Cautious": [[.9, .1], [.8, .2], [.4, .6], [.95, .05], [.5, .5], [0, 1]],
    "Bluffing": [[.5, .5], [.9, .1], [.2, .8], [.8, .2], [.3, .7], [.1, .9]],
    "Even": [[.5, .5]] * 6,
}
MICRO_BETS = (0.2, 0.5, 0.9)   # Reach tab: how often the opponent bets after player 0 checks
# Reach tab transfer: someone else's sequence form for another strategy. Row 3 sums to 0.5 and matches row 0's
# check, a decoy; row 5 is the first row that breaks the rule.
MICRO_TRANSFER = [[.5, .5], [.8, .2], [.6, .4], [.3, .2], [.4, .4], [.35, .15]]
MICRO_PLAYER1 = {   # player 1: rows J, Q, K after a check (check or bet), then after a bet (fold or call)
    "Even": [[.5, .5]] * 6,
    "Calls everything": [[1, 0]] * 3 + [[0, 1]] * 3,
    "Aggressive": [[0, 1]] * 3 + [[1, 0], [0, 1], [0, 1]],
}


def _micro_try(f, *args):
    try:
        return np.asarray(f(*args), dtype=float), None
    except NotImplementedError:
        return None, "not written yet"
    except Exception as e:                                    # show the error instead of breaking the cell
        return None, f"{type(e).__name__}: {e}"


def _micro_plans(game):
    """Every pure plan for player 0, as (choice per row, sequence form)."""
    plans = []
    for bits in range(2 ** game.rows(0)):
        y = np.zeros((game.rows(0), 2))
        y[np.arange(game.rows(0)), [(bits >> r) & 1 for r in range(game.rows(0))]] = 1
        plans.append(y)
    return plans


def _micro_sf_flags(sf, par, act, legal, keys):
    """Properties every sequence form has, one list of messages per row. A later row's entries add up to its parent
    row's entry for the action that leads to it: the player's own weight on that path, not the chance of reaching
    the row, which also depends on chance and the opponent."""
    words = ("check", "bet")
    rows = []
    for i in range(len(sf)):
        r, f = sf[i], []
        if not np.isfinite(r).all():
            rows.append(["has an entry that is not a number"])
            continue
        if (r < -MICRO_TOL).any():
            f.append("has a negative entry")
        if (np.abs(r[~legal[i]]) > MICRO_TOL).any():
            f.append("puts weight on an illegal action")
        total = r[legal[i]].sum()
        if par[i] < 0:
            if abs(total - 1) > 1e-6:
                f.append(f"is a first decision, and its entries add to {total:.4g}, not 1")
        else:
            want = sf[par[i], act[i]]
            if np.isfinite(want) and abs(total - want) > 1e-6:
                f.append(f"adds to {total:.4g}, but row {par[i]} ({keys[par[i]]}) gives {want:.4g} to the "
                         f"{words[act[i]]} that leads here")
        rows.append(f)
    return rows


def _micro_data(game, regret_matching, sequence_form, counterfactual_values, best_response_value):
    par, act, legal = game.parent[0], game.parent_action[0], game.legal[0]
    data = dict(keys=game.keys[0], parent=par.tolist(), actions=["check", "bet", "fold", "call"], tabs={})
    if regret_matching is not None:
        R = np.array([[a, b, 2.0] for a in MICRO_GRID for b in MICRO_GRID])
        L = np.tile([True, True, False], (len(R), 1))
        out, err = _micro_try(regret_matching, R, L)
        tab = dict(grid=MICRO_GRID, error=err)
        if err is None and out.shape != R.shape:
            tab["error"] = f"returned shape {out.shape}, expected {R.shape}"
        elif err is None:
            flags = []
            for k, row in enumerate(out):
                f = []
                if not np.isfinite(row).all():
                    f.append("values that are not numbers")
                else:
                    if abs(row.sum() - 1) > 1e-6:
                        f.append(f"the row sums to {row.sum():.3g}, not 1")
                    if (row < -MICRO_TOL).any():
                        f.append("a negative probability")
                    if abs(row[2]) > MICRO_TOL:
                        f.append("probability on the illegal action")
                flags.append(f)
            tab.update(out=np.nan_to_num(out).round(4).tolist(), flags=flags)
        data["tabs"]["rm"] = tab
    if sequence_form is not None:
        tab = dict(presets={}, error=None, bets=list(MICRO_BETS))
        for name, x in MICRO_PLAYER0.items():
            x = np.array(x, float)
            given = x.copy()
            sf, err = _micro_try(sequence_form, given, par.copy(), act.copy())
            if err is None and sf.shape != x.shape:
                err = f"returned shape {sf.shape}, expected {x.shape}"
            if err:
                tab["error"] = err
                break
            flags = {i: "; ".join(f) for i, f in enumerate(_micro_sf_flags(sf, par, act, legal, game.keys[0])) if f}
            tab["presets"][name] = dict(x=x.tolist(), sf=np.nan_to_num(sf).round(4).tolist(), flags=flags,
                                        mutated=not np.array_equal(given, x))
        flags = _micro_sf_flags(np.array(MICRO_TRANSFER), par, act, legal, game.keys[0])
        bad = next(i for i, f in enumerate(flags) if f)
        tab["transfer"] = dict(out=MICRO_TRANSFER, row=bad, want=MICRO_TRANSFER[par[bad]][act[bad]],
                               reveal=(f"Row {bad} ({game.keys[0][bad]}) {flags[bad][0]}. Its entries should add to "
                                       f"{MICRO_TRANSFER[par[bad]][act[bad]]:g}. Row 3 also adds to 0.5, and that "
                                       f"matches row 0's weight on check, so row 3 is fine."))
        data["tabs"]["sf"] = tab
    if counterfactual_values is not None or best_response_value is not None:
        plans = _micro_plans(game)
        x0s = {k: np.array(v, float) for k, v in MICRO_PLAYER0.items()}
    if counterfactual_values is not None:
        tab = dict(presets={}, error=None)
        for n0, x0 in x0s.items():
            for n1, x1 in MICRO_PLAYER1.items():
                g0, _, ev0 = game.gradient(x0, np.array(x1, float))
                cfv, err = _micro_try(counterfactual_values, g0, x0, par, act)
                if err is None and cfv.shape != x0.shape:
                    err = f"returned shape {cfv.shape}, expected {x0.shape}"
                if err:
                    tab["error"] = err
                    break
                flags = {}
                leaves = [i for i in range(len(x0)) if i not in par]
                for i in leaves:
                    if not np.allclose(cfv[i], g0[i], atol=1e-9):
                        flags[i] = "nothing follows this row, so its values should be its gradient entries"
                top = float(sum(x0[i] @ cfv[i] for i in range(len(x0)) if par[i] < 0))
                tab["presets"][f"{n0}|{n1}"] = dict(cfv=np.nan_to_num(cfv).round(4).tolist(), flags=flags,
                                                    top=round(top, 4), ev=round(ev0, 4),
                                                    top_ok=bool(abs(top - ev0) < 1e-6))
            if tab["error"]:
                break
        data["tabs"]["cfv"] = tab
    if best_response_value is not None:
        tab = dict(presets={}, error=None)
        for n1, x1 in MICRO_PLAYER1.items():
            g0, _, _ = game.gradient(x0s["Even"], np.array(x1, float))
            try:
                v = float(best_response_value(g0, par, act, legal))
                err = None if np.isfinite(v) else "returned a value that is not a number"
            except NotImplementedError:
                v, err = None, "not written yet"
            except Exception as e:
                v, err = None, f"{type(e).__name__}: {e}"
            if err:
                tab["error"] = err
                break
            pays = [float((_reach(y, par, act) * g0).sum()) for y in plans]
            above = [k for k, p in enumerate(pays) if p > v + 1e-9]
            tab["presets"][n1] = dict(g=g0.round(6).tolist(), value=round(v, 4), above=len(above),
                                      example=above[0] if above else None,
                                      unreached=bool(all(p < v - 1e-9 for p in pays)),
                                      mixed={k: round(float((_reach(x, par, act) * g0).sum()), 4)
                                             for k, x in x0s.items()})
        data["tabs"]["br"] = tab
    return data


def microscope(game, regret_matching=None, sequence_form=None, counterfactual_values=None,
               best_response_value=None, text=False, opponent=0.5, reveal=False):
    """Show what your functions do on Kuhn poker, player 0's six rows. Pass the functions you have written.
    text=True prints the same information instead of drawing it; there, opponent (0.2, 0.5 or 0.9) is how often
    the opponent bets after a check in the Reach inspection, and reveal=True adds the Reach transfer's answer."""
    if opponent not in MICRO_BETS:
        raise ValueError(f"Choose opponent from {MICRO_BETS}.")
    if not isinstance(game, Kuhn):
        raise ValueError("The microscope looks at Kuhn poker: pass kuhn = H.Kuhn().")
    data = _micro_data(game, regret_matching, sequence_form, counterfactual_values, best_response_value)
    try:
        from IPython.display import HTML, display
    except ImportError:                                       # plain Python: nothing can draw the page
        text = True
    if text:
        print(_micro_text(data, opponent, reveal))
        return
    uid = "m" + format(abs(hash((time.time(), id(data)))) % 10 ** 9, "x")
    display(HTML(_MICRO_PAGE.replace("@UID@", uid).replace("@DATA@", json.dumps(data))))


def _micro_text(d, opponent=0.5, reveal=False):
    out, keys, A = [], d["keys"], d["actions"]
    act = lambda i: A[2:] if d["parent"][i] >= 0 else A[:2]
    t = d["tabs"]
    if "rm" in t:
        rm = t["rm"]
        out.append("LOCAL DECISIONS: your regret_matching on one decision point, two legal actions and an illegal "
                   "third with regret 2, at 169 regret settings.")
        if rm["error"]:
            out.append("  " + rm["error"])
        else:
            bad = [(k, f) for k, f in enumerate(rm["flags"]) if f]
            out.append(f"  {len(bad)} of {len(rm['flags'])} settings flagged.")
            for k, f in bad[:3]:
                a, b = rm["grid"][k // 13], rm["grid"][k % 13]
                out.append(f"  regrets ({a}, {b}, 2) gave {rm['out'][k]}: " + "; ".join(f))
            for a, b in ((2.0, 1.0), (-1.0, 2.0), (-1.0, -2.0)):
                k = rm["grid"].index(a) * 13 + rm["grid"].index(b)
                out.append(f"  regrets ({a}, {b}, 2) -> {rm['out'][k]}")
    if "sf" in t:
        out.append("REACH: your sequence_form on four strategies for player 0.")
        sf = t["sf"]
        if sf["error"]:
            out.append("  " + sf["error"])
        for name, p in sf["presets"].items():
            fl = {int(k): v for k, v in p["flags"].items()}
            out.append(f"  {name}:" + ("   NOTE: your function changed the strategy it was given" if p["mutated"] else ""))
            for i, k in enumerate(keys):
                a = act(i)
                out.append(f"    row {i} {k:15} plays {a[0]} {p['x'][i][0]:.2f}, {a[1]} {p['x'][i][1]:.2f};"
                           f" sequence form {p['sf'][i][0]:.4f}, {p['sf'][i][1]:.4f}"
                           + (f"   FLAG: row {i} {fl[i]}" if i in fl else ""))
        if not sf["error"]:
            p, r, b = sf["presets"]["Mixed"], 4, opponent
            pr = d["parent"][r]
            out.append(f"  Inspect row {r} ({keys[r]}), strategy Mixed: the player holds Q, checked at row {pr}, "
                       f"and faced a bet.")
            out.append("  Predict: if the opponent bets more often after a check, which of these change?")
            out.append(f"    (a) the probability of call at row {r}   (b) your sequence-form value for call at row {r}"
                       f"   (c) the chance that a player holding Q reaches this decision")
            others = " and ".join(f"opponent={v:g}" for v in sf["bets"] if v != b)
            out.append(f"  Write your prediction down, then rerun this cell with {others} and compare.")
            out.append(f"  With the opponent betting {b:g} after a check:")
            out.append(f"    probability of call at row {r} (the strategy): {p['x'][r][1]:.4g}")
            out.append(f"    your sequence-form value for call at row {r}: {p['sf'][r][1]:.4g}")
            out.append(f"    chance of reaching this decision holding Q: {p['x'][pr][0]:.4g} x {b:g} = "
                       f"{p['x'][pr][0] * b:.4g}")
            out.append("  Transfer: someone else's sequence form for another strategy.")
            for i, row in enumerate(sf["transfer"]["out"]):
                link = "first decision" if d["parent"][i] < 0 else f"follows row {d['parent'][i]}, check"
                out.append(f"    row {i} {keys[i]:15} {row[0]:<5g} {row[1]:<5g} {link}")
            out.append("  Which row first breaks the rule, and what should its entries add to? Write your answer, "
                       "then rerun with reveal=True.")
            if reveal:
                out.append("  Answer: " + sf["transfer"]["reveal"])
    if "cfv" in t:
        out.append("VALUES: your counterfactual_values for player 0 against three opponents.")
        cf = t["cfv"]
        if cf["error"]:
            out.append("  " + cf["error"])
        for name, p in cf["presets"].items():
            n0, n1 = name.split("|")
            fl = {int(k): v for k, v in p["flags"].items()}
            out.append(f"  {n0} against {n1}: first decisions add to {p['top']:.4f}; the game's expected payoff is "
                       f"{p['ev']:.4f}" + ("" if p["top_ok"] else "   FLAG: these should agree"))
            for i, v in fl.items():
                out.append(f"    row {i} {keys[i]}: FLAG: {v}")
    if "br" in t:
        out.append("BEST RESPONSE: your best_response_value for player 0 against three opponents, beside all 64 "
                   "pure plans.")
        br = t["br"]
        if br["error"]:
            out.append("  " + br["error"])
        for name, p in br["presets"].items():
            line = f"  against {name}: your value {p['value']:.4f}"
            if p["above"]:
                line += f"   FLAG: {p['above']} pure plans earn more"
            if p["unreached"]:
                line += "   FLAG: no pure plan earns this much"
            out.append(line)
    return "\n".join(out)


_MICRO_PAGE = r"""
<div id="@UID@" class="mscope">
<style>
#@UID@{font:15px/1.5 system-ui,sans-serif;color:#182632;max-width:56rem}
#@UID@ button{font:inherit;min-height:40px;padding:.25rem .8rem;border-radius:.4rem;border:1px solid #A31F34;background:#fff;color:#A31F34;cursor:pointer;margin:.15rem}
#@UID@ button[aria-pressed=true],#@UID@ button[aria-selected=true]{background:#A31F34;color:#fff}
#@UID@ :focus-visible{outline:3px solid #1d5fb4;outline-offset:2px}
#@UID@ .tree{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.6rem;margin:.6rem 0}
#@UID@ .card{border:2px solid #c5d0d6;border-radius:.5rem;padding:.4rem .6rem;margin-bottom:.4rem}
#@UID@ .card.flag{border-color:#a31f34;background:#fbf0f2}
#@UID@ .card.changed{box-shadow:0 0 0 3px #1d5fb4}
#@UID@ .card h4{margin:0 0 .2rem;font-size:.95rem}
#@UID@ .bar{height:10px;background:#6d3fc7;border-radius:3px}
#@UID@ .lab{display:flex;justify-content:space-between;font-size:.9rem}
#@UID@ .child{margin-left:1rem;border-left:3px solid #c5d0d6;padding-left:.5rem}
#@UID@ .note{color:#3d4f5c;font-size:.92rem;max-width:70ch}
#@UID@ .fl{color:#a31f34;font-weight:600}
#@UID@ .ok{color:#1f6f43;font-weight:600}
#@UID@ input[type=range]{width:min(16rem,100%)}
@media (max-width:600px){#@UID@ .tree{grid-template-columns:1fr}}
</style>
<div role="tablist" aria-label="Microscope views" class="tabs"></div>
<div class="panel" role="tabpanel"></div>
<div class="sr" role="status" aria-live="polite" style="position:absolute;left:-9999px"></div>
<script>
(() => {
const D = @DATA@, root = document.getElementById("@UID@");
const tabs = root.querySelector(".tabs"), panel = root.querySelector(".panel"), status = root.querySelector("[role=status]");
const f = v => (Math.abs(v) < 5e-5 ? 0 : v).toFixed(3);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const acts = i => D.parent[i] >= 0 ? D.actions.slice(2) : D.actions.slice(0, 2);
const NAMES = {rm: "Local decisions", sf: "Reach", cfv: "Values", br: "Best response"};
const state = {rm: {a: 8, b: 6}, sf: {p: "Mixed", view: "sf", row: 4, pred: [false, false, false], locked: false, b: 0.5,
  explored: new Set([0.5]), trRow: "", trSum: "", trDone: false}, cfv: {p0: "Mixed", p1: "Even", prev: null}, br: {p1: "Even", plan: [0,0,0,0,0,0]}};
let cur = null;
const slug = s => String(s).toLowerCase().replace(/[^a-z0-9]+/g, "-");
function btn(label, pressed, on, id) { const b = document.createElement("button"); b.type = "button"; b.textContent = label;
  if (pressed !== null) b.setAttribute("aria-pressed", pressed); b.onclick = on; if (id) b.id = "@UID@-" + slug(id); return b; }
function group(label, names, val, on) { const d = document.createElement("div"); d.setAttribute("role", "group");
  d.setAttribute("aria-label", label); d.append(label + ": ");
  for (const n of names) d.append(btn(String(n), n === val, () => on(n), cur + "-" + label + "-" + n)); return d; }
function tree(cardFor) {   // three columns J, Q, K: the first decision, with the row after check and bet below it
  const t = document.createElement("div"); t.className = "tree";
  for (const r of [0, 1, 2]) { const col = document.createElement("div"); col.append(cardFor(r));
    const kids = D.parent.map((p, i) => [p, i]).filter(([p]) => p === r).map(([, i]) => i);
    for (const k of kids) { const c = cardFor(k); c.classList.add("child"); col.append(c); }
    t.append(col); }
  return t;
}
function card(i, body, flag) { const c = document.createElement("div"); c.className = "card" + (flag ? " flag" : "");
  c.innerHTML = `<h4>Row ${i}: ${esc(D.keys[i])}</h4>` + body + (flag ? `<p class="fl">Flag: ${esc(flag)}</p>` : ""); return c; }
function bars(i, vals, note) { return acts(i).map((a, k) => `<div class="lab"><span>${a}</span><span>${f(vals[k])}</span></div>` +
  `<div class="bar" style="width:${Math.max(0, Math.min(1, vals[k])) * 100}%" aria-hidden="true"></div>`).join("") + (note || ""); }
function errorBox(t) { const p = document.createElement("p"); p.className = "fl"; p.textContent = "Your function: " + t; return p; }
const VIEWS = {
  rm() { const T = D.tabs.rm, S = state.rm, out = document.createElement("div");
    out.innerHTML = `<p class="note">One decision point with two legal actions and a third, illegal action whose regret is 2. Set the two legal regrets and watch where your <code>regret_matching</code> puts the probability.</p>`;
    if (T.error) { out.append(errorBox(T.error)); return out; }
    for (const [key, lab] of [["a", "Regret for check"], ["b", "Regret for bet"]]) { const l = document.createElement("label"); l.style.display = "block";
      const r = document.createElement("input"); r.type = "range"; r.min = 0; r.max = 12; r.value = S[key];
      r.oninput = () => { S[key] = +r.value; draw(); }; r.id = "@UID@-" + key;
      l.append(`${lab}: ${T.grid[S[key]]} `, r); out.append(l); }
    const k = S.a * 13 + S.b, row = T.out[k], fl = T.flags[k];
    const c = document.createElement("div"); c.className = "card" + (fl.length ? " flag" : "");
    c.innerHTML = ["check", "bet", "illegal"].map((a, j) => `<div class="lab"><span>${a}</span><span>${f(row[j])}</span></div><div class="bar" style="width:${Math.max(0, Math.min(1, row[j])) * 100}%;${j === 2 ? "background:#8a8a8a" : ""}" aria-hidden="true"></div>`).join("") +
      (fl.length ? `<p class="fl">Flag: ${esc(fl.join("; "))}</p>` : `<p class="ok">No flag at this setting.</p>`);
    out.append(c);
    const bad = T.flags.map((x, j) => x.length ? j : -1).filter(j => j >= 0);
    const p = document.createElement("p"); p.textContent = `${bad.length} of ${T.flags.length} regret settings are flagged.`; out.append(p);
    if (bad.length) out.append(btn("Show a flagged setting", null, () => { const j = bad.find(j => j > k) ?? bad[0]; S.a = Math.floor(j / 13); S.b = j % 13; draw(); }, "rm-show-flagged"));
    status.textContent = `Regrets ${T.grid[S.a]}, ${T.grid[S.b]}: check ${f(row[0])}, bet ${f(row[1])}, illegal ${f(row[2])}.` + (fl.length ? " Flagged." : "");
    return out; },
  sf() { const T = D.tabs.sf, S = state.sf, out = document.createElement("div");
    out.innerHTML = `<p class="note">The same strategy two ways: how player 0 plays at each row, and your <code>sequence_form</code>, player 0's own weight on the whole path of its actions. A later row's entries add up to its parent's weight on the check that leads to it.</p>`;
    if (T.error) { out.append(errorBox(T.error)); return out; }
    out.append(group("Strategy", Object.keys(T.presets), S.p, n => { S.p = n; draw(); }));
    out.append(group("Show", ["at each row", "your sequence form"], S.view === "x" ? "at each row" : "your sequence form", n => { S.view = n === "at each row" ? "x" : "sf"; draw(); }));
    const P = T.presets[S.p];
    if (P.mutated) out.append(errorBox("changed the strategy it was given. The page shows a fresh copy of the strategy."));
    out.append(tree(i => card(i, bars(i, P[S.view][i], S.view === "sf" ? `<p class="note">Entries add to ${f(P.sf[i][0] + P.sf[i][1])}.</p>` : ""), P.flags[i] ? `row ${i} ${P.flags[i]}` : null)));
    // one decision, inspected: the player's own weight on a path against the chance of reaching it
    const r = S.row, pr = D.parent[r], card0 = D.keys[r][0], x = P.x, b = S.b;
    const h = document.createElement("h4"); h.textContent = `Inspect one decision: row ${r} (${D.keys[r]})`; out.append(h);
    out.append(group("Row", [3, 4, 5], r, n => { S.row = n; draw(); }));
    const desc = `Deal ${card0}. Player 0 checks with probability ${f(x[pr][0])} at row ${pr}. The opponent bets with probability ${b}. At row ${r} player 0 folds with probability ${f(x[r][0])} and calls with probability ${f(x[r][1])}. Solid boxes are player 0's decisions; dashed ones are not.`;
    const nodes = [[58, "deal " + card0, 0], [218, "row " + pr, 1], [378, "opponent", 0], [538, "row " + r, 1]];
    const edges = [null, "", "check " + f(x[pr][0]), "bet " + b];
    let svg = "";
    nodes.forEach(([cx, lab, mine], i) => {
      svg += mine ? `<rect x="${cx - 48}" y="30" width="96" height="44" rx="8" fill="#fff" stroke="#182632" stroke-width="2.5"/>`
                  : `<ellipse cx="${cx}" cy="52" rx="50" ry="22" fill="#fff" stroke="#3d4f5c" stroke-width="2" stroke-dasharray="5 4"/>`;
      svg += `<text x="${cx}" y="57" text-anchor="middle" font-size="15">${esc(lab)}</text>`;
      if (i) { const x0 = nodes[i - 1][0] + 50, x1 = cx - 50;
        svg += `<line x1="${x0}" y1="52" x2="${x1 - 4}" y2="52" stroke="#182632" stroke-width="2.5"${i === 3 ? ' stroke-dasharray="6 4"' : ""}/>` +
               `<polygon points="${x1},52 ${x1 - 9},47 ${x1 - 9},57" fill="#182632"/>` +
               `<text x="${(x0 + x1) / 2}" y="22" text-anchor="middle" font-size="14" font-weight="600">${esc(edges[i])}</text>`; } });
    svg += `<text x="538" y="100" text-anchor="middle" font-size="14">fold ${f(x[r][0])}, call ${f(x[r][1])}</text>`;
    const fig = document.createElement("div");
    fig.innerHTML = `<svg viewBox="0 0 640 112" role="img" aria-label="Path to row ${r}" aria-describedby="@UID@-path-desc" style="width:100%;max-width:42rem;height:auto;display:block">${svg}</svg><p class="note" id="@UID@-path-desc">${esc(desc)}</p>`;
    out.append(fig);
    const fs = document.createElement("fieldset");
    fs.innerHTML = `<legend>Predict: if the opponent bets more often after a check, which of these change? Choose all that apply.</legend>`;
    [`the probability of call at row ${r}`, `your sequence-form value for call at row ${r}`, `the chance that a player holding ${card0} reaches row ${r}`].forEach((lab, k) => {
      const l = document.createElement("label"); l.style.display = "block"; const c = document.createElement("input");
      c.type = "checkbox"; c.id = "@UID@-pred-" + k; c.checked = S.pred[k]; c.disabled = S.locked;
      c.onchange = () => { S.pred[k] = c.checked; draw(); }; l.append(c, " " + lab); fs.append(l); });
    const lock = btn(S.locked ? "Prediction locked" : "Lock in my prediction", null, () => { S.locked = true; draw(); document.getElementById("@UID@-" + slug(`sf-How often the opponent bets after a check-${S.b}`)).focus();
      status.textContent = "Prediction locked. Change how often the opponent bets and compare."; }, "sf-lock");
    lock.disabled = S.locked || !S.pred.some(Boolean); fs.append(lock); out.append(fs);
    if (S.locked) {
      out.append(group("How often the opponent bets after a check", T.bets, b, n => { S.b = n; S.explored.add(n); draw(); }));
      const tb = document.createElement("table"); tb.style.borderCollapse = "collapse";
      const cell = 'style="border:1px solid #c5d0d6;padding:.25rem .6rem;text-align:right"', th = 'scope="row" style="border:1px solid #c5d0d6;padding:.25rem .6rem;text-align:left"';
      tb.innerHTML = `<caption style="text-align:left;font-weight:600">Row ${r}, call</caption><tbody>` +
        `<tr><th ${th}>Probability of call (the strategy)</th><td ${cell} id="@UID@-local">${f(x[r][1])}</td></tr>` +
        `<tr><th ${th}>Your sequence-form value for call</th><td ${cell} id="@UID@-mine">${f(P.sf[r][1])}</td></tr>` +
        `<tr><th ${th}>Chance that a player holding ${card0} reaches row ${r}</th><td ${cell} id="@UID@-reach">${f(x[pr][0])} × ${b} = ${f(x[pr][0] * b)}</td></tr></tbody>`;
      out.append(tb);
      if (S.explored.size >= 2) { const q = document.createElement("p"); q.className = "note";
        q.textContent = "You have compared two settings. Which line of the table moved, and which input to your function would have to change to move the others?"; out.append(q); }
      status.textContent = `Opponent bets ${b}: call ${f(x[r][1])}, your value ${f(P.sf[r][1])}, chance of reaching ${f(x[pr][0] * b)}.`;
    }
    // transfer: someone else's output, with a decoy row
    const TR = T.transfer, h2 = document.createElement("h4"); h2.textContent = "Transfer: someone else's output"; out.append(h2);
    const tt = document.createElement("div"); tt.style.overflowX = "auto";
    const td = 'style="border:1px solid #c5d0d6;padding:.25rem .6rem;text-align:right"';
    tt.innerHTML = `<table style="border-collapse:collapse"><caption style="text-align:left;font-weight:600">A sequence form for a different strategy</caption><thead><tr><th scope="col" ${td}>Row</th><th scope="col" ${td}>Action 0</th><th scope="col" ${td}>Action 1</th><th scope="col" ${td}>Follows</th></tr></thead><tbody>` +
      TR.out.map((row, i) => `<tr><th scope="row" ${td}>${i} (${esc(D.keys[i])})</th><td ${td}>${row[0]}</td><td ${td}>${row[1]}</td><td ${td}>${D.parent[i] < 0 ? "first decision" : "row " + D.parent[i] + ", check"}</td></tr>`).join("") + `</tbody></table>`;
    out.append(tt);
    const ask = document.createElement("p");
    const sel = document.createElement("select"); sel.id = "@UID@-tr-row"; sel.disabled = S.trDone;
    sel.innerHTML = `<option value=""${S.trRow === "" ? " selected" : ""}>Choose a row</option>` +
      D.keys.map((_, i) => `<option value="${i}"${String(i) === S.trRow ? " selected" : ""}>row ${i}</option>`).join("");
    const ready = () => S.trRow !== "" && S.trSum.trim() !== "" && Number.isFinite(Number(S.trSum));
    sel.onchange = () => { S.trRow = sel.value; go.disabled = S.trDone || !ready(); };
    const inp = document.createElement("input"); inp.id = "@UID@-tr-sum"; inp.inputMode = "decimal"; inp.size = 6; inp.value = S.trSum; inp.disabled = S.trDone;
    inp.oninput = () => { S.trSum = inp.value; go.disabled = S.trDone || !ready(); };
    const l1 = document.createElement("label"); l1.append("Which row first breaks the rule? ", sel);
    const l2 = document.createElement("label"); l2.append(" What should its entries add to? ", inp);
    const go = btn("Check", null, () => { S.trDone = true; draw(); document.getElementById("@UID@-tr-out").focus(); status.textContent = document.getElementById("@UID@-tr-out").textContent; }, "sf-tr-go"); go.disabled = S.trDone || !ready();
    ask.append(l1, l2, " ", go); out.append(ask);
    if (S.trDone) { const a = document.createElement("p"); a.id = "@UID@-tr-out"; a.tabIndex = -1;
      // feedback on the learner's own row first: each row is judged only against its own parent's entry
      const k = +S.trRow, said = Number(S.trSum), row = TR.out[k], tot = row[0] + row[1], pk = D.parent[k];
      const own = pk < 0 ? 1 : TR.out[pk][0], fine = Math.abs(tot - own) < 1e-9;
      let msg;
      if (k === TR.row) msg = `Yes, row ${k} is the first row that breaks the rule. ` + (Math.abs(said - TR.want) < 1e-9
        ? `Its entries should add to ${TR.want}, as you said.` : `Its entries should add to ${TR.want}, not ${S.trSum}: that is row ${pk}'s weight on check.`);
      else if (fine) msg = `Row ${k} satisfies its own rule: its entries add to ${+tot.toFixed(4)}, ` +
        (pk < 0 ? "and a first decision must add to 1." : `which is row ${pk}'s weight on check, the action that leads to it.`) +
        ` Look for a row whose total differs from its own parent's entry. Row ${TR.row} adds to ${+(TR.out[TR.row][0] + TR.out[TR.row][1]).toFixed(4)}, but row ${D.parent[TR.row]} gives ${TR.want} to check.`;
      else msg = `Row ${k} does break the rule, but an earlier row breaks it first. ` + TR.reveal;
      a.textContent = msg; out.append(a); }
    return out; },
  cfv() { const T = D.tabs.cfv, S = state.cfv, out = document.createElement("div");
    out.innerHTML = `<p class="note">Your <code>counterfactual_values</code> for player 0: the value of each action, counting everything player 0 does later, with the opponent's and chance's probabilities already in the gradient. Change the opponent and see which rows' values move.</p>`;
    if (T.error) { out.append(errorBox(T.error)); return out; }
    out.append(group("Player 0", [...new Set(Object.keys(T.presets).map(k => k.split("|")[0]))], S.p0, n => { S.prev = null; S.p0 = n; draw(); }));
    out.append(group("Opponent", ["Even", "Calls everything", "Aggressive"], S.p1, n => { S.prev = S.p0 + "|" + S.p1; S.p1 = n; draw(); }));
    const P = T.presets[S.p0 + "|" + S.p1], Q = S.prev ? T.presets[S.prev] : null;
    const x = D.tabs.sf ? D.tabs.sf.presets[S.p0].x : null;
    let moved = 0;
    out.append(tree(i => { const c = card(i, acts(i).map((a, k) => `<div class="lab"><span>${a}</span><span>${f(P.cfv[i][k])}</span></div>`).join(""), P.flags[i]);
      if (Q && Q.cfv[i].some((v, k) => Math.abs(v - P.cfv[i][k]) > 1e-9)) { c.classList.add("changed"); moved++; c.querySelector("h4").append(" (changed)"); } return c; }));
    const p = document.createElement("p");
    p.innerHTML = `Your first decisions' values, weighted by how player 0 plays them, add to <b>${f(P.top)}</b>. Player 0's expected payoff in this game is <b>${f(P.ev)}</b>. ` + (P.top_ok ? `<span class="ok">They agree.</span>` : `<span class="fl">Flag: they should agree.</span>`);
    out.append(p);
    status.textContent = (Q ? `${moved} rows changed. ` : "") + `Top ${f(P.top)}, expected payoff ${f(P.ev)}.` + (P.top_ok ? "" : " Flagged.");
    return out; },
  br() { const T = D.tabs.br, S = state.br, out = document.createElement("div");
    out.innerHTML = `<p class="note">Your <code>best_response_value</code> for player 0 against a fixed opponent. Build a pure plan, one action per row, and compare what it earns with your value. No plan should earn more, and the best plan should reach it.</p>`;
    if (T.error) { out.append(errorBox(T.error)); return out; }
    out.append(group("Opponent", Object.keys(T.presets), S.p1, n => { S.p1 = n; draw(); }));
    const P = T.presets[S.p1];
    let pay = 0;
    for (let i = 0; i < 6; i++) { const r = D.parent[i] < 0 ? 1 : (S.plan[D.parent[i]] === 0 ? 1 : 0); pay += r * P.g[i][S.plan[i]]; }
    out.append(tree(i => { const c = card(i, "", null); const a = acts(i);
      const live = D.parent[i] < 0 || S.plan[D.parent[i]] === 0;
      for (let k = 0; k < 2; k++) c.append(btn(a[k], S.plan[i] === k, () => { S.plan[i] = k; draw(); }, `br-plan-${i}-${k}`));
      if (!live) c.insertAdjacentHTML("beforeend", `<p class="note">Not reached: this plan bets at row ${D.parent[i]}.</p>`); return c; }));
    const p = document.createElement("div");
    p.innerHTML = `<p>This plan earns <b>${f(pay)}</b>. Your best response value: <b>${f(P.value)}</b>.</p>` +
      `<p class="note">For comparison, the mixed strategies earn: ${Object.entries(P.mixed).map(([k, v]) => `${esc(k)} ${f(v)}`).join(", ")}.</p>` +
      (P.above ? `<p class="fl">Flag: ${P.above} of the 64 pure plans earn more than your value.</p>` : "") +
      (P.unreached ? `<p class="fl">Flag: no pure plan earns as much as your value.</p>` : "") +
      (!P.above && !P.unreached ? `<p class="ok">No flag against this opponent.</p>` : "");
    out.append(p);
    if (P.above) out.append(btn("Show a plan that earns more", null, () => { S.plan = [0,1,2,3,4,5].map(r => (P.example >> r) & 1); draw(); }, "br-show-plan"));
    status.textContent = `Plan earns ${f(pay)}, your value ${f(P.value)}.` + (P.above || P.unreached ? " Flagged." : "");
    return out; },
};
function draw() { const a = document.activeElement, id = a && panel.contains(a) && a.id; panel.textContent = ""; panel.append(VIEWS[cur]());
  if (id) { const e = document.getElementById(id); if (e) e.focus(); } }
for (const k of Object.keys(NAMES)) { if (!(k in D.tabs)) continue;
  const b = document.createElement("button"); b.type = "button"; b.setAttribute("role", "tab"); b.textContent = NAMES[k]; b.dataset.k = k;
  b.onclick = () => { cur = k; for (const t of tabs.children) t.setAttribute("aria-selected", t.dataset.k === k); draw(); };
  tabs.append(b); cur = k; }
for (const t of tabs.children) t.setAttribute("aria-selected", t.dataset.k === cur);
draw();
root.dataset.checks = "ok";
})();
</script>
</div>
"""

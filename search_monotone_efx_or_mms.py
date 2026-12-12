#!/usr/bin/env python3
"""
Search with Z3 for a counterexample to EFX-or-MMS for monotone goods.

Default: 3 agents, 8 items, arbitrary monotone normalized set valuations.

A model is a counterexample iff every complete allocation has at least one
agent who is both:
  (i) below her 3-out-of-3 MMS value, and
  (ii) not EFX-satisfied.

Install: pip install z3-solver
Run:     python search_monotone_efx_or_mms_counterexample.py --items 8 --timeout-ms 600000
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import product
from typing import Iterable, List, Sequence, Tuple

import z3


Mask = int
Allocation = Tuple[int, ...]  # item -> owner
Bundles = Tuple[Mask, ...]    # owner -> bitmask of items


def all_allocations(num_agents: int, num_items: int) -> List[Allocation]:
    """All complete allocations, represented by owner assignment for each item."""
    return list(product(range(num_agents), repeat=num_items))


def bundles_from_assignment(assignment: Allocation, num_agents: int) -> Bundles:
    bundles = [0] * num_agents
    for item, owner in enumerate(assignment):
        bundles[owner] |= 1 << item
    return tuple(bundles)


def mask_items(mask: Mask, num_items: int) -> Iterable[int]:
    for item in range(num_items):
        if (mask >> item) & 1:
            yield item


def mask_to_set(mask: Mask, num_items: int) -> str:
    names = [chr(ord("a") + i) for i in range(num_items)]
    return "{" + ",".join(names[i] for i in mask_items(mask, num_items)) + "}"


def z3_min(values: Sequence[z3.ArithRef]) -> z3.ArithRef:
    """Symbolic minimum of a nonempty list."""
    assert values
    out = values[0]
    for x in values[1:]:
        out = z3.If(out <= x, out, x)
    return out


class SearchModel:
    def __init__(
        self,
        num_agents: int = 3,
        num_items: int = 8,
        efx_item_mode: str = "singleton_positive",
        timeout_ms: int = 600_000,
        symmetry_breaking: bool = True,
    ) -> None:
        assert efx_item_mode in {"all", "singleton_positive", "marginal_positive"}
        self.n = num_agents
        self.m = num_items
        self.full = (1 << num_items) - 1
        self.efx_item_mode = efx_item_mode
        self.allocations = all_allocations(num_agents, num_items)
        self.partitions = [bundles_from_assignment(a, num_agents) for a in self.allocations]

        # v[i][S] is agent i's value for subset S.  We normalize v_i(M)=1.
        # This is WLOG for agents with positive total value, since MMS and EFX
        # are invariant under positive scaling of each agent's valuation.
        self.v = [
            [z3.Real(f"v_{i}_{S}") for S in range(1 << num_items)]
            for i in range(num_agents)
        ]
        self.mu = [z3.Real(f"mu_{i}") for i in range(num_agents)]
        self.solver = z3.Solver()
        self.solver.set(timeout=timeout_ms)

        self._add_valuation_constraints()
        self._add_mms_definition_constraints()
        if symmetry_breaking:
            self._add_symmetry_breaking_constraints()
        self._add_counterexample_constraints()

    def _add_valuation_constraints(self) -> None:
        """Normalized monotone nonnegative set valuations."""
        for i in range(self.n):
            self.solver.add(self.v[i][0] == 0)
            self.solver.add(self.v[i][self.full] == 1)
            for S in range(1 << self.m):
                self.solver.add(self.v[i][S] >= 0, self.v[i][S] <= 1)
                for item in range(self.m):
                    if not ((S >> item) & 1):
                        self.solver.add(self.v[i][S] <= self.v[i][S | (1 << item)])

    def _add_mms_definition_constraints(self) -> None:
        """
        Define mu[i] exactly as max over 3-partitions P of min_t v_i(P_t).

        For finite partitions, mu = max_P min(P) is equivalent to:
          (1) for every P, min(P) <= mu;
          (2) for some P, min(P) >= mu.
        """
        for i in range(self.n):
            self.solver.add(self.mu[i] >= 0, self.mu[i] <= 1)

            # (1) every partition has at least one part of value <= mu[i]
            for P in self.partitions:
                self.solver.add(z3.Or([self.v[i][P[t]] <= self.mu[i] for t in range(self.n)]))

            # (2) some partition has all parts of value >= mu[i]
            self.solver.add(
                z3.Or([
                    z3.And([self.v[i][P[t]] >= self.mu[i] for t in range(self.n)])
                    for P in self.partitions
                ])
            )

    def _add_symmetry_breaking_constraints(self) -> None:
        """WLOG symmetry breaking: relabel agents/items if a counterexample exists."""
        # Agent labels are symmetric, so order MMS values nonincreasingly.
        for i in range(self.n - 1):
            self.solver.add(self.mu[i] >= self.mu[i + 1])

        # Item labels are symmetric, so order agent 0's singleton values.
        for item in range(self.m - 1):
            self.solver.add(self.v[0][1 << item] >= self.v[0][1 << (item + 1)])

    def item_counts_for_efx(self, i: int, bundle: Mask, item: int) -> z3.BoolRef:
        """Whether item should be considered in the EFX quantifier."""
        without = bundle & ~(1 << item)
        if self.efx_item_mode == "all":
            return z3.BoolVal(True)
        if self.efx_item_mode == "singleton_positive":
            return self.v[i][1 << item] > 0
        if self.efx_item_mode == "marginal_positive":
            return self.v[i][bundle] > self.v[i][without]
        raise ValueError(self.efx_item_mode)

    def not_efx_expr(self, i: int, bundles: Bundles) -> z3.BoolRef:
        """
        Agent i is not EFX-satisfied in this allocation.

        Goods EFX for i is: for every other agent j and every relevant item g in X_j,
        v_i(X_i) >= v_i(X_j minus {g}).  Its negation is existential.
        """
        own = bundles[i]
        disj = []
        for j in range(self.n):
            if j == i:
                continue
            Bj = bundles[j]
            for item in mask_items(Bj, self.m):
                Bj_minus = Bj & ~(1 << item)
                disj.append(
                    z3.And(
                        self.item_counts_for_efx(i, Bj, item),
                        self.v[i][own] < self.v[i][Bj_minus],
                    )
                )
        return z3.Or(disj) if disj else z3.BoolVal(False)

    def _add_counterexample_constraints(self) -> None:
        """
        Every complete allocation fails EFX-or-MMS for at least one agent.

        Agent i fails in allocation X iff:
          v_i(X_i) < mu_i   and   i is not EFX-satisfied in X.
        """
        for assignment in self.allocations:
            bundles = bundles_from_assignment(assignment, self.n)
            bad_agents = []
            for i in range(self.n):
                below_mms = self.v[i][bundles[i]] < self.mu[i]
                bad_agents.append(z3.And(below_mms, self.not_efx_expr(i, bundles)))
            self.solver.add(z3.Or(bad_agents))

    def check(self) -> z3.CheckSatResult:
        return self.solver.check()

    def model(self) -> z3.ModelRef:
        return self.solver.model()

    def eval_fraction(self, model: z3.ModelRef, expr: z3.ExprRef):
        val = model.eval(expr, model_completion=True)
        if z3.is_rational_value(val):
            return val.as_fraction()
        # Algebraic values are not expected in linear rational arithmetic, but handle anyway.
        return val

    def concrete_values(self, model: z3.ModelRef):
        vals = []
        for i in range(self.n):
            vals.append([self.eval_fraction(model, self.v[i][S]) for S in range(1 << self.m)])
        mus = [self.eval_fraction(model, self.mu[i]) for i in range(self.n)]
        return vals, mus

    def verify_model(self, model: z3.ModelRef, verbose: bool = True) -> bool:
        """Independent finite verification of the returned model."""
        vals, mus = self.concrete_values(model)

        # Check monotonicity and normalization.
        for i in range(self.n):
            assert vals[i][0] == 0
            assert vals[i][self.full] == 1
            for S in range(1 << self.m):
                assert vals[i][S] >= 0
                for item in range(self.m):
                    if not ((S >> item) & 1):
                        assert vals[i][S] <= vals[i][S | (1 << item)]

        # Recompute MMS exactly by enumeration.
        recomputed_mus = []
        for i in range(self.n):
            best = None
            for P in self.partitions:
                part_min = min(vals[i][P[t]] for t in range(self.n))
                best = part_min if best is None or part_min > best else best
            recomputed_mus.append(best)
            assert best == mus[i], (i, best, mus[i])

        def item_counts(i: int, bundle: Mask, item: int) -> bool:
            without = bundle & ~(1 << item)
            if self.efx_item_mode == "all":
                return True
            if self.efx_item_mode == "singleton_positive":
                return vals[i][1 << item] > 0
            if self.efx_item_mode == "marginal_positive":
                return vals[i][bundle] > vals[i][without]
            raise ValueError(self.efx_item_mode)

        def is_efx_satisfied(i: int, bundles: Bundles) -> bool:
            own = bundles[i]
            for j in range(self.n):
                if j == i:
                    continue
                Bj = bundles[j]
                for item in mask_items(Bj, self.m):
                    if item_counts(i, Bj, item):
                        if vals[i][own] < vals[i][Bj & ~(1 << item)]:
                            return False
            return True

        # Check that every allocation has a bad agent.
        for assignment in self.allocations:
            bundles = bundles_from_assignment(assignment, self.n)
            allocation_good = True
            for i in range(self.n):
                mms_satisfied = vals[i][bundles[i]] >= mus[i]
                efx_satisfied = is_efx_satisfied(i, bundles)
                if not (mms_satisfied or efx_satisfied):
                    allocation_good = False
                    break
            assert not allocation_good, (
                "Found an EFX-or-MMS allocation despite SAT model",
                [mask_to_set(b, self.m) for b in bundles],
            )

        if verbose:
            print("Verified counterexample model.")
            print("MMS values:", recomputed_mus)
            print("Singleton values by agent:")
            for i in range(self.n):
                print(f"agent {i}:", [vals[i][1 << item] for item in range(self.m)])
        return True

    def print_model_summary(self, model: z3.ModelRef) -> None:
        vals, mus = self.concrete_values(model)
        print("MMS values:")
        for i, mu in enumerate(mus):
            print(f"  agent {i}: {mu}")
        print("\nAll subset values by agent, indexed by item sets:")
        for i in range(self.n):
            print(f"\nAgent {i}:")
            for S in range(1 << self.m):
                print(f"  {mask_to_set(S, self.m):<24} {vals[i][S]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", type=int, default=3)
    parser.add_argument("--items", type=int, default=8)
    parser.add_argument("--timeout-ms", type=int, default=600_000)
    parser.add_argument(
        "--efx-item-mode",
        choices=["all", "singleton_positive", "marginal_positive"],
        default="singleton_positive",
        help=(
            "Which items are quantified over in EFX. "
            "For additive valuations all three conventions coincide except for zero-valued goods."
        ),
    )
    parser.add_argument("--no-symmetry-breaking", action="store_true")
    parser.add_argument("--print-full-model", action="store_true")
    args = parser.parse_args()

    sm = SearchModel(
        num_agents=args.agents,
        num_items=args.items,
        efx_item_mode=args.efx_item_mode,
        timeout_ms=args.timeout_ms,
        symmetry_breaking=not args.no_symmetry_breaking,
    )
    print(
        f"Built Z3 model for {args.agents} agents, {args.items} items, "
        f"EFX mode={args.efx_item_mode}."
    )
    result = sm.check()
    print("Z3 result:", result)

    if result == z3.sat:
        model = sm.model()
        sm.verify_model(model, verbose=True)
        if args.print_full_model:
            sm.print_model_summary(model)
    elif result == z3.unsat:
        print("No normalized monotone counterexample exists for these parameters/conventions.")
    else:
        print("Z3 returned unknown, usually due to timeout. Try a larger timeout or different mode.")
        print("Reason:", sm.solver.reason_unknown())


if __name__ == "__main__":
    main()

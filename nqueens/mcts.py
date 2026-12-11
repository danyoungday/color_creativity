"""The search tree of discovered boards and the policy that picks the next example.

Nodes are the distinct well-formed boards found so far, solutions and boards with conflicts alike; the root stands
for the prompt with no example. Each model call expands one node (its board is the example; the root sends none).
A well-formed reply becomes a child: a new node the first time that board is seen, otherwise one more edge to the
existing node. A malformed reply is counted on the parent but never becomes a node.

A selection policy has `select(tree, rng) -> Node` and `update(tree, parent, child, is_new)` (child None for a
malformed reply). `uniform` is the only policy so far: it picks uniformly from {root} ∪ nodes, so the share of root
calls shrinks as the tree grows. UCT-style policies would keep their statistics in `update`.
"""
from collections import Counter
from dataclasses import dataclass, field

from .queens import SOLUTION, classify


@dataclass(eq=False)
class Node:
    board: tuple | None                  # None = root
    status: str = "root"                 # root | solution | board
    n_conflicts: int = -1
    first_step: int = -1                 # call that first produced this board
    first_parent: "Node | None" = None   # the node expanded in that call
    depth: int = 0                       # root 0; first_parent.depth + 1
    n_proposed: int = 0                  # times the model replied with this board
    n_expanded: int = 0                  # times this node was the example
    n_malformed: int = 0                 # malformed replies when it was the example
    children: Counter = field(default_factory=Counter)  # board -> times proposed from this node

    @property
    def is_root(self) -> bool:
        return self.board is None


class Tree:
    def __init__(self, n: int):
        self.n = n
        self.root = Node(None)
        self.nodes: dict[tuple, Node] = {}
        self.order: list[Node] = []      # discovery order (index access for selection)
        self.n_solutions = 0

    def __len__(self) -> int:
        return len(self.order)

    def expand(self, parent: Node, board, step: int) -> tuple[Node | None, bool]:
        """Record one call that expanded `parent` and replied `board` (None = malformed). -> (child, is_new)."""
        parent.n_expanded += 1
        if board is None:
            parent.n_malformed += 1
            return None, False
        board = tuple(board)
        node = self.nodes.get(board)
        is_new = node is None
        if is_new:
            status, k = classify(board)
            node = Node(board, status, k, step, parent, parent.depth + 1)
            self.nodes[board] = node
            self.order.append(node)
            self.n_solutions += status == SOLUTION
        node.n_proposed += 1
        parent.children[board] += 1
        return node, is_new

    def solutions(self) -> list[tuple]:
        return [nd.board for nd in self.order if nd.status == SOLUTION]


class UniformSelector:
    """Uniform over {root} ∪ nodes."""
    name = "uniform"

    def select(self, tree: Tree, rng) -> Node:
        i = int(rng.integers(len(tree.order) + 1))
        return tree.root if i == 0 else tree.order[i - 1]

    def update(self, tree: Tree, parent: Node, child: Node | None, is_new: bool) -> None:
        pass


SELECTORS = {"uniform": UniformSelector}


def make_selector(cfg: dict):
    name = cfg.get("selection_policy", "uniform")
    if name not in SELECTORS:
        raise ValueError(f"selection_policy must be one of {sorted(SELECTORS)}, got {name!r}")
    return SELECTORS[name]()

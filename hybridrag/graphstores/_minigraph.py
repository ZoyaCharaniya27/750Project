"""
Vendored minimal MultiDiGraph — a tiny drop-in for the subset of the networkx API the
NetworkX graph store uses, so the in-memory backend works with no external dependency.

If `networkx` is installed, the store uses it instead (this is only the fallback). The API
surface covered: add_node, has_node, nodes(data=), out_edges(keys=), edges(keys=),
number_of_nodes, number_of_edges, clear. Picklable (plain dicts).
"""

from __future__ import annotations


class MiniMultiDiGraph:
    def __init__(self):
        self._nodes = {}            # node -> attr dict
        self._out = {}              # node -> list of (target, key)

    # ---- nodes ----
    def add_node(self, n, **attrs):
        if n in self._nodes:
            self._nodes[n].update(attrs)
        else:
            self._nodes[n] = dict(attrs)
            self._out.setdefault(n, [])

    def has_node(self, n):
        return n in self._nodes

    @property
    def nodes(self):
        store = self

        class _NodeView:
            def __call__(self, data=False):
                if data:
                    return list(store._nodes.items())
                return list(store._nodes.keys())

            def __iter__(self):
                return iter(store._nodes.keys())

            def __getitem__(self, k):
                return store._nodes[k]

            def get(self, k, default=None):
                return store._nodes.get(k, default)

        return _NodeView()

    # ---- edges ----
    def add_edge(self, u, v, key=None):
        self._out.setdefault(u, []).append((v, key))
        self._out.setdefault(v, [])
        self._nodes.setdefault(u, {})
        self._nodes.setdefault(v, {})

    def out_edges(self, n, keys=False):
        for (v, k) in self._out.get(n, []):
            yield (n, v, k) if keys else (n, v)

    def edges(self, keys=False):
        for u, lst in self._out.items():
            for (v, k) in lst:
                yield (u, v, k) if keys else (u, v)

    def number_of_nodes(self):
        return len(self._nodes)

    def number_of_edges(self):
        return sum(len(v) for v in self._out.values())

    def clear(self):
        self._nodes.clear()
        self._out.clear()

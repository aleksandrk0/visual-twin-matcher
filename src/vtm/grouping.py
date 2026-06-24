"""Сборка групп двойников: union-find + clique-refinement (отсев транзит-фантомов)."""
import math


class UnionFind:
    """Объединение артикулов в группы по рёбрам 'twin' (path-compression)."""

    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]   # сжатие пути
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def refine_clique(members, edge_set, min_frac: float):
    """Очистить группу>=3 от транзит-фантомов: член с малой связностью отсекается.

    Каждый член должен иметь twin-рёбра к >= min_frac*(n-1) других; итеративно
    убираем худшего; затем пересобираем связные компоненты (удаление могло
    разорвать группу). Возвращает список компонент-set.
    """
    members = set(members)
    while len(members) >= 3:
        need = math.ceil(min_frac * (len(members) - 1))
        deg = {m: sum(1 for o in members
                      if o != m and frozenset((m, o)) in edge_set)
               for m in members}
        worst = min(members, key=lambda m: deg[m])
        if deg[worst] >= need:
            break                                  # все удовлетворяют
        members.discard(worst)
    uf = UnionFind()
    for m in members:
        uf.find(m)
    for a, b in (tuple(e) for e in edge_set):
        if a in members and b in members:
            uf.union(a, b)
    comps = {}
    for m in members:
        comps.setdefault(uf.find(m), set()).add(m)
    return list(comps.values())


def assemble_groups(twin_pairs, min_group_size: int = 2, clique_min_frac: float = 0.6):
    """twin_pairs: [(a,b)] с вердиктом 'twin' → список групп (set). Группы>=3 чистятся."""
    edge_set = {frozenset((a, b)) for a, b in twin_pairs if a != b}
    uf = UnionFind()
    for a, b in twin_pairs:
        uf.union(a, b)
    groups = {}
    for node in list(uf.parent):
        groups.setdefault(uf.find(node), set()).add(node)

    result = []
    for g in groups.values():
        if len(g) < min_group_size:
            continue
        if len(g) <= 2:
            result.append(g)
        else:
            result.extend(c for c in refine_clique(g, edge_set, clique_min_frac)
                          if len(c) >= min_group_size)
    return result

"""Bản cài đặt THAM CHIẾU độc lập (thuần Python, dict, không numpy) dùng để đối chiếu với treetools."""
import itertools


def ref_hierarchical(D, names, weighted):
    """Trả danh sách (tập lá của cụm, độ cao) theo thứ tự gộp."""
    n = len(names)
    members = {i: frozenset([names[i]]) for i in range(n)}
    size = {i: 1 for i in range(n)}
    d = {}
    for i in range(n):
        for j in range(i + 1, n):
            d[(i, j)] = D[i][j]
    get = lambda a, b: d[(a, b)] if a < b else d[(b, a)]
    alive = list(range(n))
    out = []
    nxt = n
    while len(alive) > 1:
        best = None
        for a, b in itertools.combinations(alive, 2):
            v = get(a, b)
            if best is None or v < best[0] - 1e-15:
                best = (v, a, b)
        v, a, b = best
        new = nxt; nxt += 1
        members[new] = members[a] | members[b]
        size[new] = size[a] + size[b]
        for k in alive:
            if k in (a, b):
                continue
            if weighted:
                val = (get(a, k) + get(b, k)) / 2.0
            else:
                val = (size[a] * get(a, k) + size[b] * get(b, k)) / (size[a] + size[b])
            d[(k, new) if k < new else (new, k)] = val
        alive = [k for k in alive if k not in (a, b)] + [new]
        out.append((members[new], v / 2.0))
    return out


def ref_nj_paths(D, names):
    """NJ theo sách giáo khoa, dùng đồ thị cạnh; trả ma trận khoảng cách giữa các lá theo cây (patristic)."""
    n = len(names)
    nodes = list(names)
    dist = {}
    for i in range(n):
        for j in range(n):
            if i != j:
                dist[(names[i], names[j])] = D[i][j]
    edges = {}
    def add_edge(u, v, w):
        edges.setdefault(u, {})[v] = w
        edges.setdefault(v, {})[u] = w
    cnt = 0
    active = list(names)
    while len(active) > 3:
        m = len(active)
        r = {x: sum(dist[(x, y)] for y in active if y != x) for x in active}
        best = None
        for a, b in itertools.combinations(active, 2):
            q = (m - 2) * dist[(a, b)] - r[a] - r[b]
            if best is None or q < best[0] - 1e-15:
                best = (q, a, b)
        _, a, b = best
        dab = dist[(a, b)]
        da = dab / 2 + (r[a] - r[b]) / (2 * (m - 2))
        db = dab - da
        cnt += 1
        u = f"u{cnt}"
        add_edge(u, a, da); add_edge(u, b, db)
        for k in active:
            if k in (a, b):
                continue
            v = (dist[(a, k)] + dist[(b, k)] - dab) / 2
            dist[(u, k)] = dist[(k, u)] = v
        active = [x for x in active if x not in (a, b)] + [u]
    if len(active) == 3:
        a, b, c = active
        cnt += 1
        u = f"u{cnt}"
        add_edge(u, a, (dist[(a, b)] + dist[(a, c)] - dist[(b, c)]) / 2)
        add_edge(u, b, (dist[(a, b)] + dist[(b, c)] - dist[(a, c)]) / 2)
        add_edge(u, c, (dist[(a, c)] + dist[(b, c)] - dist[(a, b)]) / 2)
    else:
        a, b = active
        add_edge(a, b, dist[(a, b)])
    def paths(src):
        seen, stack, out = {src: 0.0}, [src], {}
        while stack:
            x = stack.pop()
            for y, w in edges.get(x, {}).items():
                if y not in seen:
                    seen[y] = seen[x] + w
                    stack.append(y)
        return seen
    P = [[0.0] * n for _ in range(n)]
    for i, a in enumerate(names):
        pa = paths(a)
        for j, b in enumerate(names):
            P[i][j] = pa[b]
    return P

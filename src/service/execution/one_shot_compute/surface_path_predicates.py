"""Exact predicates over the binary input coordinates used by surface charts."""
from fractions import Fraction


def _f(value):
    return Fraction.from_float(float(value))


def _dot(left, right):
    return sum((a*b for a, b in zip(left, right)), Fraction(0))


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _plane(camera_triangle):
    p = [tuple(_f(v) for v in row) for row in camera_triangle]
    n = _cross(tuple(p[1][i]-p[0][i] for i in range(3)),
               tuple(p[2][i]-p[0][i] for i in range(3)))
    b = _dot(n, p[0])
    if b == 0:
        raise ValueError("退化三角面无法构造精确深度谓词。")
    return n, b


def inverse_depth_sign(first_camera, second_camera, q):
    """Return the exact sign of rho(first)-rho(second) at binary64 q."""
    n1, b1 = _plane(first_camera)
    n2, b2 = _plane(second_camera)
    x, y = _f(q[0]), _f(q[1])
    r1 = _dot(n1, (x, y, Fraction(1))) / b1
    r2 = _dot(n2, (x, y, Fraction(1))) / b2
    return (r1 > r2) - (r1 < r2)


def same_plane(first_camera, second_camera):
    """Exact coplanarity test for the supplied binary64 camera vertices."""
    n1, b1 = _plane(first_camera)
    n2, b2 = _plane(second_camera)
    return all(a*b2 == b*b1 for a, b in zip(n1, n2))


def shared_vertices(first_world, second_world):
    """Return exact shared binary-coordinate source vertices."""
    first = {tuple(float(x) for x in row) for row in first_world}
    second = {tuple(float(x) for x in row) for row in second_world}
    return tuple(sorted(first.intersection(second)))


def projected_triangles_meet_on_edge(first_camera, second_camera, shared_world):
    """Prove projected triangle interiors lie on opposite sides of an edge."""
    shared = {tuple(float(v) for v in point) for point in shared_world}
    if len(shared) != 2:
        return False
    # Callers pass source world triangles separately through shared vertices;
    # derive side tests from the projected shared endpoints and third rays.
    # Matching projected vertices is unique for a nondegenerate triangle.
    q_first = [(p[0]/p[2], p[1]/p[2]) for p in first_camera]
    q_second = [(p[0]/p[2], p[1]/p[2]) for p in second_camera]
    endpoints = []
    for q in q_first:
        if any(q == candidate for candidate in q_second):
            endpoints.append(q)
    if len(endpoints) != 2:
        return False
    a, b = tuple(_f(v) for v in endpoints[0]), tuple(_f(v) for v in endpoints[1])
    others_first = [tuple(_f(v) for v in q) for q in q_first if q not in endpoints]
    others_second = [tuple(_f(v) for v in q) for q in q_second if q not in endpoints]
    if len(others_first) != 1 or len(others_second) != 1:
        return False
    def orient(p):
        return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0])
    side_a, side_b = orient(others_first[0]), orient(others_second[0])
    return side_a != 0 and side_b != 0 and ((side_a > 0) != (side_b > 0))


def exact_triangle_intersection(first_camera, second_camera):
    """Return the exact 3-D plane-slice intersection of two source triangles.

    Result has zero, one, or two Fraction-valued points. Coplanar triangles
    return None so callers can reject equal-area ambiguity separately.
    """
    def equation(triangle):
        points = [tuple(_f(value) for value in row) for row in triangle]
        normal = _cross(tuple(points[1][i]-points[0][i] for i in range(3)),
                        tuple(points[2][i]-points[0][i] for i in range(3)))
        if normal == (0, 0, 0):
            raise ValueError("退化原三角面无法构造精确接触判定。")
        return normal, points
    n1, p1 = equation(first_camera)
    n2, p2 = equation(second_camera)
    parallel = _cross(n1, n2) == (0, 0, 0)
    coplanar = parallel and _dot(n1, tuple(p2[0][i]-p1[0][i] for i in range(3))) == 0
    if coplanar:
        return None
    b1, b2 = _dot(n1, p1[0]), _dot(n2, p2[0])

    def section(triangle, normal, offset):
        points = [tuple(_f(value) for value in row) for row in triangle]
        signs = [_dot(normal, point)-offset for point in points]
        result = []
        for index in range(3):
            following = (index+1) % 3
            first, second = points[index], points[following]
            one, two = signs[index], signs[following]
            if one == 0:
                result.append(first)
            if one*two < 0:
                fraction = one/(one-two)
                result.append(tuple(a + fraction*(b-a) for a, b in zip(first, second)))
        unique = []
        for point in result:
            if point not in unique:
                unique.append(point)
        return unique

    first = section(first_camera, n2, b2)
    second = section(second_camera, n1, b1)
    if not first or not second:
        return ()
    if len(first) == 1 or len(second) == 1:
        point = first[0] if len(first) == 1 else second[0]
        segment = second if len(first) == 1 else first
        if len(segment) == 1:
            return (point,) if point == segment[0] else ()
        delta = tuple(segment[1][i]-segment[0][i] for i in range(3))
        rel = tuple(point[i]-segment[0][i] for i in range(3))
        axis = next((i for i, value in enumerate(delta) if value), None)
        if axis is None or any(delta[axis]*rel[i] != delta[i]*rel[axis] for i in range(3)):
            return ()
        if min(segment[0][axis], segment[1][axis]) <= point[axis] <= max(segment[0][axis], segment[1][axis]):
            return (point,)
        return ()
    delta = tuple(first[1][i]-first[0][i] for i in range(3))
    axis = next((i for i, value in enumerate(delta) if value), None)
    if axis is None:
        return ()
    low = max(min(first[0][axis], first[1][axis]), min(second[0][axis], second[1][axis]))
    high = min(max(first[0][axis], first[1][axis]), max(second[0][axis], second[1][axis]))
    if low > high:
        return ()
    def at(value):
        fraction = (value-first[0][axis])/delta[axis]
        return tuple(a + fraction*(b-a) for a, b in zip(first[0], first[1]))
    return (at(low),) if low == high else (at(low), at(high))


class EdgeIncidence(dict):
    def __init__(self):
        super().__init__()
        self.vertex_edges = {}
        self.vertex_fan_cache = {}


def edge_incidence(vertices, faces, face_ids=None):
    """Map exact undirected source edges to oriented incident face ids."""
    result = EdgeIncidence()
    ids = range(len(faces)) if face_ids is None else sorted(set(face_ids))
    for face_id in ids:
        indices = faces[face_id]
        points = vertices[indices]
        for a, b in zip(points, points[1:].tolist() + points[:1].tolist()):
            a, b = tuple(float(x) for x in a), tuple(float(x) for x in b)
            result.setdefault(tuple(sorted((a, b))), []).append((face_id, a, b))
            result.vertex_edges.setdefault(a, []).append(tuple(sorted((a, b))))
            result.vertex_edges.setdefault(b, []).append(tuple(sorted((a, b))))
    return result


def legal_shared_edge(first_id, second_id, shared, incidence):
    if len(shared) != 2:
        return False
    edge = tuple(sorted(shared))
    hits = incidence.get(edge, ())
    return (len(hits) == 2 and {item[0] for item in hits} == {first_id, second_id}
            and hits[0][1] == hits[1][2] and hits[0][2] == hits[1][1])


def legal_shared_vertex(first_id, second_id, vertex, incidence):
    cache_key = (vertex, min(first_id, second_id), max(first_id, second_id))
    if cache_key in incidence.vertex_fan_cache:
        return incidence.vertex_fan_cache[cache_key]
    incident_faces = set()
    adjacency = {}
    for edge in set(incidence.vertex_edges.get(vertex, ())):
        hits = incidence.get(edge, ())
        face_ids = {item[0] for item in hits}
        incident_faces.update(face_ids)
        if len(face_ids) > 2:
            return False
        if len(face_ids) == 2:
            a, b = tuple(face_ids)
            adjacency.setdefault(a, set()).add(b)
            adjacency.setdefault(b, set()).add(a)
    if first_id not in incident_faces or second_id not in incident_faces:
        incidence.vertex_fan_cache[cache_key] = False
        return False
    seen, stack = set(), [first_id]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        stack.extend(adjacency.get(current, ()))
    result = incident_faces <= seen
    incidence.vertex_fan_cache[cache_key] = result
    return result

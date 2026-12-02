"""Restore split rendering vertices along unambiguous manifold seams.

Only exact positional boundary-edge matches inside one primitive name are
considered. Vertex attributes retain the original corner values.
"""
from collections import Counter, defaultdict

import hou


def _roots(count, pairs):
    parents = list(range(count))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for left, right in pairs:
        a, b = root(left), root(right)
        if a != b:
            parents[max(a, b)] = min(a, b)
    return [root(index) for index in range(count)]


def _components(faces):
    owners = {}
    pairs = []
    for face_index, face in enumerate(faces):
        for a, b in zip(face, face[1:] + face[:1]):
            edge = tuple(sorted((a, b)))
            if edge in owners:
                pairs.append((face_index, owners[edge]))
            else:
                owners[edge] = face_index
    return len(set(_roots(len(faces), pairs)))


def _invalid_merges(faces, roots):
    merged = {root for root, count in Counter(roots).items() if count > 1}
    radial = defaultdict(lambda: defaultdict(list))
    incident = defaultdict(set)
    invalid = set()
    for index, face in enumerate(faces):
        mapped = tuple(roots[point] for point in face)
        if len(set(mapped)) != len(mapped):
            invalid.update(set(mapped) & merged)
        for a, b in zip(mapped, mapped[1:] + mapped[:1]):
            if a in merged:
                radial[a][b].append((index, 1))
                incident[a].add(index)
            if b in merged:
                radial[b][a].append((index, -1))
                incident[b].add(index)
    for root in merged:
        adjacency = defaultdict(set)
        boundary_count = 0
        for edge_faces in radial[root].values():
            if len(edge_faces) == 1:
                boundary_count += 1
            elif len(edge_faces) == 2 and edge_faces[0][1] != edge_faces[1][1]:
                a, b = edge_faces[0][0], edge_faces[1][0]
                adjacency[a].add(b)
                adjacency[b].add(a)
            else:
                invalid.add(root)
        if boundary_count not in (0, 2):
            invalid.add(root)
        if incident[root]:
            pending = [next(iter(incident[root]))]
            reached = set()
            while pending:
                face = pending.pop()
                if face not in reached:
                    reached.add(face)
                    pending.extend(adjacency[face] - reached)
            if reached != incident[root]:
                invalid.add(root)
    return invalid


def restore(source):
    """Return a copy with safe seam vertices joined, plus diagnostic counts."""
    geometry = hou.Geometry()
    geometry.merge(source)
    points = tuple(geometry.points())
    primitives = tuple(geometry.prims())
    faces = [tuple(vertex.point().number() for vertex in primitive.vertices())
             for primitive in primitives]
    if any(len(face) != 3 for face in faces):
        raise ValueError('Topology restoration requires triangulated geometry')
    positions = [tuple(point.position()) for point in points]
    name_attribute = geometry.findPrimAttrib('name')
    names = [primitive.attribValue(name_attribute) if name_attribute else ''
             for primitive in primitives]
    point_attributes = [attribute for attribute in geometry.pointAttribs()
                        if attribute.name() != 'P']
    point_values = [tuple(point.attribValue(attribute) for attribute in point_attributes)
                    for point in points]
    face_keys = [(name, tuple(sorted(positions[index] for index in face)))
                 for name, face in zip(names, faces)]
    duplicate_counts = Counter(face_keys)
    duplicates = {i for i, key in enumerate(face_keys) if duplicate_counts[key] > 1}
    indexed_edges = Counter()
    positional_edges = defaultdict(list)
    for face_index, (name, face) in enumerate(zip(names, faces)):
        for a, b in zip(face, face[1:] + face[:1]):
            indexed_edges[tuple(sorted((a, b)))] += 1
            key = (name, tuple(sorted((positions[a], positions[b]))))
            positional_edges[key].append((face_index, a, b))
    candidates = []
    ambiguous = 0
    for edges in positional_edges.values():
        if len(edges) > 2:
            ambiguous += 1
        if len(edges) != 2:
            continue
        (face_a, a, b), (face_b, c, d) = edges
        if face_a in duplicates or face_b in duplicates or face_a == face_b:
            continue
        if positions[a] == positions[b]:
            continue
        if positions[a] != positions[d] or positions[b] != positions[c]:
            continue
        if indexed_edges[tuple(sorted((a, b)))] != 1 or indexed_edges[tuple(sorted((c, d)))] != 1:
            continue
        if point_values[a] != point_values[d] or point_values[b] != point_values[c]:
            continue
        candidates.append(((a, d), (b, c)))
    initial_count = len(candidates)
    # A seam can share endpoints with another seam. Recheck after removing an
    # unsafe pair, since its removal can expose a disconnected vertex fan.
    while True:
        roots = _roots(len(points), [pair for candidate in candidates for pair in candidate])
        invalid = _invalid_merges(faces, roots)
        if not invalid:
            break
        retained = [candidate for candidate in candidates
                    if all(roots[index] not in invalid for pair in candidate for index in pair)]
        if len(retained) == len(candidates):
            raise RuntimeError('Topology validation could not isolate unsafe seams')
        candidates = retained
    primitive_attributes = tuple(geometry.primAttribs())
    vertex_attributes = tuple(geometry.vertexAttribs())
    primitive_values = [tuple(primitive.attribValue(attribute) for attribute in primitive_attributes)
                        for primitive in primitives]
    corner_values = [[tuple(vertex.attribValue(attribute) for attribute in vertex_attributes)
                      for vertex in primitive.vertices()] for primitive in primitives]
    primitive_groups = [(group, {primitive.number() for primitive in group.prims()})
                        for group in geometry.primGroups()]
    vertex_groups = [(group, {vertex.linearNumber() for vertex in group.vertices()})
                     for group in geometry.vertexGroups()]
    edge_groups = [(group, {tuple(sorted(roots[point.number()] for point in edge.points()))
                            for edge in group.edges()}) for group in geometry.edgeGroups()]
    point_groups = [(group, {roots[point.number()] for point in group.points()})
                    for group in geometry.pointGroups()]
    geometry.deletePrims(primitives, True)
    for index, face in enumerate(faces):
        primitive = geometry.createPolygon()
        for attribute, value in zip(primitive_attributes, primitive_values[index]):
            primitive.setAttribValue(attribute, value)
        for corner, point_index in enumerate(face):
            vertex = primitive.addVertex(points[roots[point_index]])
            for attribute, value in zip(vertex_attributes, corner_values[index][corner]):
                vertex.setAttribValue(attribute, value)
            for group, members in vertex_groups:
                if index * 3 + corner in members:
                    group.add(vertex)
        for group, members in primitive_groups:
            if index in members:
                group.add(primitive)
    for group, members in edge_groups:
        for edge in {edge for primitive in geometry.prims() for edge in primitive.edges()}:
            if tuple(sorted(point.number() for point in edge.points())) in members:
                group.add(edge)
    for group, members in point_groups:
        for index in members:
            group.add(points[index])
    unused = [point for point in points if roots[point.number()] != point.number()]
    geometry.deletePoints(unused)
    mapped_faces = [tuple(roots[index] for index in face) for face in faces]
    report = {
        'algorithm': 'exact-manifold-seams-v1',
        'triangles': len(faces),
        'pointsBefore': len(points),
        'pointsAfter': len(geometry.points()),
        'componentsBefore': _components(faces),
        'componentsAfter': _components(mapped_faces),
        'weldedPoints': len(unused),
        'stitchedEdges': len(candidates),
        'duplicateFacesPreserved': len(duplicates),
        'ambiguousEdgesPreserved': ambiguous,
        'unsafeSeamsPreserved': initial_count - len(candidates),
    }
    return geometry, report




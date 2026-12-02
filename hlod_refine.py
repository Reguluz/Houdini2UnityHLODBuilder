"""Split a saturated HLOD cluster into siblings without cutting an existing child or source unit."""
import json
from pathlib import Path

AXES = ('x', 'y', 'z')


def enclosing_bounds(ids, unit_bounds):
    boxes = [unit_bounds[i] for i in ids]
    center, extent = {}, {}
    for axis in AXES:
        lo = min(b['m_Center'][axis] - b['m_Extent'][axis] for b in boxes)
        hi = max(b['m_Center'][axis] + b['m_Extent'][axis] for b in boxes)
        center[axis], extent[axis] = (lo + hi) * .5, (hi - lo) * .5
    return {'m_Center': center, 'm_Extent': extent}


def atoms(plan, index):
    return [c['units'] for c in plan if c['parent'] == index] or [[u] for u in plan[index]['units']]


def partition(plan, index, failed_units, unit_bounds):
    groups = atoms(plan, index)
    centers = [enclosing_bounds(g, unit_bounds)['m_Center'] for g in groups]
    hits = [i for i, g in enumerate(groups) if failed_units.intersection(g)]
    if len(hits) < 2:
        return None
    axis = max(AXES, key=lambda a: max(centers[i][a] for i in hits) - min(centers[i][a] for i in hits))
    hits.sort(key=lambda i: (centers[i][axis], min(groups[i])))
    seeds = (hits[0], hits[-1])
    sides = [list(groups[i]) for i in seeds]
    for i in sorted(range(len(groups)), key=lambda k: min(groups[k])):
        if i in seeds:
            continue
        distances = [sum((centers[i][a] - centers[k][a])**2 for a in AXES) for k in seeds]
        side = min(range(2), key=lambda k: (distances[k], len(sides[k]), k))
        sides[side].extend(groups[i])
    return [sorted(s) for s in sides]


def replace_cluster(plan, index, sides, unit_bounds):
    old = plan[index]
    left, right = map(set, sides)
    if (not left or not right or left & right or left | right != set(old['units'])
            or any(not (set(g) <= left or set(g) <= right) for g in atoms(plan,index))):
        raise ValueError('Invalid sibling partition for ' + old['id'])
    siblings = [dict(old, id=old['id']+'_'+str(k), units=ids, bounds=enclosing_bounds(ids,unit_bounds))
                for k,ids in enumerate(sides)]
    if any(c['id'] in {s['id'] for s in siblings} for c in plan):
        raise ValueError('Duplicate sibling ID')
    result = [dict(c) for c in plan[:index]] + siblings + [dict(c) for c in plan[index+1:]]
    for c in result:
        parent = c['parent']
        if parent == index:
            c['parent'] = index if c['units'][0] in left else index+1
        elif parent > index:
            c['parent'] += 1
    return result


class Refinement:
    def __init__(self, folder, original, fingerprint):
        self.plan = original
        self.file = folder/'spatial-plan.json'
        self.fingerprint = fingerprint
        self.events = []
        binding = folder/'unity-unit-bounds.json'
        self.bounds = json.loads(binding.read_text('utf-8-sig'))['bounds'] if binding.exists() else []
        if self.file.exists():
            saved = json.loads(self.file.read_text('utf-8-sig'))
            if saved['fingerprint'] != fingerprint or not self.bounds or saved.get('version') != 1:
                raise ValueError('Spatial plan does not match job or has missing unit bounds')
            for event in saved['events']:
                index = next(i for i,c in enumerate(self.plan) if c['id']==event['id'])
                self.plan = replace_cluster(self.plan,index,event['sides'],self.bounds)
            if self.plan != saved['chunks']:
                raise ValueError('Spatial plan differs from recorded sibling splits')
            self.events = saved['events']

    def split(self,index,failed_units,write_json):
        if not self.bounds:
            return False
        sides = partition(self.plan,index,failed_units,self.bounds)
        if sides is None:
            return False
        event = {'id':self.plan[index]['id'],'sides':sides,'failedUnits':sorted(failed_units)}
        updated = replace_cluster(self.plan,index,sides,self.bounds)
        events = self.events + [event]
        # Commit the complete replacement before allowing any sibling checkpoint to be written.
        write_json(self.file,{'version':1,'fingerprint':self.fingerprint,'events':events,'chunks':updated})
        self.plan, self.events = updated,events
        return True


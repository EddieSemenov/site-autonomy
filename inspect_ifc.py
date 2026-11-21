import ifcopenshell, collections
m = ifcopenshell.open("assets/site.ifc")
for s in sorted(m.by_type("IfcBuildingStorey"), key=lambda s: s.Elevation or 0):
    els = [e for r in s.ContainsElements for e in r.RelatedElements]
    c = collections.Counter(e.is_a() for e in els)
    print(f"{s.Name!s:20} elev={s.Elevation}  {dict(c)}")

"""The fixed, experimentally studied 48-action interface. No calibration data needed."""
from .generators import eligible
VALUES=(('shortest_path',(6,10,14,18,22,26,30,34,38,42,46,50,56,64,72,80,88)),
        ('cycles',(0,2,4,6,8,10,12,14,16,18,20)),
        ('dead_ends',(2,4,6,8,10,12)),
        ('junctions',(4,6,8,10,12,14,16,18)),
        ('wall_density',(.15,.25,.30,.35,.45,.50)))
ROUTES=(('backtracker',)*12+('path_ribbon',)*5,('backtracker',)*11,
        ('backtracker','backtracker','kruskal','prim','kruskal','prim'),
        ('backtracker','backtracker','backtracker','prim','prim','prim','prim','kruskal'),
        ('iid-walls-conditioned-count',)*6)

def actions():
    out=[]
    for group,((metric,values),routes) in enumerate(zip(VALUES,ROUTES)):
        for b,(v,route) in enumerate(zip(values,routes,strict=True)):
            row=dict(id=len(out),metric=metric,metric_id=group,bin=b,target=v,algorithm=route)
            row['compatible_generators']=eligible(row);out.append(row)
    assert len(out)==48
    return out

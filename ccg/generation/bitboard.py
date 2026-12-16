"""Exact 13x13 reachability using Python integer bitboards."""
N=13
ALL=(1<<(N*N))-1
LEFT=sum(1<<(N*y) for y in range(N))
RIGHT=LEFT<<(N-1)
NOT_LEFT=ALL^LEFT
NOT_RIGHT=ALL^RIGHT

def wall_bits(walls):
    return sum(int(bool(v))<<(13*y+x) for y,row in enumerate(walls) for x,v in enumerate(row))

def reachable(walls, start, goal):
    if start==goal or walls & (start|goal):
        return False
    free=ALL^walls
    seen=start
    while not (seen&goal):
        new=(seen|((seen&NOT_RIGHT)<<1)|((seen&NOT_LEFT)>>1)|(seen<<13)|(seen>>13))&free
        if new==seen:
            return False
        seen=new
    return True

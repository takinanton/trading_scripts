""
import sys
from PIL import Image

def clusters(px,W,H,kind):
    pts=[]
    for y in range(120,min(1190,H-5)):
        for x in range(30,W-60):
            r,g,b=px[x,y]
            if kind=='up'   and g>175 and r<140 and b<140 and (g-r)>70 and (g-b)>70: pts.append((x,y))
            if kind=='down' and r>180 and g<110 and b<110 and (r-g)>80 and (r-b)>80: pts.append((x,y))
    cl=[]
    for x,y in pts:
        for c in cl:
            if abs(c['cx']-x)<18 and abs(c['cy']-y)<18:
                c['xs'].append(x);c['ys'].append(y);c['cx']=sum(c['xs'])/len(c['xs']);c['cy']=sum(c['ys'])/len(c['ys']);break
        else: cl.append({'cx':x,'cy':y,'xs':[x],'ys':[y]})
    return sorted([c for c in cl if len(c['xs'])>=12], key=lambda c:c['cx'])

def main():
    im=Image.open(sys.argv[1]).convert("RGB"); W,H=im.size; px=im.load()
    up=clusters(px,W,H,'up'); dn=clusters(px,W,H,'down')
    print("UP ▲ (%d):"%len(up));   [print("  x=%d y=%d n=%d"%(int(c['cx']),int(c['cy']),len(c['xs']))) for c in up]
    print("DOWN ▼ (%d):"%len(dn)); [print("  x=%d y=%d n=%d"%(int(c['cx']),int(c['cy']),len(c['xs']))) for c in dn]
    if "--require" in sys.argv:
        n=int(sys.argv[sys.argv.index("--require")+1])
        ok=len(up)>=n
        print("REQUIRE %d ▲:"%n, "PASS (%d)"%len(up) if ok else "FAIL (only %d ▲ — DO NOT SEND)"%len(up))
        sys.exit(0 if ok else 1)
    if "--assert" in sys.argv:
        mine=[tuple(map(float,a.split(","))) for a in sys.argv[sys.argv.index("--assert")+1:] if "," in a]
        bad=[m for m in mine if min(((m[0]-c['cx'])**2+(m[1]-c['cy'])**2)**.5 for c in up) > 25] if up else mine
        ok = (len(mine)==len(up)) and not bad
        print("ASSERT:", "PASS" if ok else "FAIL  (count %d vs ▲ %d; off-target %d)"%(len(mine),len(up),len(bad)))
        sys.exit(0 if ok else 1)

if __name__=="__main__": main()

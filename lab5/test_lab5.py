"""Независимые контрольные позиции, полный minimax без отсечений, сверка файлов."""
import csv,json,unittest,random,sys
from pathlib import Path
if __package__:
    from . import lab5 as f
else:
    import lab5 as f

def mask(*cells):return f.bits(f.at(c) for c in cells)
def proto(own,enemy):
    # Эталон на множествах координат: не использует предвычисленные рёбра/лучи движка.
    W={divmod(i,9) for i in range(45) if own>>i&1};B={divmod(i,9) for i in range(45) if enemy>>i&1}
    if not W or not B:return {}
    captures={};quiet={}
    def scan(us,them,start,was,visited,pr):
        y,x=start
        for dy in [-1,0,1]:
            for dx in [-1,0,1]:
                if not dy and not dx:continue
                if dy and dx and (x+y)%2:continue
                dest=(y+dy,x+dx)
                if (dx,dy)==was or dest in us|them|visited or not (0<=dest[0]<5 and 0<=dest[1]<9):continue
                nxt=(us-{start})|{dest}; got=False
                for ty,tx,sy,sx,k in [(y+2*dy,x+2*dx,dy,dx,"A"),(y-dy,x-dx,-dy,-dx,"W")]:
                    killed=set()
                    while (ty,tx) in them:
                        killed.add((ty,tx)); ty+=sy;tx+=sx
                    if not killed:continue
                    got=True; e=them-killed
                    path=pr+((9*y+x,9*dest[0]+dest[1],k),)
                    captures[path]=(mask_from(nxt),mask_from(e))
                    scan(nxt,e,dest,(dx,dy),visited|{dest},path)
                if not got and not pr:quiet[((9*y+x,9*dest[0]+dest[1],"P"),)]=(mask_from(nxt),mask_from(them))
    def mask_from(x):return sum(1<<(9*r+c) for r,c in x)
    for loc in W:scan(W,B,loc,None,{loc},())
    return captures or quiet

class Tests(unittest.TestCase):
    def test_start(self):
        self.assertEqual((f.WHITE.bit_count(),f.BLACK.bit_count(),(f.WHITE|f.BLACK).bit_count()),(22,22,44))
        self.assertFalse((f.WHITE|f.BLACK)&mask("e3"))
        opts={f.notation(m):22-m.enemy.bit_count() for m in f.turns(f.WHITE,f.BLACK)}
        self.assertEqual(opts,{"d2–e3A":2,"e2–e3A":2,"f2–e3A":2,"d3–e3A":1,"d3–e3W":1})
    def test_gap_stop_chain(self):
        # Позиция из примера ICGA: пустой f2 останавливает непрерывный ряд.
        w,b=mask("b2"),mask("d2","e2","g2","c4")
        opts={f.notation(m):m for m in f.turns(w,b)}
        self.assertIn("b2–c2A",opts);self.assertIn("b2–c2A–c3A",opts)
        self.assertEqual(opts["b2–c2A"].enemy,mask("g2","c4"));self.assertFalse(any(m.path[0][2]=="P" for m in opts.values()))
    def test_weak_and_obstruction(self):
        moves=f.turns(mask("b1"),mask("i5"))
        self.assertTrue(all(m.path==((f.at("b1"),m.path[0][1],"P"),) for m in moves))
        self.assertEqual({f.coord(m.path[0][1]) for m in moves},{"a1","c1","b2"})
        w,b=mask("f4","h4"),mask("g4","i4")
        opts={f.notation(m):m for m in f.turns(w,b)}
        self.assertEqual(opts["f4–e4W"].enemy,mask("i4"))
    def test_terminate(self):
        self.assertEqual(f.turns(0,1),());self.assertEqual(f.turns(1,0),())
    def test_reference_and_chain(self):
        rng=random.Random(63478);w,b=f.WHITE,f.BLACK
        for i in range(110):
            ms=f.turns(w,b)
            if not ms:w,b=f.WHITE,f.BLACK;continue
            truth=proto(w,b)
            self.assertEqual({m.path:(m.own,m.enemy) for m in ms},truth)
            for m in ms:
                self.assertFalse(m.own&m.enemy);self.assertEqual(m.own.bit_count(),w.bit_count());self.assertLessEqual(m.enemy.bit_count(),b.bit_count())
                positions=[m.path[0][0]]+[x[1] for x in m.path]
                self.assertEqual(len(set(positions)),len(positions))
                dirs=[(y//9-x//9,y%9-x%9) for x,y,_ in m.path]
                self.assertTrue(all(v!=z for v,z in zip(dirs,dirs[1:])))
            m=rng.choice(ms);w,b=m.enemy,m.own
    def test_search_matches_full_tree(self):
        rng=random.Random(311); w,b=f.WHITE,f.BLACK
        model=json.loads((f.OUT/"model.json").read_text(encoding="utf-8"))["weights"]
        for _ in range(42):
            opts=f.turns(w,b)
            if not opts:w,b=f.WHITE,f.BLACK;continue
            for method in ("minimax","zero","td"):
                def exact(m):
                    if not m.enemy:return 10000
                    rs=f.turns(m.enemy,m.own)
                    if not rs:return 0
                    return min((-10000 if not r.enemy else f.static(r.enemy,r.own) if method=="minimax" else 0 if method=="zero" else -f.val(model,f.feats(r.own,r.enemy))) for r in rs)
                vals=[exact(m) for m in opts];mx=max(vals)
                truth={m for m,v in zip(opts,vals) if abs(v-mx)<1e-12}
                predicted=f.minimax_options(w,b) if method=="minimax" else f.planned_options(tuple(model if method=="td" else [0.]*len(model)),w,b)
                self.assertEqual(truth,set(predicted))
            m=rng.choice(opts);w,b=m.enemy,m.own
    def test_experiment(self):
        a=json.loads((f.OUT/"evaluation.json").read_text(encoding="utf-8"));w=a["weights"]
        self.assertTrue(any(abs(v)>1e-3 for v in w));self.assertEqual(a["training_episodes"],1000)
        with (f.OUT/"paired_games.csv").open(encoding="utf-8-sig") as h:rows=list(csv.DictReader(h))
        self.assertEqual(len(rows),320); self.assertEqual(len({r["seed"] for r in rows}),320)
        for k in ("before","after"):
            for r in rows:r[k]=int(r[k])
        self.assertEqual(f.aggregate(rows),a["before_vs_after"])
        for r in (rows[0],rows[1],rows[69],rows[-1]):
            p=1 if r["bot_color"]=="white" else -1
            for stage,weights in [("before",[0.]*len(w)),("after",w)]:
                rr,end,n,_=f.game(weights,p,int(r["seed"]),plan=True)
                self.assertEqual((rr,end,n),(r[stage],r["end_"+stage],int(r["plies_"+stage])))
    def test_feature_symmetry(self):
        x,y=f.feats(f.WHITE,f.BLACK),f.feats(f.BLACK,f.WHITE)
        self.assertEqual(x[0],y[0]);self.assertTrue(all(x[i]==-y[i] for i in range(1,len(x))))
if __name__=="__main__":unittest.main(verbosity=2)


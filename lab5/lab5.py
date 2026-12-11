"""Фанорона 5×9: правила, minimax, обучаемый агент, сравнение и игра.
Python >=3.10, только стандартная библиотека. Белые ходят первыми.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, random
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

HERE=Path(__file__).resolve().parent; OUT=HERE/"results"
R,C=5,9; FULL=(1<<45)-1
DIRS=((-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1))
NAMES=("смещение","разность фишек / 22","относительный перевес","сильные пункты / 22","центр / 15","края / 24","свободные соседние пункты / 45")
PARAMS={"alpha":0.035,"gamma":0.97,"lambda":0.65,"epsilon_start":0.55,"epsilon_end":0.10,"training_seed":51313,"test_seed":1700003,"max_plies":80,"training_episodes":1000,"test_per_color":160}
def pos(r,c):return r*C+c
def coord(i):return chr(ord('a')+i%C)+str(i//C+1)
def at(c):return (int(c[1])-1)*C+ord(c[0])-ord('a')
def bits(points):return sum(1<<i for i in points)
# Row 1 is White's home edge (bottom); the middle row reads B W B W . B W B W.
WHITE=bits(range(18))|bits((19,21,24,26)); BLACK=bits(range(27,45))|bits((18,20,23,25))
STRONG=bits(i for i in range(45) if (i//9+i%9)%2==0)
MID=bits(pos(r,c) for r in range(1,4) for c in range(2,7)); EDGE=bits(i for i in range(45) if i//9 in (0,4) or i%9 in (0,8))
def indices(mask):
    while mask:
        b=mask & -mask; yield b.bit_length()-1; mask^=b
def on(r,c):return 0<=r<5 and 0<=c<9
GRAPH=[]; SMASK=[0]*8
for i in range(45):
    r,c=divmod(i,9); ns=[]
    for d,(dy,dx) in enumerate(DIRS):
        y,x=r+dy,c+dx
        if not on(y,x) or (dy and dx and not (STRONG>>i)&1):continue
        j=pos(y,x); SMASK[d]|=1<<i
        rays=[]
        for yy,xx,delta_y,delta_x in ((y+dy,x+dx,dy,dx),(r-dy,c-dx,-dy,-dx)):
            ls=[]
            while on(yy,xx):ls.append(1<<pos(yy,xx));yy+=delta_y;xx+=delta_x
            rays.append(tuple(ls))
        ns.append((d,j,1<<j,*rays))
    GRAPH.append(tuple(ns))
DELTAS=[dy*9+dx for dy,dx in DIRS]
def adjacent(mask):
    res=0
    for src,shift in zip(SMASK,DELTAS):
        if shift>0:res|=(mask&src)<<shift
        else:res|=(mask&src)>>(-shift)
    return res
class Move(NamedTuple):
    own:int
    enemy:int
    path:tuple  # One full turn, steps (from, to, 'A'/'W'/'P').
def notation(m):
    return coord(m.path[0][0])+"".join("–"+coord(b)+(t if t!="P" else "") for a,b,t in m.path)
def ray_capture(enemy,ray):
    kill=0
    for b in ray:
        if not enemy&b:break
        kill|=b
    return kill

@lru_cache(maxsize=12000)
def turns(own,enemy):
    """All legal complete turns, including all legal voluntary stops."""
    if not own or not enemy:return ()
    captured=[]; quiet=[]
    def extend(friends,foes,i,seen,prev,path,first):
        occupied=friends|foes; b=1<<i
        for d,j,bj,rayA,rayW in GRAPH[i]:
            if (occupied|seen)&bj or d==prev:continue
            nxt=(friends^b)|bj; found=False
            for kind,ray in (("A",rayA),("W",rayW)):
                if not ray or not foes&ray[0]:continue
                kill=ray_capture(foes,ray); left=foes^kill; seq=path+((i,j,kind),)
                captured.append(Move(nxt,left,seq));found=True
                if left:extend(nxt,left,j,seen|bj,d,seq,False)
            if first and not found:quiet.append(Move(nxt,foes,((i,j,"P"),)))
    for i in indices(own):extend(own,enemy,i,1<<i,-1,(),True)
    return tuple(captured if captured else quiet)

def static(own,enemy):
    if not enemy:return 10000
    if not own:return -10000
    return 8*(own.bit_count()-enemy.bit_count())+((own&STRONG).bit_count()-(enemy&STRONG).bit_count())+((own&MID).bit_count()-(enemy&MID).bit_count())

@lru_cache(maxsize=12000)
def minimax_options(own,enemy):
    """MAX chooses a full turn; MIN replies with a full turn; equal optima preserved."""
    moves=sorted(turns(own,enemy),key=lambda m:m.enemy.bit_count())
    bound=-10001; best=[]
    for m in moves:
        if not m.enemy:score=10000
        else:
            replies=turns(m.enemy,m.own)
            if not replies:score=0
            else:
                score=10001
                for r in replies:
                    score=min(score,static(r.enemy,r.own))
                    if score<bound:break  # strictly worse: no false ties at root
        if score>bound:bound=score;best=[m]
        elif score==bound:best.append(m)
    return tuple(best)
@lru_cache(maxsize=32000)
def feats(own,enemy):
    n=own.bit_count();m=enemy.bit_count();diff=n-m; blank=FULL^(own|enemy)
    return (1.0,diff/22,diff/(n+m or 1),((own&STRONG).bit_count()-(enemy&STRONG).bit_count())/22,
        ((own&MID).bit_count()-(enemy&MID).bit_count())/15,((own&EDGE).bit_count()-(enemy&EDGE).bit_count())/24,
        ((adjacent(own)&blank).bit_count()-(adjacent(enemy)&blank).bit_count())/45)
def val(w,x):return sum(a*b for a,b in zip(w,x))
def policy(w,moves,rng,eps=0):
    if (eps and rng.random()<eps) or not any(w):return rng.choice(moves)
    best=[];mx=-math.inf
    for m in moves:
        s=val(w,feats(m.own,m.enemy))
        if s>mx+1e-12:mx=s;best=[m]
        elif abs(s-mx)<=1e-12:best.append(m)
    return rng.choice(best)
@lru_cache(maxsize=16000)
def planned_options(weights,own,enemy):
    """MAX holds its first full turn fixed, MIN examines each complete reply.
    The leaf is the opponent's afterstate. The bot minimizes the opponent's value
    by using -V(opponent afterstate). Both compared versions use this same depth.
    """
    options=sorted(turns(own,enemy),key=lambda m:m.enemy.bit_count())
    bound=-math.inf;best=[]
    all_zero=not any(weights)
    for m in options:
        if not m.enemy:score=10000.
        else:
            replies=turns(m.enemy,m.own)
            if not replies:score=0.
            elif all_zero:score=-10000. if any(not r.enemy for r in replies) else 0.
            else:
                score=math.inf
                for r in replies:
                    leaf=-10000. if not r.enemy else -val(weights,feats(r.own,r.enemy))
                    if leaf<score:score=leaf
                    if score<bound-1e-12:break
        if score>bound+1e-12:bound=score;best=[m]
        elif abs(score-bound)<=1e-12:best.append(m)
    return tuple(best)

def reward_update(w,trace,x,target):
    delta=target-val(w,x)
    for i,u in enumerate(x):
        trace[i]=PARAMS["gamma"]*PARAMS["lambda"]*trace[i]+u
        w[i]+=PARAMS["alpha"]*delta*trace[i]

def game(w,bot,seed,opp="minimax",learn=False,eps=0,annotate=False,plan=False):
    ar=random.Random(2*seed);orr=random.Random(2*seed+1)
    white,black=WHITE,BLACK; color=1
    counts=Counter({(white,black,color):1}); trace=[0.]*len(w); last=None; moveslog=[]
    plies=0; outcome=0
    while True:
        own,enemy=(white,black) if color==1 else (black,white)
        if not own or not enemy:
            outcome=(color if own else -color)*bot; reason="elimination";break
        if counts[(white,black,color)]>=3:reason="repetition";break
        if plies>=PARAMS["max_plies"]:reason="turn_limit";break
        options=turns(own,enemy)
        if not options:reason="no_legal_turn";break  # declared experimental adjudication
        if color==bot:
            m=ar.choice(planned_options(tuple(w),own,enemy)) if plan else policy(w,options,ar,eps);x=feats(m.own,m.enemy)
            if learn and last is not None:reward_update(w,trace,last,PARAMS["gamma"]*val(w,x))
            last=x
        elif opp=="minimax": m=orr.choice(minimax_options(own,enemy))
        elif opp=="mixture" and orr.random()<0.65:
            best=min(m.enemy.bit_count() for m in options);m=orr.choice([m for m in options if m.enemy.bit_count()==best])
        else:m=orr.choice(options)
        if annotate:moveslog.append((plies+1,"W" if color==1 else "B",notation(m),enemy.bit_count()-m.enemy.bit_count(),m.own.bit_count(),m.enemy.bit_count()))
        if color==1:white,black=m.own,m.enemy
        else:black,white=m.own,m.enemy
        color=-color;plies+=1;counts[(white,black,color)]+=1
    if learn and last is not None:reward_update(w,trace,last,outcome)
    return outcome,reason,plies,moveslog

def aggregate(rows):
    out={}
    for color in ("white","black","all"):
        b=[x for x in rows if color in ("all",x["bot_color"])];r={}
        for stage in ("before","after"):
            z=Counter(x[stage] for x in b);n=len(b); r[stage]={"games":n,"wins":z[1],"draws":z[0],"losses":z[-1],"win_pct":100*z[1]/n}
        r["gain_pp"]=r["after"]["win_pct"]-r["before"]["win_pct"];out[color]=r
    return out
def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8")
def train(n):
    w=[0.]*len(NAMES); log=[]
    for i in range(n):
        eps=PARAMS["epsilon_start"]+(PARAMS["epsilon_end"]-PARAMS["epsilon_start"])*i/(n-1 or 1)
        result,reason,plies,_=game(w,1 if i%2==0 else -1,PARAMS["training_seed"]+i,"mixture",True,eps)
        log.append({"episode":i+1,"bot_color":"white" if i%2==0 else "black","result":result,"end":reason,"plies":plies,"epsilon":round(eps,5)})
    return w,log
def experiment(n,count,out):
    out.mkdir(exist_ok=True,parents=True)
    w,training=train(n); baseline=[0.]*len(NAMES)
    dump(out/"model.json",{"method":"linear afterstate TD(lambda)","feature_order":NAMES,"weights":w})
    write_csv(out/"training.csv",training)
    rows=[]
    for k in range(count):
        for color in (1,-1):
            seed=PARAMS["test_seed"]+2*k+int(color==-1)
            a,ra,pa,_=game(baseline,color,seed,plan=True);b,rb,pb,_=game(w,color,seed,plan=True)
            rows.append({"pair":k+1,"bot_color":"white" if color==1 else "black","seed":seed,"before":a,"after":b,"end_before":ra,"end_after":rb,"plies_before":pa,"plies_after":pb})
    write_csv(out/"paired_games.csv",rows)
    stats=aggregate(rows)
    # Conditional paired bootstrap: sample the same games in both conditions, stratified by color.
    diffs=[[int(r["after"]==1)-int(r["before"]==1) for r in rows if r["bot_color"]==color] for color in ("white","black")]
    br=random.Random(3871);boot=sorted(100*sum(sum(br.choices(a,k=len(a))) for a in diffs)/len(rows) for _ in range(2000))
    seed=PARAMS["test_seed"];_,reason,plies,sample=game(w,1,seed,annotate=True,plan=True)
    write_csv(out/"example_game.csv",[dict(zip(("ply","color","move","captured","mover_left","opponent_left"),r)) for r in sample])
    planned=set(planned_options(tuple(w),WHITE,BLACK));openings=[]
    for m in turns(WHITE,BLACK):
        openings.append({"move":notation(m),"removed":22-m.enemy.bit_count(),"afterstate_value":val(w,feats(m.own,m.enemy)),"selected_after_reply_search":m in planned})
    write_csv(out/"opening_choices.csv",openings)
    facts={**PARAMS,"training_episodes":n,"test_per_color":count,"before_vs_after":stats,"gain_paired_bootstrap_95pp":[boot[49],boot[1949]],"end_counts":{t:dict(Counter(r["end_"+t] for r in rows)) for t in ("before","after")},"sample":{"bot_color":"white","seed":seed,"end":reason,"plies":plies,"first_move":sample[0][2]},"features":NAMES,"weights":w,"opening_choices":openings,"test_agent_search_plies":2,"opponent_search_plies":2,"evaluation_seed_pairing":"distinct from pilot 880001"}
    dump(out/"evaluation.json",facts);print(json.dumps(facts,ensure_ascii=False,indent=2))
def human_game(color,kind,seed):
    target=1 if color=="white" else -1
    w=json.loads((OUT/"model.json").read_text(encoding="utf-8"))["weights"] if kind=="td" else None
    ar=random.Random(seed);white,black=WHITE,BLACK;p=1;seen=Counter({(white,black,p):1});n=0
    while True:
        print("\n   a b c d e f g h i")
        for r in range(4,-1,-1):
            print(str(r+1)+"  "+" ".join("W" if (white>>pos(r,c))&1 else "B" if (black>>pos(r,c))&1 else "." for c in range(9)))
        own,enemy=(white,black) if p==1 else (black,white)
        if not own or not enemy:
            print("Победа:", "белые" if white else "чёрные");return
        moves=turns(own,enemy)
        if not moves or n>=PARAMS["max_plies"] or seen[(white,black,p)]>=3:print("Ничья.");return
        if p==target:
            for i,m in enumerate(moves,1):print(f"{i:>3}  {notation(m)}   снято {enemy.bit_count()-m.enemy.bit_count()}")
            while True:
                try:i=input("Номер хода (q — выход): ").strip()
                except (EOFError,KeyboardInterrupt):return
                if i.lower()=="q":return
                if i.isdecimal() and 1<=int(i)<=len(moves):m=moves[int(i)-1];break
        else:
            m=ar.choice(planned_options(tuple(w),own,enemy)) if kind=="td" else ar.choice(minimax_options(own,enemy));print("Ход бота:",notation(m))
        if p==1:white,black=m.own,m.enemy
        else:black,white=m.own,m.enemy
        n+=1;p=-p;seen[(white,black,p)]+=1
if __name__=="__main__":
    import sys

    if len(sys.argv) == 1:
        # Run the final GUI, while keeping the original train/play experiment reproducible.
        import subprocess
        raise SystemExit(subprocess.call([
            sys.executable, "-B", str(HERE / "v2_depth3" / "lab5.py")
        ]))

    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train");t.add_argument("--episodes",type=int,default=PARAMS["training_episodes"]);t.add_argument("--test-per-color",type=int,default=PARAMS["test_per_color"]);t.add_argument("--out",type=Path,default=OUT)
    h=sub.add_parser("play");h.add_argument("--human",choices=["white","black"],default="white");h.add_argument("--bot",choices=["td","minimax"],default="td");h.add_argument("--seed",type=int,default=42)
    a=parser.parse_args()
    if a.command=="train":
        if a.episodes<1 or a.test_per_color<1:parser.error("Нужна хотя бы одна партия в каждой серии.")
        experiment(a.episodes,a.test_per_color,a.out)
    else:human_game(a.human,a.bot,a.seed)


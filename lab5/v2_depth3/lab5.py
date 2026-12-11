"""Фанорона 5×9: правила, minimax, обучаемый агент, сравнение и игра.
Python >=3.10, только стандартная библиотека. Белые ходят первыми.
"""
from __future__ import annotations
import argparse, csv, json, math, random
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

HERE=Path(__file__).resolve().parent; OUT=HERE/"results"
R,C=5,9; FULL=(1<<45)-1
DIRS=((-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1))
NAMES=("смещение","разность фишек / 22","относительный перевес","сильные пункты / 22","центр / 15","края / 24","свободные соседние пункты / 45")
PARAMS={"alpha":0.035,"gamma":0.97,"lambda":0.65,"epsilon_start":0.55,"epsilon_end":0.10,"training_seed":51313,"test_seed":1700003,"max_plies":80,"training_episodes":1000,"test_per_color":160}
def pos(r,c):return r*C+c
def sides(first,second,color):return (first,second) if color==1 else (second,first)
def coord(i):return chr(ord('a')+i%C)+str(i//C+1)
def at(c):return (int(c[1])-1)*C+ord(c[0])-ord('a')
def bits(points):return sum(1<<i for i in points)
# Row 1 is White's home edge (bottom); the middle row reads B W B W . B W B W.
WHITE=bits(range(18))|bits((19,21,24,26)); BLACK=bits(range(27,45))|bits((18,20,23,25))
STRONG=bits(i for i in range(R*C) if sum(divmod(i,C))%2==0)
MID=bits(pos(r,c) for r in range(1,R-1) for c in range(2,C-2))
EDGE=bits(i for i in range(R*C) if i//C in (0,R-1) or i%C in (0,C-1))
def indices(mask):
    while mask:
        b=mask & -mask; yield b.bit_length()-1; mask^=b
def on(r,c):return 0<=r<R and 0<=c<C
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
    def extend(friends,foes,i,seen,prev,path):
        occupied=friends|foes; b=1<<i
        for d,j,bj,rayA,rayW in GRAPH[i]:
            if (occupied|seen)&bj or d==prev:continue
            nxt=(friends^b)|bj
            # Quiet moves matter only if no capture exists anywhere.
            if not path:quiet.append(Move(nxt,foes,((i,j,"P"),)))
            for kind,ray in (("A",rayA),("W",rayW)):
                if not (kill:=ray_capture(foes,ray)):continue
                left,seq=foes^kill,path+((i,j,kind),)
                captured.append(Move(nxt,left,seq))
                if left:extend(nxt,left,j,seen|bj,d,seq)
    for i in indices(own):extend(own,enemy,i,1<<i,-1,())
    return tuple(captured if captured else quiet)

def static(own,enemy):
    if not enemy:return 10000
    if not own:return -10000
    return 8*(own.bit_count()-enemy.bit_count())+((own&STRONG).bit_count()-(enemy&STRONG).bit_count())+((own&MID).bit_count()-(enemy&MID).bit_count())

# The depth unit is one player's complete turn, not one capture in a chain.
DEFAULT_SEARCH_PLIES = 3
WIN_SCORE = 10_000.0
TIE_EPS = 1e-12

@lru_cache(maxsize=16_000)
def ranked_turns(own, enemy):
    """Search larger captures first, without changing which turns are legal."""
    return tuple(sorted(turns(own, enemy), key=lambda m: m.enemy.bit_count()))

@lru_cache(maxsize=32_000)
def learned_value(weights, own, enemy):
    return val(weights, feats(own, enemy))

def has_legal_turn(own, enemy):
    """A board edge from a stone to a blank guarantees some legal turn."""
    return bool(adjacent(own) & (FULL ^ (own | enemy)))

def search_value(own, enemy, remaining, alpha, beta, weights):
    """Negamax with alpha-beta pruning. None uses the static evaluator, () gives zero weights.

    TD estimates the previous mover's afterstate: negate V(enemy, own) for this leaf.
    """
    if not (own and enemy):
        return WIN_SCORE if not enemy else -WIN_SCORE
    if remaining == 0:
        if weights == () or not has_legal_turn(own, enemy):
            return 0.0
        return static(own, enemy) if weights is None else -learned_value(weights, enemy, own)
    moves = ranked_turns(own, enemy)
    if not moves:
        return 0.0
    if not moves[0].enemy:
        return WIN_SCORE
    # No immediate elimination and every nonterminal leaf scores zero.
    if remaining == 1 and weights == ():return 0.0
    best = -math.inf
    for move in moves:
        score = -search_value(move.enemy, move.own, remaining - 1, -beta, -alpha, weights)
        best = max(best, score)
        alpha = max(alpha, best)
        # Strict: keep actual ties available for seeded selection at the root.
        if alpha > beta + TIE_EPS:
            break
    return best

def best_with_ties(moves, score_at_bound):
    """Keep tie order and pass the current bound to the scorer."""
    best, high = [], -math.inf
    for move in moves:
        score = score_at_bound(move, high)
        if score > high + TIE_EPS:
            best, high = [move], score
        elif abs(score - high) <= TIE_EPS:
            best.append(move)
    return tuple(best)

def best_search_turns(own, enemy, depth, weights):
    """Optimal root turns, preferring immediate elimination to delayed wins."""
    if depth < 1:raise ValueError("search depth must be positive")
    ranked = ranked_turns(own, enemy)
    if ranked and not ranked[0].enemy:
        return tuple(move for move in ranked if not move.enemy)
    return best_with_ties(ranked, lambda m, high: -search_value(
        m.enemy, m.own, depth - 1, -math.inf, -high, weights))

@lru_cache(maxsize=12_000)
def minimax_options(own, enemy, depth=DEFAULT_SEARCH_PLIES):
    """Fixed classical opponent; its evaluation is not trained."""
    return best_search_turns(own, enemy, depth, None)
@lru_cache(maxsize=32000)
def feats(own,enemy):
    n=own.bit_count();m=enemy.bit_count();diff=n-m; blank=FULL^(own|enemy)
    return (1.0,diff/22,diff/(n+m or 1),((own&STRONG).bit_count()-(enemy&STRONG).bit_count())/22,
        ((own&MID).bit_count()-(enemy&MID).bit_count())/15,((own&EDGE).bit_count()-(enemy&EDGE).bit_count())/24,
        ((adjacent(own)&blank).bit_count()-(adjacent(enemy)&blank).bit_count())/45)
def val(w,x):return sum(a*b for a,b in zip(w,x))
def policy(w,moves,rng,eps=0):
    if (eps and rng.random()<eps) or not any(w):return rng.choice(moves)
    return rng.choice(best_with_ties(moves, lambda m, _: val(w, feats(m.own, m.enemy))))
@lru_cache(maxsize=16_000)
def planned_options(weights, own, enemy, depth=DEFAULT_SEARCH_PLIES):
    """Same tree and depth before/after: only the evaluator's weights differ."""
    return best_search_turns(own, enemy, depth, weights if any(weights) else ())

def bot_options(kind, weights, own, enemy, depth):
    if kind == "minimax":
        return minimax_options(own, enemy, depth)
    return planned_options(tuple(weights) if kind == "td" else (), own, enemy, depth)

def load_weights():
    return json.loads((OUT / "model.json").read_text(encoding="utf-8"))["weights"]

def game_end(own,enemy,count,plies,moves):
    if not (own and enemy):return "elimination"
    if count>=3:return "repetition"
    if plies>=PARAMS["max_plies"]:return "turn_limit"
    return "" if moves else "no_legal_turn"

def reward_update(w,trace,x,target):
    delta=target-val(w,x)
    for i,u in enumerate(x):
        trace[i]=PARAMS["gamma"]*PARAMS["lambda"]*trace[i]+u
        w[i]+=PARAMS["alpha"]*delta*trace[i]

def game(w,bot,seed,opp="minimax",learn=False,eps=0,annotate=False,plan=False,depth=DEFAULT_SEARCH_PLIES,start=None):
    ar=random.Random(2*seed);orr=random.Random(2*seed+1)
    white,black,color=(WHITE,BLACK,1) if start is None else start
    counts=Counter({(white,black,color):1}); trace=[0.]*len(w); last=None; moveslog=[]
    plies=0; outcome=0
    while True:
        own,enemy=sides(white,black,color)
        options=turns(own,enemy)
        if (reason:=game_end(own,enemy,counts[(white,black,color)],plies,options)):
            if reason=="elimination":outcome=(color if own else -color)*bot
            break
        if color==bot:
            m=ar.choice(planned_options(tuple(w),own,enemy,depth)) if plan else policy(w,options,ar,eps);x=feats(m.own,m.enemy)
            if learn and last is not None:reward_update(w,trace,last,PARAMS["gamma"]*val(w,x))
            last=x
        elif opp=="minimax": m=orr.choice(minimax_options(own,enemy,depth))
        elif opp=="mixture" and orr.random()<0.65:
            best=min(m.enemy.bit_count() for m in options);m=orr.choice([m for m in options if m.enemy.bit_count()==best])
        else:m=orr.choice(options)
        if annotate:moveslog.append((plies+1,"W" if color==1 else "B",notation(m),enemy.bit_count()-m.enemy.bit_count(),m.own.bit_count(),m.enemy.bit_count()))
        white,black=sides(m.own,m.enemy,color)
        color=-color;plies+=1;counts[(white,black,color)]+=1
    if learn and last is not None:reward_update(w,trace,last,outcome)
    return outcome,reason,plies,moveslog

def paired_result(index_key, index, weights, baseline, side, seed, depth, start=None, annotate=False):
    """Compare two agents with one color, seed, opponent and starting board."""
    args=dict(plan=True,depth=depth,start=start)
    a,ra,pa,_=game(baseline,side,seed,**args)
    b,rb,pb,log=game(weights,side,seed,annotate=annotate,**args)
    return ({index_key:index,"bot_color":"white" if side==1 else "black","seed":seed,
             "before":a,"after":b,"end_before":ra,"end_after":rb,"plies_before":pa,"plies_after":pb},log)

def aggregate(rows):
    out={}
    for color in ("white","black","all"):
        games=[row for row in rows if color=="all" or row["bot_color"]==color]
        stages={}
        for stage in ("before","after"):
            z=Counter(row[stage] for row in games)
            stages[stage]=dict(games=len(games), wins=z[1], draws=z[0], losses=z[-1], win_pct=100*z[1]/len(games))
        out[color]={**stages, "gain_pp":stages["after"]["win_pct"]-stages["before"]["win_pct"]}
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
def experiment(n,count,out,depth=DEFAULT_SEARCH_PLIES):
    out.mkdir(exist_ok=True,parents=True)
    w,training=train(n); baseline=[0.]*len(NAMES)
    dump(out/"model.json",{"method":"linear afterstate TD(lambda)","feature_order":NAMES,"weights":w})
    write_csv(out/"training.csv",training)
    rows=[paired_result("pair", k+1, w, baseline, color, PARAMS["test_seed"]+2*k+(color==-1), depth)[0]
          for k in range(count) for color in (1,-1)]
    write_csv(out/"paired_games.csv",rows)
    stats=aggregate(rows)
    # Conditional paired bootstrap: sample the same games in both conditions, stratified by color.
    diffs=[[int(r["after"]==1)-int(r["before"]==1) for r in rows if r["bot_color"]==color] for color in ("white","black")]
    br=random.Random(3871);boot=sorted(100*sum(sum(br.choices(a,k=len(a))) for a in diffs)/len(rows) for _ in range(2000))
    seed=PARAMS["test_seed"];result,reason,plies,sample=game(w,1,seed,annotate=True,plan=True,depth=depth)
    write_csv(out/"example_game.csv",[dict(zip(("ply","color","move","captured","mover_left","opponent_left"),r)) for r in sample])
    planned=set(planned_options(tuple(w),WHITE,BLACK,depth))
    openings=[{"move":notation(m),"removed":22-m.enemy.bit_count(),"afterstate_value":val(w,feats(m.own,m.enemy)),
               "search_value":-search_value(m.enemy,m.own,depth-1,-math.inf,math.inf,tuple(w)),
               "selected_after_reply_search":m in planned} for m in turns(WHITE,BLACK)]
    write_csv(out/"opening_choices.csv",openings)
    facts={**PARAMS,"training_episodes":n,"test_per_color":count,"before_vs_after":stats,"gain_paired_bootstrap_95pp":[boot[49],boot[1949]],"end_counts":{t:dict(Counter(r["end_"+t] for r in rows)) for t in ("before","after")},"sample":{"bot_color":"white","seed":seed,"end":reason,"plies":plies,"first_move":sample[0][2],"result":result},"features":NAMES,"weights":w,"opening_choices":openings,"test_agent_search_plies":depth,"opponent_search_plies":depth,"evaluation_seed_pairing":"Same role and seed before/after and across depths 2 and 3; disjoint from pilot 880001 and training"}
    dump(out/"evaluation.json",facts);print(json.dumps(facts,ensure_ascii=False,indent=2))
def human_game(color,kind,seed,depth=DEFAULT_SEARCH_PLIES):
    target=1 if color=="white" else -1
    w=load_weights() if kind=="td" else ()
    ar=random.Random(seed);white,black=WHITE,BLACK;p=1;seen=Counter({(white,black,p):1});n=0
    while True:
        print("\n   a b c d e f g h i")
        for r in range(4,-1,-1):
            print(str(r+1)+"  "+" ".join("W" if (white>>pos(r,c))&1 else "B" if (black>>pos(r,c))&1 else "." for c in range(9)))
        own,enemy=sides(white,black,p)
        moves=turns(own,enemy)
        if (reason:=game_end(own,enemy,seen[(white,black,p)],n,moves)):
            print("Ничья." if reason!="elimination" else "Победа: "+("белые" if white else "чёрные"))
            return
        if p==target:
            for i,m in enumerate(moves,1):print(f"{i:>3}  {notation(m)}   снято {enemy.bit_count()-m.enemy.bit_count()}")
            while True:
                try:i=input("Номер хода (q — выход): ").strip()
                except (EOFError,KeyboardInterrupt):return
                if i.lower()=="q":return
                if i.isdecimal() and 1<=int(i)<=len(moves):m=moves[int(i)-1];break
        else:
            m=ar.choice(bot_options(kind,w,own,enemy,depth));print("Ход бота:",notation(m))
        white,black=sides(m.own,m.enemy,p)
        n+=1;p=-p;seen[(white,black,p)]+=1
if __name__=="__main__":
    import sys

    if len(sys.argv)==1:
        from importlib import import_module
        import_module(f"{__package__}.game_gui" if __package__ else "game_gui").main()
        raise SystemExit(0)

    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train");t.add_argument("--episodes",type=int,default=PARAMS["training_episodes"]);t.add_argument("--test-per-color",type=int,default=PARAMS["test_per_color"]);t.add_argument("--out",type=Path,default=OUT)
    h=sub.add_parser("play");h.add_argument("--human",choices=["white","black"],default="white");h.add_argument("--bot",choices=["td","before","minimax"],default="td");h.add_argument("--seed",type=int,default=42)
    for command in (t,h):
        command.add_argument("--search-depth",type=int,choices=(2,3),default=DEFAULT_SEARCH_PLIES,help="полных ходов в поиске (по умолчанию 3)")
    a=parser.parse_args()
    if a.command=="train":
        if a.episodes<1 or a.test_per_color<1:parser.error("Нужна хотя бы одна партия в каждой серии.")
        experiment(a.episodes,a.test_per_color,a.out,a.search_depth)
    else:human_game(a.human,a.bot,a.seed,a.search_depth)


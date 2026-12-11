"""Локальная интерактивная фанорона на Tk. Запуск: python game_gui.py."""
import json,random,tkinter as tk
from collections import Counter
from tkinter import ttk
if __package__:
    from . import lab5 as e
else:
    import lab5 as e
W,H=650,370;M=41;G=70
BG="#18272a";GRID="#b8aa88";WHITE="#faf4dd";BLACK="#132024";TEAL="#236354";ORANGE="#f3ab59"
class Game:
    def __init__(self,root):
        self.rt=root;root.title("Фанорона · лабораторная №5");root.configure(bg=BG)
        self.rng=random.Random(42);self.ticket=0
        self.w=json.loads((e.OUT/"model.json").read_text(encoding="utf-8"))["weights"]
        tk.Label(root,text="ФАНОРОНА",font=("Segoe UI",21,"bold"),bg=BG,fg=WHITE).grid(row=0,column=0,sticky="w",padx=(24,8),pady=(14,2))
        tk.Label(root,text="5 × 9    /    игра против бота",font=("Segoe UI",11),bg=BG,fg="#c3d6ca").grid(row=1,column=0,sticky="w",padx=25,pady=(0,8))
        self.canvas=tk.Canvas(root,width=W,height=H,bg="#d5b884",highlightthickness=0);self.canvas.grid(row=2,column=0,columnspan=2,padx=18);self.canvas.bind("<Button-1>",self.click)
        bar=tk.Frame(root,bg=BG);bar.grid(row=3,column=0,columnspan=2,padx=18,pady=10,sticky="ew")
        self.side=tk.StringVar(value="Белые"); self.kind=tk.StringVar(value="После обучения")
        def label(t):tk.Label(bar,text=t,bg=BG,fg=WHITE).pack(side="left",padx=(8,4))
        label("Вы:");ttk.Combobox(bar,textvariable=self.side,values=("Белые","Чёрные"),width=8,state="readonly").pack(side="left");label("Бот:")
        ttk.Combobox(bar,textvariable=self.kind,values=("После обучения","До обучения","Minimax"),width=17,state="readonly").pack(side="left")
        ttk.Button(bar,text="Новая партия",command=self.reset).pack(side="left",padx=10)
        self.status=tk.StringVar();tk.Label(root,textvariable=self.status,wraplength=640,justify="left",bg=BG,fg=WHITE,font=("Segoe UI",11)).grid(row=4,column=0,columnspan=2,sticky="w",padx=22)
        self.last=tk.StringVar();tk.Label(root,textvariable=self.last,bg=BG,fg="#c9dacc",font=("Segoe UI",10)).grid(row=5,column=0,columnspan=2,sticky="w",padx=22,pady=(6,4))
        self.act=tk.Frame(root,bg=BG,height=36);self.act.grid(row=6,column=0,columnspan=2,sticky="w",padx=22,pady=(0,14))
        self.reset()
    def reset(self):
        self.ticket+=1;self.human=1 if self.side.get()=="Белые" else -1;self.mode=self.kind.get()
        self.white,self.black=e.WHITE,e.BLACK;self.color=1;self.n=0;self.seen=Counter({(self.white,self.black,1):1});self.last.set("");self.turn()
    def xy(self,i):return M+(i%9)*G, M+(4-i//9)*G
    def attrs(self):return (self.white,self.black) if self.color==1 else (self.black,self.white)
    def turn(self):
        self.sel=None;self.prefix=();self.pending=None;self.ended=False; own,enemy=self.attrs();self.ms=e.turns(own,enemy)
        if not own or not enemy:msg="Победа "+("белых" if self.white else "чёрных")+"."
        elif self.seen[(self.white,self.black,self.color)]>=3:msg="Ничья: положение повторилось трижды."
        elif self.n>=e.PARAMS["max_plies"]:msg="Ничья: достигнут предел в 80 полуходов."
        elif not self.ms:msg="Ничья: нет допустимого хода."
        else:msg=""
        if msg:self.ended=True;self.status.set(msg);self.draw();return
        if self.color!=self.human:
            self.status.set("Ход бота …");self.draw();v=self.ticket;self.rt.after(150,lambda:self.machine(v))
        else:
            need=self.ms[0].path[0][2]!="P"
            self.status.set(("Взятие обязательно. " if need else "Тихий ход. ")+"Выберите свою фишку, затем отмеченный пункт.");self.draw()
    def machine(self,v):
        if v!=self.ticket or self.ended or self.color==self.human:return
        own,enemy=self.attrs()
        if self.mode=="Minimax": opts=e.minimax_options(own,enemy)
        else:opts=e.planned_options(tuple(self.w if self.mode=="После обучения" else [0.]*len(self.w)),own,enemy)
        self.commit(self.rng.choice(opts))
    def commit(self,m):
        own,enemy=self.attrs(); side="Белые" if self.color==1 else "Чёрные"
        self.last.set(f"{self.n+1}. {side}: {e.notation(m)}; снято {enemy.bit_count()-m.enemy.bit_count()}.")
        if self.color==1:self.white,self.black=m.own,m.enemy
        else:self.black,self.white=m.own,m.enemy
        self.n+=1;self.color=-self.color;self.seen[(self.white,self.black,self.color)]+=1;self.turn()
    def candidates(self):
        if self.sel is None:return []
        return [m for m in self.ms if m.path[0][0]==self.sel and m.path[:len(self.prefix)]==self.prefix]
    def choices(self):
        d=len(self.prefix);return sorted(set(m.path[d] for m in self.candidates() if len(m.path)>d))
    def board(self):
        if self.prefix:
            for m in self.candidates():
                if m.path==self.prefix:return (m.own,m.enemy) if self.color==1 else (m.enemy,m.own)
        return self.white,self.black
    def choose(self,step):
        self.prefix=self.prefix+(step,);self.pending=None
        if not self.choices():
            self.commit(next(m for m in self.candidates() if m.path==self.prefix));return
        self.status.set("Можно продолжить взятие той же фишкой или закончить ход.");self.draw()
    def click(self,ev):
        if self.ended or self.color!=self.human:return
        c=round((ev.x-M)/G);r=4-round((ev.y-M)/G)
        if not (0<=c<9 and 0<=r<5):return
        i=9*r+c
        if self.sel is not None:
            valid=[s for s in self.choices() if s[1]==i]
            if len(valid)==1:self.choose(valid[0]);return
            if len(valid)>1:self.pending=valid;self.status.set("Здесь два способа взятия. Выберите один кнопкой под доской.");self.draw();return
        if not self.prefix and any(m.path[0][0]==i for m in self.ms):
            self.sel=i;self.pending=None;self.status.set("Выберите выделенный пустой пункт.");self.draw()
    def draw(self):
        c=self.canvas;c.delete("all")
        for widget in self.act.winfo_children():widget.destroy()
        for i in range(45):
            x,y=self.xy(i)
            for _,j,*_ in e.GRAPH[i]:
                if i<j:
                    x2,y2=self.xy(j);c.create_line(x,y,x2,y2,fill="#857452",width=2)
        for i in range(9):c.create_text(M+G*i,H-17,text=chr(97+i),fill=BLACK,font=("Segoe UI",11,"bold"))
        for i in range(5):c.create_text(16,M+G*i,text=str(5-i),fill=BLACK,font=("Segoe UI",11,"bold"))
        white,black=self.board();dests={s[1] for s in self.choices()}
        starts={m.path[0][0] for m in self.ms} if not self.prefix and self.color==self.human and not self.ended else set()
        chosen=self.prefix[-1][1] if self.prefix else self.sel
        for i in range(45):
            x,y=self.xy(i); stone=(white>>i)&1 or (black>>i)&1
            if stone:
                c.create_oval(x-18,y-18,x+18,y+18,fill=WHITE if (white>>i)&1 else BLACK,outline=TEAL if i in starts else "#5e513c",width=3 if i in starts else 1)
                if i==chosen:c.create_oval(x-23,y-23,x+23,y+23,outline="#b34a17",width=4)
            elif i in dests:c.create_oval(x-10,y-10,x+10,y+10,outline="#ab4218",width=4,fill=ORANGE)
            else:c.create_oval(x-2,y-2,x+2,y+2,fill="#695a40",outline="")
        if self.pending:
            for s in self.pending:ttk.Button(self.act,text="Сближение (A)" if s[2]=="A" else "Отступление (W)",command=lambda a=s:self.choose(a)).pack(side="left",padx=3)
        if self.prefix:
            stop=next((m for m in self.candidates() if m.path==self.prefix),None)
            if stop:ttk.Button(self.act,text="Закончить цепочку",command=lambda m=stop:self.commit(m)).pack(side="left",padx=3)
if __name__=="__main__":
    r=tk.Tk();Game(r);r.mainloop()


"""Интерфейс Фанороны на Tk. Правила и поиск остаются в lab5.py."""
import random
import tkinter as tk
from collections import Counter
from tkinter import ttk

if __package__:
    from . import lab5 as e
else:
    import lab5 as e

BG, PANEL, EDGE = "#121b1d", "#232727", "#383e3c"
TEXT, MUTED = "#f4e9d8", "#c1b6a4"
ACTION, MINT = "#ffd197", "#86cbb7"
FONT = "Segoe UI"
DRAW_MESSAGES = {
    "repetition": "Ничья: положение повторилось трижды.",
    "turn_limit": "Ничья: достигнут предел в 80 полуходов.",
    "no_legal_turn": "Ничья: нет допустимого хода.",
}


def mix(a, b, weight):
    return "#" + "".join(f"{round(int(a[i:i+2],16)*(1-weight)+int(b[i:i+2],16)*weight):02x}"
                         for i in (1, 3, 5))


class Game:
    def __init__(self, root):
        self.rt = root
        root.title("Фанорона · настольная игра")
        root.configure(bg=BG)
        root.geometry("1000x660")
        root.minsize(820, 556)
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(1, weight=1)
        self.rng, self.ticket = random.Random(42), 0
        self.w = e.load_weights()
        self.status, self.last = tk.StringVar(), tk.StringVar()

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Game.TCombobox", fieldbackground=BG, background=EDGE,
                        foreground=TEXT, arrowcolor=ACTION, bordercolor=EDGE, padding=6)
        style.map("Game.TCombobox", fieldbackground=[("readonly", BG)],
                  foreground=[("readonly", TEXT)], selectbackground=[("readonly", BG)],
                  selectforeground=[("readonly", TEXT)])
        root.option_add("*TCombobox*Listbox.background", PANEL)
        root.option_add("*TCombobox*Listbox.foreground", TEXT)
        root.option_add("*TCombobox*Listbox.selectBackground", "#294742")

        head = tk.Frame(root, bg=BG)
        head.grid(row=0, column=0, sticky="ew", padx=24, pady=(17,13))
        self.label(head, "Фанорона", size=30, bold=True, bg=BG).pack(side="left")
        self.label(head, "МАДАГАСКАРСКАЯ НАСТОЛЬНАЯ ИГРА  /  5 × 9",
                   color=MUTED, size=9, bold=True, bg=BG).pack(side="right", pady=(12,0))

        body = tk.Frame(root, bg=BG)
        body.grid(row=1, column=0, sticky="nsew", padx=24)
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(0, weight=1)
        board = tk.Frame(body, bg=PANEL, highlightthickness=1, highlightbackground=EDGE)
        board.grid(row=0, column=0, sticky="nsew", padx=(0,14))
        self.canvas = tk.Canvas(board, width=500, height=290, bg=PANEL, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Configure>", self.resize)
        self.canvas.bind("<Motion>", self.hover)
        self.canvas.bind("<Leave>", lambda _: self.canvas.configure(cursor=""))

        panel = tk.Frame(body, bg=PANEL, width=234, highlightthickness=1, highlightbackground=EDGE)
        panel.grid(row=0, column=1, sticky="ns")
        panel.pack_propagate(False)
        sidecard = tk.Frame(panel, bg=PANEL)
        sidecard.pack(fill="both", expand=True, padx=15, pady=12)
        self.label(sidecard, "ПОЗИЦИЯ", color=ACTION, size=9, bold=True).pack(anchor="w")
        scores = tk.Frame(sidecard, bg=PANEL)
        scores.pack(fill="x", pady=(6,10))
        self.counts = (tk.StringVar(), tk.StringVar())
        for title, color, value in zip(("БЕЛЫЕ", "ЧЁРНЫЕ"), ("#fff0d3", MINT), self.counts):
            box = tk.Frame(scores, bg=BG, padx=9, pady=5)
            box.pack(side="left", fill="x", expand=True, padx=(0,4))
            self.label(box, title, color=MUTED, size=8, bg=BG).pack(anchor="w")
            self.label(box, value=value, color=color, size=19, bold=True, bg=BG).pack(anchor="w")

        self.label(sidecard, "НАСТРОЙКИ НОВОЙ ПАРТИИ", color=ACTION, size=9, bold=True).pack(anchor="w")
        controls = tk.Frame(sidecard, bg=PANEL)
        controls.pack(fill="x", pady=(4,0))
        controls.grid_columnconfigure(1, weight=1)
        self.side = self.selector(controls, 0, "Сторона", ("Белые", "Чёрные"))
        self.kind = self.selector(controls, 1, "Бот", ("После обучения", "До обучения", "Minimax"))
        self.depth = self.selector(controls, 2, "Глубина", (str(e.DEFAULT_SEARCH_PLIES), "2"))
        self.button(sidecard, "Новая партия", self.reset, primary=True).pack(fill="x", pady=(8,0))

        self.label(sidecard, "КАК ВЗЯТЬ ФИШКУ", color=ACTION, size=9, bold=True).pack(anchor="w", pady=(17,4))
        self.label(sidecard, "Сближение: к ряду соперника.\nОтступление: от ряда соперника.",
                   color=MUTED, size=9, wrap=194).pack(anchor="w")

        foot = tk.Frame(root, bg=BG)
        foot.grid(row=2, column=0, sticky="ew", padx=24, pady=(10,12))
        self.phase = tk.StringVar()
        self.label(foot, value=self.phase, bg=BG, color=ACTION, bold=True, size=9).pack(anchor="w")
        self.label(foot, value=self.status, bg=BG, size=11, wrap=760).pack(anchor="w", pady=(2,0))
        self.label(foot, value=self.last, bg=BG, color=MUTED, size=9, wrap=760).pack(anchor="w", pady=(3,0))
        self.act = tk.Frame(foot, bg=BG, height=35)
        self.act.pack(fill="x", pady=(3,0))
        self.act.pack_propagate(False)
        self.geometry = (46.0, 46.0, 54.0)
        self.trace = ()
        self.reset()

    def label(self, parent, text=None, value=None, *, size=10, color=TEXT,
              bold=False, bg=PANEL, face=FONT, wrap=0):
        content = {"textvariable": value} if value is not None else {"text": text}
        return tk.Label(parent, **content, font=(face,size,"bold" if bold else "normal"),
                        bg=bg, fg=color, justify="left", anchor="w", wraplength=wrap,
                        borderwidth=0, highlightthickness=0, padx=0, pady=0)

    def selector(self, parent, row, name, values):
        value = tk.StringVar(value=values[0])
        self.label(parent, name, color=MUTED, size=9).grid(row=row, column=0, sticky="w", padx=(0,6))
        ttk.Combobox(parent, textvariable=value, values=values, style="Game.TCombobox",
                     font=(FONT,9), width=15, state="readonly").grid(row=row, column=1, sticky="ew", pady=2)
        return value

    def button(self, parent, text, callback, *, primary=False):
        fg, bg, over = (TEXT,"#37352d","#4a4031") if primary else (TEXT,"#283c3a","#36504c")
        return tk.Button(parent,text=text,command=callback,font=(FONT,9,"bold"),padx=11,pady=5,
                         fg=fg,bg=bg,activeforeground=fg,activebackground=over,relief="flat",
                         borderwidth=0,highlightthickness=1,highlightbackground=EDGE,
                         highlightcolor=MINT,cursor="hand2")

    def reset(self):
        self.ticket+=1;self.trace=();self.human=1 if self.side.get()=="Белые" else -1;self.mode=self.kind.get();self.search_depth=int(self.depth.get())
        self.white,self.black=e.WHITE,e.BLACK;self.color=1;self.n=0;self.seen=Counter({(self.white,self.black,1):1});self.last.set("");self.turn()
    def xy(self,i):
        x,y,g = self.geometry
        return x+(i%9)*g, y+(4-i//9)*g
    def attrs(self):return e.sides(self.white,self.black,self.color)
    def turn(self):
        self.sel=None;self.prefix=();self.pending=None;own,enemy=self.attrs();self.ms=e.turns(own,enemy)
        reason=e.game_end(own,enemy,self.seen[(self.white,self.black,self.color)],self.n,self.ms)
        self.ended=bool(reason)
        self.phase.set("ПАРТИЯ ОКОНЧЕНА" if self.ended else f"ХОД {self.n+1:02d}   /   "+("ВАШ ХОД" if self.color==self.human else "ХОД БОТА"))
        if self.ended:
            self.status.set(DRAW_MESSAGES[reason] if reason!="elimination" else ("Победа белых." if self.white else "Победа чёрных."))
            self.draw()
            return
        if self.color==self.human:
            rule="Тихий ход." if self.ms[0].path[0][2]=="P" else "Взятие обязательно."
            self.status.set(f"{rule} Выберите свою фишку, затем отмеченный пункт.")
        else:
            self.status.set(f"Ход бота, глубина {self.search_depth} …")
            self.rt.after(150,self.machine,self.ticket)
        self.draw()
    def machine(self,v):
        if v!=self.ticket or self.ended or self.color==self.human:return
        own,enemy=self.attrs()
        kind={"Minimax":"minimax", "После обучения":"td", "До обучения":"before"}[self.mode]
        self.commit(self.rng.choice(e.bot_options(kind,self.w,own,enemy,self.search_depth)))
    def commit(self,m):
        self.trace=m.path
        _,enemy=self.attrs(); side="Белые" if self.color==1 else "Чёрные"
        self.last.set(f"{self.n+1}. {side}: {e.notation(m)}; снято {enemy.bit_count()-m.enemy.bit_count()}.")
        self.white,self.black=e.sides(m.own,m.enemy,self.color)
        self.n+=1;self.color=-self.color;self.seen[(self.white,self.black,self.color)]+=1;self.turn()
    def candidates(self):
        if self.sel is None:return []
        return [m for m in self.ms if m.path[0][0]==self.sel and m.path[:len(self.prefix)]==self.prefix]
    def choices(self):
        d=len(self.prefix);return sorted(set(m.path[d] for m in self.candidates() if len(m.path)>d))
    def board(self):
        move=self.prefix_move()
        return e.sides(move.own,move.enemy,self.color) if move else (self.white,self.black)
    def prefix_move(self):
        return next((m for m in self.candidates() if m.path==self.prefix),None) if self.prefix else None
    def choose(self,step):
        self.prefix=self.prefix+(step,);self.pending=None
        if not self.choices():
            self.commit(next(m for m in self.candidates() if m.path==self.prefix));return
        self.status.set("Можно продолжить взятие той же фишкой или закончить ход.");self.draw()
    def click(self,ev):
        if self.ended or self.color!=self.human:return
        i=self.hit(ev)
        if i is None:return
        if self.sel is not None:
            valid=[s for s in self.choices() if s[1]==i]
            if len(valid)==1:self.choose(valid[0]);return
            if len(valid)>1:self.pending=valid;self.status.set("Здесь два способа взятия. Выберите один кнопкой под доской.");self.draw();return
        if not self.prefix and any(m.path[0][0]==i for m in self.ms):
            self.sel=i;self.pending=None;self.status.set("Выберите выделенный пустой пункт.");self.draw()
    def resize(self, _):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        step = max(8, min((width-119)/8, (height-120)/4))
        self.geometry = ((width-8*step)/2, (height-4*step)/2-5, step)
        self.paint()

    def hover(self, event):
        item = self.hit(event)
        active = (not self.ended and self.color == self.human and
                  (item in self.clickable or item in self.destinations))
        self.canvas.configure(cursor="hand2" if active else "")

    def hit(self, event):
        x, y, g = self.geometry
        col, row = round((event.x-x)/g), 4-round((event.y-y)/g)
        if not (0 <= col < 9 and 0 <= row < 5):
            return None
        index = 9*row+col
        px, py = self.xy(index)
        return index if (event.x-px)**2+(event.y-py)**2 <= (.46*g)**2 else None

    def draw(self):
        for widget in self.act.winfo_children():
            widget.destroy()
        if self.pending:
            for step in self.pending:
                self.button(self.act, "Сближение (A)" if step[2]=="A" else "Отступление (W)",
                            lambda s=step:self.choose(s)).pack(side="left", padx=(0,7))
        if stop := self.prefix_move():
            self.button(self.act, "Закончить цепочку", lambda:self.commit(stop)).pack(side="left")
        self.paint()

    def paint(self):
        c = self.canvas
        if not hasattr(self, "ms"):
            return
        c.delete("all")
        x0,y0,g = self.geometry
        if c.winfo_width() < 60 or c.winfo_height() < 60:
            return
        w,h = c.winfo_width(),c.winfo_height()
        x1,y1 = x0+8*g,y0+4*g
        left,right,top,bottom = x0-43,x1+43,y0-32,y1+44
        self.deck(c,w,h)
        self.board_surface(c,left,right,top,bottom)
        for i,neighbors in enumerate(e.GRAPH):
            for _,j,*_ in neighbors:
                if i < j:
                    x,y = self.xy(i)
                    a,b = self.xy(j)
                    c.create_line(x,y+1,a,b+1,fill="#302722",width=3)
                    c.create_line(x,y,a,b,fill="#bfa37a",width=1)
        for j in range(9):
            c.create_text(x0+g*j,y1+34,text=chr(97+j),fill="#edd5b3",font=(FONT,9))
        for j in range(5):
            c.create_text(x0-33,y0+g*j,text=str(5-j),fill="#edd5b3",font=(FONT,9))

        white,black = self.board()
        self.counts[0].set(str(white.bit_count()))
        self.counts[1].set(str(black.bit_count()))
        self.destinations = {s[1] for s in self.choices()}
        self.clickable = ({m.path[0][0] for m in self.ms}
                          if not self.prefix and self.color==self.human and not self.ended else set())
        chosen = self.prefix[-1][1] if self.prefix else self.sel
        route = self.prefix or self.trace
        if route:
            coords = [self.xy(route[0][0]), *(self.xy(step[1]) for step in route)]
            c.create_line(*[v for pair in coords for v in pair],fill=ACTION if self.prefix else "#9bbab0",
                          width=2,dash=(5,4),capstyle="round",joinstyle="round")
            a,b = coords[0]
            c.create_oval(a-5,b-5,a+5,b+5,outline=ACTION if self.prefix else "#9bbab0",width=2)

        for i in range(45):
            x,y = self.xy(i)
            ivory = bool(white & (1<<i))
            if ivory or black & (1<<i):
                self.stone(x,y,min(26,g*.33),ivory,i in self.clickable,i==chosen)
            elif i in self.destinations:
                c.create_oval(x-11,y-11,x+11,y+11,fill="#372a23",outline=ACTION,width=2)
                c.create_oval(x-3,y-3,x+3,y+3,fill=ACTION,outline="")
            elif not route or i != route[0][0]:
                c.create_oval(x-2,y-2,x+2,y+2,fill="#c6af8c",outline="")
        legend = ("Ободок: доступная фишка", "Точка: допустимый ход", "Пунктир: маршрут")
        for j,(color,caption) in enumerate(zip((MINT,ACTION,"#9bbab0"),legend)):
            xx = (j+.5)*w/3
            c.create_text(xx,min(h-10,bottom+22),text=caption,fill=color,font=(FONT,8))

    def deck(self,c,w,h):
        """Staggered deck boards, warmed by light from the upper left."""
        plank = 31
        for row,y in enumerate(range(0,h,plank)):
            heat = 1-y/max(1,h)
            base = mix("#182527", "#634333", .24+heat*.39)
            c.create_rectangle(0,y,w,y+plank,fill=base,outline="")
            c.create_line(0,y,w,y,fill="#192021")
            c.create_line(0,y+1,w,y+1,fill=mix(base,"#9c7450",.26))
            for x in range(75+(row*79)%187,w,187):
                c.create_line(x,y+2,x,y+plank-1,fill="#1a2122")
                for dx in (-5,5):
                    c.create_rectangle(x+dx-1,y+13,x+dx+1,y+15,
                                       fill="#776750",outline="")
        c.create_rectangle(0,h-18,w,h,fill="#192628",outline="")

    def board_surface(self,c,left,right,top,bottom):
        c.create_rectangle(left-5,top+5,right+5,bottom+9,fill="#181a19",outline="")
        c.create_rectangle(left-5,top-5,right+5,bottom+5,fill="#302720",outline="#92724f")
        for row in range(18):
            y=(bottom-top)*row/18+top
            for col in range(18):
                x=(right-left)*col/18+left
                # Warm pool of light falls away across the board.
                heat=max(0,1.05-.038*col-.024*row)
                tone=mix("#3a302a","#806046",min(1,heat))
                c.create_rectangle(x,y,x+(right-left)/18+1,y+(bottom-top)/18+1,
                                   fill=tone,outline="")
        grain=random.Random(404)
        for _ in range(95):
            y=grain.uniform(top+2,bottom-2)
            x=grain.uniform(left+2,right-7)
            end=min(right-2,x+grain.uniform(7,84))
            warm=max(0,1.05-.684*(x-left)/(right-left)-.432*(y-top)/(bottom-top))
            tint=mix("#3a302a","#806046",min(1,warm))
            tint=mix(tint,"#d1a777" if grain.random()<.54 else "#2b211b",.12)
            c.create_line(x,y,end,y+grain.uniform(-.6,.6),fill=tint)
        c.create_rectangle(left+9,top+9,right-9,bottom-9,outline="#8b7352")
        for x in (left+9,right-9):
            for y in (top+9,bottom-9):
                c.create_rectangle(x-3,y-3,x+3,y+3,fill="#503d30",outline="")
                c.create_rectangle(x-2,y-2,x+1,y+1,fill="#ae9670",outline="")

    def stone(self,x,y,r,ivory,playable,selected):
        c = self.canvas
        c.create_oval(x-r,y-r+4,x+r+1,y+r+5,fill="#271d1a",outline="")
        rim, face, edge, light = (("#99794f","#e9d3a9","#c5a374","#fff0cf") if ivory else
                                  ("#111f25","#22373b","#587b79","#68958c"))
        c.create_oval(x-r,y-r+1,x+r,y+r+4,fill=rim,outline="#211c19",width=1)
        c.create_oval(x-r,y-r,x+r,y+r,fill=face,outline=edge,width=2)
        d = r*.74
        c.create_oval(x-d,y-d,x+d,y+d,fill="",outline=light,width=1)
        d = r*.64
        c.create_arc(x-d,y-d,x+d,y+d,start=30,extent=136,style="arc",outline=light,width=2)
        if playable or selected:
            d = r+3
            c.create_oval(x-d,y-d,x+d,y+d,outline="#ffce87" if selected else MINT,width=3 if selected else 2)

def main():
    root = tk.Tk()
    Game(root)
    root.mainloop()


if __name__ == "__main__":
    main()


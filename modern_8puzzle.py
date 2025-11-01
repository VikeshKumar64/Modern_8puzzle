"""
Modern 8-Puzzle Solver (Tkinter) - A* with Manhattan heuristic

Highlights:
- Clean, modern UI using ttk styling (clam theme), consistent color palette, and improved layout
- Fixed A* path reconstruction to return (move, next_state) correctly
- Properly track start_state separately from current_state
- More legible boards, larger tiles, rounded tiles, soft shadows, and readable typography
- Better stats panel, frontier/closed set views, keyboard shortcuts, and speed control
- No external dependencies beyond standard library tkinter

Controls:
- Randomize: Generate random solvable puzzle
- Set Start: Input custom start state (comma-separated numbers)
- Set Goal: Input custom goal state (comma-separated numbers)
- Solve (Auto): Run A* search automatically
- Step: Perform a single A* expansion
- Pause: Pause/resume automatic solving
- Reset: Reset the search state to the current start state
- Speed: Adjust animation speed (0.1x to 5x)

Shortcuts:
- Space: Pause/Resume
- Right Arrow: Step
- R: Randomize
- S: Solve automatically
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import heapq
import time
import random
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

# ---------------------------
# Model
# ---------------------------

class Move(Enum):
    UP = "Up"
    DOWN = "Down"
    LEFT = "Left"
    RIGHT = "Right"

@dataclass(frozen=True)
class PuzzleState:
    tiles: Tuple[int, ...]
    size: int = 3

    def __post_init__(self):
        if len(self.tiles) != self.size * self.size:
            raise ValueError(f"Invalid tile count: {len(self.tiles)} != {self.size*self.size}")

    @property
    def blank_pos(self) -> int:
        return self.tiles.index(0)

    @property
    def row_col_blank(self) -> Tuple[int, int]:
        p = self.blank_pos
        return p // self.size, p % self.size

    def move(self, direction: Move) -> Optional["PuzzleState"]:
        row, col = self.row_col_blank
        nr, nc = row, col
        if direction == Move.UP:
            nr -= 1
        elif direction == Move.DOWN:
            nr += 1
        elif direction == Move.LEFT:
            nc -= 1
        elif direction == Move.RIGHT:
            nc += 1

        if not (0 <= nr < self.size and 0 <= nc < self.size):
            return None

        old_pos = row * self.size + col
        new_pos = nr * self.size + nc
        tiles = list(self.tiles)
        tiles[old_pos], tiles[new_pos] = tiles[new_pos], tiles[old_pos]
        return PuzzleState(tuple(tiles), size=self.size)

    def get_neighbors(self) -> List[Tuple[Move, "PuzzleState"]]:
        neighbors: List[Tuple[Move, "PuzzleState"]] = []
        for m in (Move.UP, Move.DOWN, Move.LEFT, Move.RIGHT):
            s = self.move(m)
            if s is not None:
                neighbors.append((m, s))
        return neighbors

    def __lt__(self, other: "PuzzleState") -> bool:
        # only for heap ties
        return self.tiles < other.tiles


class AStarSolver:
    def __init__(self, goal_state: PuzzleState):
        self.goal = goal_state
        self.size = goal_state.size

    def manhattan_distance(self, state: PuzzleState) -> int:
        dist = 0
        for i, t in enumerate(state.tiles):
            if t == 0:
                continue
            r, c = divmod(i, self.size)
            gi = self.goal.tiles.index(t)
            gr, gc = divmod(gi, self.size)
            dist += abs(r - gr) + abs(c - gc)
        return dist

    def is_solvable(self, state: PuzzleState) -> bool:
        vals = [x for x in state.tiles if x != 0]
        inv = 0
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                if vals[i] > vals[j]:
                    inv += 1
        return inv % 2 == 0

    def reconstruct_path(
        self,
        came_from: Dict[PuzzleState, Tuple[PuzzleState, Move]],
        goal: PuzzleState,
    ) -> List[Tuple[Move, PuzzleState]]:
        """
        Return path as a list of (move, next_state) steps from start -> goal.
        """
        path: List[Tuple[Move, PuzzleState]] = []
        current = goal
        while current in came_from:
            prev, mv = came_from[current]
            # current is the "next_state" after applying mv to prev
            path.append((mv, current))
            current = prev
        path.reverse()
        return path

    def solve(
        self, start: PuzzleState
    ) -> Tuple[Optional[List[Tuple[Move, PuzzleState]]], Dict[str, int]]:
        if not self.is_solvable(start):
            return None, {}
        if start == self.goal:
            return [], {"nodes_expanded": 0, "max_frontier_size": 1, "solution_length": 0}

        # Use a counter to make heap operations fully deterministic
        counter = 0
        open_heap: List[Tuple[int, int, PuzzleState, int]] = []  # (f, counter, state, g)
        start_h = self.manhattan_distance(start)
        heapq.heappush(open_heap, (start_h, counter, start, 0))
        open_set: Set[PuzzleState] = {start}

        came_from: Dict[PuzzleState, Tuple[PuzzleState, Move]] = {}
        g_score: Dict[PuzzleState, int] = {start: 0}

        nodes_expanded = 0
        max_frontier_size = 1

        while open_heap:
            max_frontier_size = max(max_frontier_size, len(open_heap))
            f, _, current, g = heapq.heappop(open_heap)
            open_set.discard(current)
            nodes_expanded += 1

            if current == self.goal:
                path = self.reconstruct_path(came_from, current)
                stats = {
                    "nodes_expanded": nodes_expanded,
                    "max_frontier_size": max_frontier_size,
                    "solution_length": len(path),
                }
                return path, stats

            for mv, neigh in current.get_neighbors():
                tentative_g = g + 1
                if neigh not in g_score or tentative_g < g_score[neigh]:
                    came_from[neigh] = (current, mv)
                    g_score[neigh] = tentative_g
                    h = self.manhattan_distance(neigh)
                    f_new = tentative_g + h
                    if neigh not in open_set:
                        counter += 1
                        heapq.heappush(open_heap, (f_new, counter, neigh, tentative_g))
                        open_set.add(neigh)

        return None, {}

# ---------------------------
# UI
# ---------------------------

class PuzzleApp:
    # Color palette (3-5 colors total)
    BG = "#0f172a"         # slate-900
    SURFACE = "#111827"    # gray-900
    CARD = "#1f2937"       # gray-800
    ACCENT = "#38bdf8"     # sky-400
    ACCENT_DARK = "#0ea5e9" # sky-500
    TEXT = "#e5e7eb"       # gray-200
    SUBTEXT = "#9ca3af"    # gray-400
    TILE = "#f3f4f6"       # gray-100
    TILE_TEXT = "#111827"  # gray-900
    TILE_EMPTY = "#0b1220" # slightly darker than BG for empty
    SHADOW = "#000000"

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Modern 8-Puzzle Solver • A* (Manhattan)")
        self.root.geometry("1200x780")
        self.root.minsize(1000, 700)

        # Theme (ttk)
        self.style = ttk.Style(self.root)
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass
        self._configure_styles()

        # States
        self.start_state = PuzzleState((1, 2, 3, 4, 5, 6, 7, 8, 0))
        self.current_state = self.start_state
        self.goal_state = PuzzleState((1, 2, 3, 4, 5, 6, 7, 0, 8))  # small difference to demo
        self.solver = AStarSolver(self.goal_state)

        # A* interactive state
        self.is_solving = False
        self.is_paused = False
        self.solution_path: List[Tuple[Move, PuzzleState]] = []
        self.open_heap: List[Tuple[int, int, PuzzleState, int]] = []  # (f, counter, state, g)
        self.open_counter = 0
        self.open_set: Set[PuzzleState] = set()
        self.closed_set: Set[PuzzleState] = set()
        self.g_scores: Dict[PuzzleState, int] = {}
        self.came_from: Dict[PuzzleState, Tuple[PuzzleState, Move]] = {}
        self.current_node: Optional[PuzzleState] = None
        self.after_id: Optional[str] = None
        self.animation_speed = 1.0
        self.stats = {
            "nodes_expanded": 0,
            "max_frontier_size": 0,
            "start_time": 0.0,
            "solution_length": 0,
        }

        # UI
        self._build_layout()
        self._bind_keys()
        self._refresh_all()

    # ------------- Styles & Layout -------------

    def _configure_styles(self):
        # Set base colors for ttk
        self.root.configure(bg=self.BG)
        self.style.configure(".", background=self.BG, foreground=self.TEXT)
        self.style.configure("TFrame", background=self.BG)
        self.style.configure("Card.TFrame", background=self.CARD, relief="flat")
        self.style.configure("Header.TLabel", background=self.BG, foreground=self.TEXT, font=("Segoe UI", 18, "bold"))
        self.style.configure("Subheader.TLabel", background=self.BG, foreground=self.SUBTEXT, font=("Segoe UI", 11))
        self.style.configure("Label.TLabel", background=self.CARD, foreground=self.TEXT)
        self.style.configure("TLabel", background=self.BG, foreground=self.TEXT)
        self.style.configure("TLabelframe", background=self.BG, foreground=self.TEXT, relief="flat")
        self.style.configure("TLabelframe.Label", background=self.BG, foreground=self.SUBTEXT)
        self.style.configure("Accent.TButton",
                             background=self.ACCENT,
                             foreground="#001018",
                             padding=8,
                             font=("Segoe UI", 10, "bold"))
        self.style.map("Accent.TButton",
                       background=[("active", self.ACCENT_DARK)],
                       foreground=[("disabled", self.SUBTEXT)])

        self.style.configure("Control.TButton", padding=6, font=("Segoe UI", 10, "bold"))
        self.style.configure("Small.TLabel", font=("Consolas", 10))
        self.style.configure("Stats.TLabel", background=self.CARD, foreground=self.TEXT, font=("Consolas", 10))

    def _build_layout(self):
        # Header
        header = ttk.Frame(self.root, style="TFrame", padding=(20, 16))
        header.pack(fill="x")
        ttk.Label(header, text="Modern 8-Puzzle Solver", style="Header.TLabel").pack(anchor="w")
        ttk.Label(header, text="A* with Manhattan heuristic • Keyboard: Space, →, R, S",
                  style="Subheader.TLabel").pack(anchor="w", pady=(4, 0))

        # Main content split
        content = ttk.Frame(self.root, style="TFrame", padding=(16, 16))
        content.pack(fill="both", expand=True)

        left = ttk.Frame(content, style="TFrame")
        left.pack(side="left", fill="y")
        right = ttk.Frame(content, style="TFrame")
        right.pack(side="right", fill="both", expand=True)

        # Left: Controls in a card
        controls_card = ttk.Frame(left, style="Card.TFrame", padding=16)
        controls_card.pack(fill="y", padx=(0, 16))

        ttk.Label(controls_card, text="Controls", style="Label.TLabel",
                  font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 10))

        btn_row1 = ttk.Frame(controls_card, style="Card.TFrame")
        btn_row1.pack(fill="x", pady=4)
        ttk.Button(btn_row1, text="Randomize", style="Accent.TButton", command=self.randomize_puzzle).pack(side="left", padx=(0, 8))
        ttk.Button(btn_row1, text="Set Start", style="Control.TButton", command=self.set_start_state).pack(side="left", padx=4)
        ttk.Button(btn_row1, text="Set Goal", style="Control.TButton", command=self.set_goal_state).pack(side="left", padx=4)

        btn_row2 = ttk.Frame(controls_card, style="Card.TFrame")
        btn_row2.pack(fill="x", pady=4)
        ttk.Button(btn_row2, text="Solve (Auto)", style="Accent.TButton", command=self.solve_auto).pack(side="left", padx=(0, 8))
        ttk.Button(btn_row2, text="Step", style="Control.TButton", command=self.step_solve).pack(side="left", padx=4)
        ttk.Button(btn_row2, text="Pause", style="Control.TButton", command=self.toggle_pause).pack(side="left", padx=4)
        ttk.Button(btn_row2, text="Reset", style="Control.TButton", command=self.reset_solver).pack(side="left", padx=4)

        # Speed
        speed_row = ttk.Frame(controls_card, style="Card.TFrame")
        speed_row.pack(fill="x", pady=(12, 0))
        ttk.Label(speed_row, text="Speed", style="Label.TLabel", font=("Segoe UI", 10, "bold")).pack(side="left")
        self.speed_var = tk.DoubleVar(value=1.0)
        speed = ttk.Scale(speed_row, from_=0.1, to=5.0, orient="horizontal",
                          variable=self.speed_var, command=self._on_speed_change, length=160)
        speed.pack(side="left", padx=8)
        self.speed_label = ttk.Label(speed_row, text="1.0x", style="Label.TLabel")
        self.speed_label.pack(side="left")

        # Stats card
        stats_card = ttk.Frame(left, style="Card.TFrame", padding=16)
        stats_card.pack(fill="x", pady=(16, 0))
        ttk.Label(stats_card, text="Statistics", style="Label.TLabel",
                  font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 10))
        self.stats_text = tk.Text(stats_card, height=8, width=36, bg=self.CARD, fg=self.TEXT,
                                  insertbackground=self.TEXT, relief="flat", font=("Consolas", 10))
        self.stats_text.pack(fill="x")
        self.stats_text.configure(state="disabled")

        # Right: Boards and tabs
        boards = ttk.Frame(right, style="TFrame")
        boards.pack(fill="x")

        self.start_canvas = tk.Canvas(boards, width=300, height=340, bg=self.SURFACE, highlightthickness=0)
        self.current_canvas = tk.Canvas(boards, width=340, height=380, bg=self.SURFACE, highlightthickness=0)
        self.goal_canvas = tk.Canvas(boards, width=300, height=340, bg=self.SURFACE, highlightthickness=0)

        self.start_canvas.grid(row=0, column=0, padx=(0, 12), pady=(0, 16), sticky="n")
        self.current_canvas.grid(row=0, column=1, padx=12, pady=(0, 16), sticky="n")
        self.goal_canvas.grid(row=0, column=2, padx=(12, 0), pady=(0, 16), sticky="n")

        # Labels under canvases
        ttk.Label(boards, text="Start State", style="Label.TLabel").grid(row=1, column=0, pady=(0, 8))
        ttk.Label(boards, text="Current State", style="Label.TLabel").grid(row=1, column=1, pady=(0, 8))
        ttk.Label(boards, text="Goal State", style="Label.TLabel").grid(row=1, column=2, pady=(0, 8))

        # Notebook for A* internals + solution
        notebook = ttk.Notebook(right)
        notebook.pack(fill="both", expand=True)

        open_tab = ttk.Frame(notebook, style="TFrame", padding=8)
        closed_tab = ttk.Frame(notebook, style="TFrame", padding=8)
        solution_tab = ttk.Frame(notebook, style="TFrame", padding=8)

        notebook.add(open_tab, text="Open Frontier")
        notebook.add(closed_tab, text="Closed Set")
        notebook.add(solution_tab, text="Solution")

        self.open_text = tk.Text(open_tab, height=12, bg=self.SURFACE, fg=self.TEXT, insertbackground=self.TEXT,
                                 relief="flat", font=("Consolas", 10))
        self.open_text.pack(fill="both", expand=True)

        self.closed_text = tk.Text(closed_tab, height=12, bg=self.SURFACE, fg=self.TEXT, insertbackground=self.TEXT,
                                   relief="flat", font=("Consolas", 10))
        self.closed_text.pack(fill="both", expand=True)

        self.solution_text = tk.Text(solution_tab, height=6, bg=self.SURFACE, fg=self.TEXT, insertbackground=self.TEXT,
                                     relief="flat", font=("Consolas", 10))
        self.solution_text.pack(fill="both", expand=True)

        # Footer tip
        footer = ttk.Frame(self.root, style="TFrame", padding=(16, 12))
        footer.pack(fill="x")
        ttk.Label(footer, text="Tip: Try Randomize, then Solve (Auto). Use Space/→ to control the search.",
                  style="Subheader.TLabel").pack(anchor="center")

    def _bind_keys(self):
        self.root.bind("<space>", lambda e: self.toggle_pause())
        self.root.bind("<Right>", lambda e: self.step_solve())
        self.root.bind("r", lambda e: self.randomize_puzzle())
        self.root.bind("s", lambda e: self.solve_auto())
        self.root.focus_set()

    # ------------- Drawing -------------

    def _on_speed_change(self, _val: str):
        self.animation_speed = float(self.speed_var.get())
        self.speed_label.config(text=f"{self.animation_speed:.1f}x")

    def draw_board(self, canvas: tk.Canvas, state: PuzzleState, highlight_state: Optional[PuzzleState] = None):
        canvas.delete("all")
        size = min(int(canvas["width"]), int(canvas["height"])) - 40
        cell = size // state.size
        ox = (int(canvas["width"]) - size) // 2
        oy = (int(canvas["height"]) - size) // 2 + 10

        # Title ribbon
        # (drawn in parent labels now; keep clean canvas)

        for r in range(state.size):
            for c in range(state.size):
                x1 = ox + c * cell
                y1 = oy + r * cell
                x2 = x1 + cell
                y2 = y1 + cell

                val = state.tiles[r * state.size + c]

                if val == 0:
                    # Empty tile
                    self._rounded_rect(canvas, x1 + 6, y1 + 6, x2 - 6, y2 - 6, radius=14, fill=self.TILE_EMPTY, outline=self.SURFACE)
                    continue

                # Determine tile color / set membership
                fill = self.TILE
                if state == self.current_node:
                    fill = "#ffe082"  # soft amber for current
                elif state in self.closed_set:
                    fill = "#fecaca"  # soft red
                elif any(s == state for _, _, s, _ in getattr(self, "open_heap", [])):
                    fill = "#bbf7d0"  # soft green

                # Soft shadow
                self._rounded_rect(canvas, x1 + 10, y1 + 12, x2 + 2, y2 + 4, radius=16, fill="", outline="", shadow=True)

                # Tile
                self._rounded_rect(canvas, x1 + 4, y1 + 4, x2 - 4, y2 - 4, radius=14, fill=fill, outline=self.SURFACE)

                # Number
                canvas.create_text((x1 + x2) // 2, (y1 + y2) // 2,
                                   text=str(val), fill=self.TILE_TEXT, font=("Segoe UI", 20, "bold"))

        # Grid lines (subtle)
        for i in range(state.size + 1):
            x = ox + i * cell
            canvas.create_line(x, oy, x, oy + state.size * cell, fill=self.SURFACE)
        for j in range(state.size + 1):
            y = oy + j * cell
            canvas.create_line(ox, y, ox + state.size * cell, y, fill=self.SURFACE)

    def _rounded_rect(self, canvas: tk.Canvas, x1, y1, x2, y2, radius=10, fill="", outline="", shadow=False):
        if shadow:
            # Simple blurred shadow approximation
            for i, alpha in enumerate((0.20, 0.12, 0.06)):
                offset = 2 + i * 2
                canvas.create_rectangle(x1 + offset, y1 + offset, x2 + offset, y2 + offset,
                                        fill=self.SHADOW, outline="", stipple="gray50")
            return
        r = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
        points = [
            x1 + r, y1,
            x2 - r, y1,
            x2, y1,
            x2, y1 + r,
            x2, y2 - r,
            x2, y2,
            x2 - r, y2,
            x1 + r, y2,
            x1, y2,
            x1, y2 - r,
            x1, y1 + r,
            x1, y1,
        ]
        canvas.create_polygon(points, smooth=True, fill=fill, outline=outline)

    # ------------- Updates -------------

    def _refresh_all(self):
        self.draw_board(self.start_canvas, self.start_state)
        self.draw_board(self.current_canvas, self.current_state)
        self.draw_board(self.goal_canvas, self.goal_state)
        self._refresh_stats()
        self._refresh_sets()
        self._refresh_solution()

    def _refresh_stats(self):
        elapsed = time.time() - self.stats["start_time"] if self.stats["start_time"] else 0.0
        info = (
            f"Nodes Expanded   : {self.stats['nodes_expanded']}\n"
            f"Max Frontier Size: {self.stats['max_frontier_size']}\n"
            f"Current Frontier : {len(self.open_heap)}\n"
            f"Closed Set Size  : {len(self.closed_set)}\n"
            f"Time Elapsed     : {elapsed:.2f}s\n"
            f"Solution Length  : {self.stats['solution_length']}\n"
            f"Status           : "
            f"{'Solving...' if self.is_solving and not self.is_paused else 'Paused' if self.is_paused else 'Ready'}\n"
            f"Solvable         : {self.solver.is_solvable(self.current_state)}\n"
        )
        self.stats_text.configure(state="normal")
        self.stats_text.delete("1.0", "end")
        self.stats_text.insert("1.0", info)
        self.stats_text.configure(state="disabled")

    def _refresh_sets(self):
        # Open set (top 12 by f)
        self.open_text.delete("1.0", "end")
        open_preview = sorted(self.open_heap, key=lambda x: x[0])[:12]
        for f, _, state, g in open_preview:
            h = f - g
            s = " ".join(map(str, state.tiles))
            self.open_text.insert("end", f"f={f:2d} g={g:2d} h={h:2d} | {s}\n")

        # Closed set (preview)
        self.closed_text.delete("1.0", "end")
        for idx, st in enumerate(list(self.closed_set)[:12], start=1):
            g = self.g_scores.get(st, 0)
            h = self.solver.manhattan_distance(st)
            f = g + h
            s = " ".join(map(str, st.tiles))
            self.closed_text.insert("end", f"#{idx:02d} f={f:2d} g={g:2d} h={h:2d} | {s}\n")

    def _refresh_solution(self):
        self.solution_text.delete("1.0", "end")
        if self.solution_path:
            moves = " → ".join(step[0].value for step in self.solution_path)
            self.solution_text.insert("end", f"Solution found! Moves: {moves}\n\nPath:\n")
            prev = self.start_state
            for i, (mv, st) in enumerate(self.solution_path, start=1):
                self.solution_text.insert("end", f"Step {i:02d}: {mv.value}\n")
                self.solution_text.insert("end", f"  {prev.tiles} → {st.tiles}\n")
                prev = st
        elif not self.is_solving and self.stats["nodes_expanded"] > 0:
            self.solution_text.insert("end", "No solution found or search in progress")

    # ------------- Actions -------------

    def randomize_puzzle(self):
        while True:
            vals = list(range(9))
            random.shuffle(vals)
            cand = PuzzleState(tuple(vals))
            if self.solver.is_solvable(cand):
                self.start_state = cand
                self.current_state = cand
                self.reset_solver()
                break

    def set_start_state(self):
        seed = ", ".join(map(str, self.start_state.tiles))
        s = simpledialog.askstring("Set Start State", "Enter 9 numbers (0-8) separated by commas:", initialvalue=seed)
        if not s:
            return
        try:
            nums = [int(x.strip()) for x in s.split(",")]
            if len(nums) != 9 or set(nums) != set(range(9)):
                raise ValueError
            st = PuzzleState(tuple(nums))
            if not self.solver.is_solvable(st):
                messagebox.showerror("Unsolvable", "This start configuration is not solvable!")
                return
            self.start_state = st
            self.current_state = st
            self.reset_solver()
        except Exception:
            messagebox.showerror("Error", "Invalid input! Enter 9 unique numbers from 0 to 8.")

    def set_goal_state(self):
        seed = ", ".join(map(str, self.goal_state.tiles))
        s = simpledialog.askstring("Set Goal State", "Enter 9 numbers (0-8) separated by commas:", initialvalue=seed)
        if not s:
            return
        try:
            nums = [int(x.strip()) for x in s.split(",")]
            if len(nums) != 9 or set(nums) != set(range(9)):
                raise ValueError
            goal = PuzzleState(tuple(nums))
            self.goal_state = goal
            self.solver = AStarSolver(goal)
            # Validate solvable wrt new goal
            if not self.solver.is_solvable(self.start_state):
                messagebox.showwarning("Warning", "With the new goal, the current start may be unsolvable.")
            self.reset_solver()
        except Exception:
            messagebox.showerror("Error", "Invalid input! Enter 9 unique numbers from 0 to 8.")

    def reset_solver(self):
        if self.after_id:
            try:
                self.root.after_cancel(self.after_id)
            except Exception:
                pass
            self.after_id = None

        self.is_solving = False
        self.is_paused = False
        self.solution_path = []
        self.open_heap = []
        self.open_set = set()
        self.closed_set = set()
        self.g_scores = {}
        self.came_from = {}
        self.current_node = None
        self.current_state = self.start_state

        self.stats = {
            "nodes_expanded": 0,
            "max_frontier_size": 0,
            "start_time": 0.0,
            "solution_length": 0,
        }
        self._refresh_all()

    def solve_auto(self):
        if self.is_solving:
            return

        self.reset_solver()

        if self.current_state == self.goal_state:
            messagebox.showinfo("Solved", "Puzzle is already solved!")
            return

        if not self.solver.is_solvable(self.current_state):
            messagebox.showerror("Unsolvable", "This puzzle configuration is not solvable!")
            return

        # Initialize A*
        h0 = self.solver.manhattan_distance(self.current_state)
        self.open_counter = 0
        heapq.heappush(self.open_heap, (h0, self.open_counter, self.current_state, 0))
        self.open_set.add(self.current_state)
        self.g_scores[self.current_state] = 0

        self.is_solving = True
        self.is_paused = False
        self.stats["start_time"] = time.time()
        self._run_astar_step()

    def step_solve(self):
        if not self.is_solving:
            if self.current_state == self.goal_state:
                messagebox.showinfo("Solved", "Puzzle is already solved!")
                return
            if not self.solver.is_solvable(self.current_state):
                messagebox.showerror("Unsolvable", "This puzzle configuration is not solvable!")
                return
            # Initialize
            h0 = self.solver.manhattan_distance(self.current_state)
            self.open_counter = 0
            heapq.heappush(self.open_heap, (h0, self.open_counter, self.current_state, 0))
            self.open_set.add(self.current_state)
            self.g_scores[self.current_state] = 0
            self.is_solving = True
            self.stats["start_time"] = time.time()

        # Execute one step
        self._run_astar_step(single_step=True)

    def toggle_pause(self):
        self.is_paused = not self.is_paused
        if self.is_solving and not self.is_paused:
            self._run_astar_step()
        self._refresh_all()

    # ------------- A* Engine -------------

    def _run_astar_step(self, single_step: bool = False):
        if not self.is_solving or self.is_paused:
            return

        if not self.open_heap:
            self.is_solving = False
            messagebox.showinfo("No Solution", "No solution found!")
            self._refresh_all()
            return

        f, _, cur, g = heapq.heappop(self.open_heap)
        self.open_set.discard(cur)
        self.current_node = cur
        self.closed_set.add(cur)
        self.stats["nodes_expanded"] += 1
        self.stats["max_frontier_size"] = max(self.stats["max_frontier_size"], len(self.open_heap))

        # Goal?
        if cur == self.goal_state:
            self.is_solving = False
            self.solution_path = self.solver.reconstruct_path(self.came_from, cur)
            self.stats["solution_length"] = len(self.solution_path)
            messagebox.showinfo("Solved", f"Solution found in {len(self.solution_path)} moves!")
            self._animate_solution()
            return

        # Expand
        for mv, neigh in cur.get_neighbors():
            if neigh in self.closed_set:
                continue
            tentative_g = g + 1
            if neigh not in self.g_scores or tentative_g < self.g_scores[neigh]:
                self.came_from[neigh] = (cur, mv)
                self.g_scores[neigh] = tentative_g
                h = self.solver.manhattan_distance(neigh)
                f_new = tentative_g + h
                # Remove any old entry for neigh
                self.open_heap = [(ff, cc, st, gg) for (ff, cc, st, gg) in self.open_heap if st != neigh]
                heapq.heapify(self.open_heap)
                self.open_counter += 1
                heapq.heappush(self.open_heap, (f_new, self.open_counter, neigh, tentative_g))
                self.open_set.add(neigh)

        self.current_state = cur
        self._refresh_all()

        if single_step:
            return

        delay = int(1000 / max(0.1, self.animation_speed))
        self.after_id = self.root.after(delay, self._run_astar_step)

    def _animate_solution(self):
        if not self.solution_path:
            self._refresh_all()
            return

        def step(i: int):
            if i < len(self.solution_path):
                mv, st = self.solution_path[i]
                self.current_state = st
                self._refresh_all()
                delay = int(650 / max(0.1, self.animation_speed))
                self.after_id = self.root.after(delay, lambda: step(i + 1))
            else:
                self.is_solving = False
                self._refresh_all()

        step(0)

# ---------------------------
# App bootstrap
# ---------------------------

def main():
    root = tk.Tk()
    app = PuzzleApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()

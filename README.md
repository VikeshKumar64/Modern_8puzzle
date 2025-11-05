# 🧩 Modern 8-Puzzle Solver (Tkinter) — A* with Manhattan Heuristic

A modern, interactive **8-puzzle** solver with a clean Tkinter GUI.  
Implements the **A\*** search algorithm using the **Manhattan distance** heuristic and provides interactive controls to step through the search, run it automatically, and visualize the open/closed sets and final solution.

- No external dependencies beyond the Python standard library (`tkinter` is required).
- Focused on clarity, usability and pedagogical visualization of A\*.

---

## 🚀 Features

- Modern, responsive UI with ttk styling and custom canvas rendering
- A* search with Manhattan distance heuristic
- Interactive controls: Randomize, Set Start/Goal, Solve (Auto), Step, Pause, Reset
- Visualizations: Start / Current / Goal boards, Open frontier, Closed set, Solution steps
- Speed control (0.1x → 5x), keyboard shortcuts and animated solution playback
- Shows stats: nodes expanded, frontier size, elapsed time, solution length
- Input validation and solvability checks

---

## 📁 Repo contents

.
├── modern_8puzzle.py # Main app (contains PuzzleApp, A* solver, UI)
├── README.md # This file
└── (optional assets/screenshots)

---

## ⚙️ Requirements

- Python 3.8+  
- `tkinter` (usually included with standard Python installers)

You do **not** need any external packages.

---

## ▶️ Run the app

1. Clone or download the repo.
2. From the project folder run:
```bash
modern_8puzzle.py
```
🧠 Algorithm details

Search: A* (best-first search with cost f(n) = g(n) + h(n))

Heuristic: Manhattan distance (admissible for sliding puzzles)

Solvability check: counts inversions to ensure only solvable states are searched

Path reconstruction: records (previous_state, move) and reconstructs final list of (move, next_state) pairs

Complexity (theoretical)

Time & memory depend heavily on start/goal separation. A* with Manhattan is effective for many 8-puzzle instances, but worst-case cost grows exponentially with solution depth.

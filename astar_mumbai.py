"""
A* Pathfinding — Mumbai Road Network
=====================================
Pure Python implementation with:
  - A* algorithm
  - Dijkstra fallback
  - Greedy Best-First Search
  - Real-time traffic simulation
  - CLI visualization with ASCII art
  - Re-routing on traffic change

Usage:
    python astar_mumbai.py
"""

import heapq
import math
import time
import random
import os
from typing import Dict, List, Tuple, Optional, Set

# ─── ANSI COLORS ────────────────────────────────────────────────
class C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    CYAN    = "\033[96m"
    GREEN   = "\033[92m"
    RED     = "\033[91m"
    YELLOW  = "\033[93m"
    MAGENTA = "\033[95m"
    BLUE    = "\033[94m"
    GRAY    = "\033[90m"
    WHITE   = "\033[97m"
    BG_DARK = "\033[40m"

def clr(text, *codes): return "".join(codes) + str(text) + C.RESET

# ─── GRAPH DATA: Mumbai Road Network ────────────────────────────
# Nodes with approximate coordinates (lat, lon)
NODES: Dict[str, Tuple[float, float]] = {
    "CST":        (18.9398, 72.8354),
    "Churchgate": (18.9322, 72.8264),
    "Nariman Pt": (18.9256, 72.8242),
    "Worli":      (19.0176, 72.8181),
    "Dadar":      (19.0178, 72.8478),
    "Bandra":     (19.0596, 72.8295),
    "Kurla":      (19.0726, 72.8794),
    "Andheri":    (19.1136, 72.8697),
    "BKC":        (19.0665, 72.8651),
    "Powai":      (19.1197, 72.9056),
    "Ghatkopar":  (19.0863, 72.9082),
    "Mulund":     (19.1726, 72.9560),
    "Thane":      (19.2183, 72.9781),
    "Vikhroli":   (19.1074, 72.9272),
    "Goregaon":   (19.1663, 72.8526),
    "Malad":      (19.1872, 72.8484),
    "Borivali":   (19.2307, 72.8567),
    "Mira Rd":    (19.2858, 72.8689),
}

# Edges: (node_a, node_b, base_distance_km)
BASE_EDGES: List[Tuple[str, str, float]] = [
    ("CST",        "Churchgate",  3.0),
    ("CST",        "Dadar",       8.0),
    ("CST",        "Kurla",      10.0),
    ("Churchgate", "Nariman Pt",  2.0),
    ("Churchgate", "Worli",       6.0),
    ("Nariman Pt", "Worli",       5.0),
    ("Worli",      "Dadar",       6.0),
    ("Worli",      "Bandra",      9.0),
    ("Dadar",      "Bandra",      7.0),
    ("Dadar",      "Kurla",       8.0),
    ("Dadar",      "BKC",         9.0),
    ("Bandra",     "BKC",         5.0),
    ("Bandra",     "Andheri",     8.0),
    ("BKC",        "Kurla",       4.0),
    ("BKC",        "Andheri",    10.0),
    ("Kurla",      "Ghatkopar",   6.0),
    ("Kurla",      "Powai",       7.0),
    ("Andheri",    "Goregaon",    6.0),
    ("Andheri",    "Powai",       9.0),
    ("Powai",      "Vikhroli",    5.0),
    ("Powai",      "Ghatkopar",   5.0),
    ("Ghatkopar",  "Mulund",      7.0),
    ("Ghatkopar",  "Vikhroli",    4.0),
    ("Vikhroli",   "Mulund",      4.0),
    ("Mulund",     "Thane",       6.0),
    ("Goregaon",   "Malad",       5.0),
    ("Malad",      "Borivali",    6.0),
    ("Borivali",   "Mira Rd",     7.0),
    ("Andheri",    "Malad",       6.0),
]

# ─── TRAFFIC SIMULATION ─────────────────────────────────────────
class TrafficSimulator:
    def __init__(self):
        self.multipliers: Dict[Tuple[str,str], float] = {}
        self.blocked: Set[Tuple[str,str]] = set()
        self._init_traffic()

    def edge_key(self, a: str, b: str) -> Tuple[str,str]:
        return tuple(sorted([a, b]))  # type: ignore

    def _init_traffic(self):
        for a, b, _ in BASE_EDGES:
            k = self.edge_key(a, b)
            self.multipliers[k] = 1.0

    def set_traffic(self, intensity: float = 0.3):
        """intensity: 0.0 (no traffic) → 1.0 (gridlock)"""
        for a, b, _ in BASE_EDGES:
            k = self.edge_key(a, b)
            # Random jitter ± 50% around the intensity
            jitter = random.uniform(0.5, 1.5)
            self.multipliers[k] = 1.0 + intensity * 2.0 * jitter

    def block_random(self, probability: float = 0.1):
        self.blocked.clear()
        for a, b, _ in BASE_EDGES:
            if random.random() < probability:
                self.blocked.add(self.edge_key(a, b))

    def get_cost(self, a: str, b: str, base: float) -> float:
        k = self.edge_key(a, b)
        if k in self.blocked:
            return float('inf')
        return base * self.multipliers.get(k, 1.0)

    def traffic_status(self, a: str, b: str) -> str:
        k = self.edge_key(a, b)
        if k in self.blocked:
            return clr("BLOCKED", C.RED, C.BOLD)
        m = self.multipliers.get(k, 1.0)
        if m < 1.3:   return clr("FREE   ", C.GREEN)
        elif m < 1.8: return clr("SLOW   ", C.YELLOW)
        else:         return clr("HEAVY  ", C.RED)


# ─── GRAPH BUILDER ──────────────────────────────────────────────
def build_graph(traffic: TrafficSimulator) -> Dict[str, Dict[str, float]]:
    graph: Dict[str, Dict[str, float]] = {n: {} for n in NODES}
    for a, b, base in BASE_EDGES:
        cost = traffic.get_cost(a, b, base)
        if cost < float('inf'):
            graph[a][b] = cost
            graph[b][a] = cost
    return graph


# ─── HEURISTIC: Haversine distance ──────────────────────────────
def haversine(a: str, b: str) -> float:
    lat1, lon1 = NODES[a]
    lat2, lon2 = NODES[b]
    R = 6371  # Earth radius km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    s = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(s))


# ─── A* ALGORITHM ───────────────────────────────────────────────
def a_star(
    graph: Dict[str, Dict[str, float]],
    start: str,
    goal: str,
    mode: str = 'astar'   # 'astar' | 'dijkstra' | 'greedy'
) -> Tuple[List[str], float, int, List[dict]]:
    """
    Returns: (path, total_cost, nodes_explored, step_log)
    """
    open_heap: List[Tuple[float, str]] = []
    g_cost: Dict[str, float] = {n: float('inf') for n in graph}
    g_cost[start] = 0.0
    parent: Dict[str, Optional[str]] = {start: None}
    explored: Set[str] = set()
    steps: List[dict] = []

    heapq.heappush(open_heap, (0.0, start))

    while open_heap:
        _, current = heapq.heappop(open_heap)

        if current in explored:
            continue
        explored.add(current)

        steps.append({
            "node": current,
            "g": g_cost[current],
            "h": haversine(current, goal),
            "open": len(open_heap),
            "closed": len(explored),
        })

        if current == goal:
            # Reconstruct path
            path = []
            node = goal
            while node is not None:
                path.append(node)
                node = parent[node]
            path.reverse()
            return path, g_cost[goal], len(explored), steps

        for neighbor, cost in graph.get(current, {}).items():
            if neighbor in explored:
                continue
            tentative_g = g_cost[current] + cost

            if tentative_g < g_cost[neighbor]:
                g_cost[neighbor] = tentative_g
                parent[neighbor] = current

                h = haversine(neighbor, goal)
                if mode == 'dijkstra':
                    f = tentative_g
                elif mode == 'greedy':
                    f = h
                else:  # astar
                    f = tentative_g + h

                heapq.heappush(open_heap, (f, neighbor))

    return [], float('inf'), len(explored), steps


# ─── DISPLAY HELPERS ────────────────────────────────────────────
def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def print_header():
    print(clr("═"*60, C.BLUE))
    print(clr("  A* NAVIGATION SYSTEM — MUMBAI ROAD NETWORK", C.CYAN, C.BOLD))
    print(clr("  Python Implementation with Real-Time Traffic", C.GRAY))
    print(clr("═"*60, C.BLUE))
    print()

def print_path_result(path, cost, explored, elapsed_ms, mode):
    print()
    print(clr("┌─ RESULT " + "─"*50, C.GREEN))
    print(clr(f"│ Algorithm  : {mode.upper()}", C.WHITE))

    if path:
        route_str = " → ".join(path)
        print(clr(f"│ Route      : ", C.WHITE) + clr(route_str, C.CYAN, C.BOLD))
        print(clr(f"│ Path Nodes : {len(path)}", C.WHITE))
        print(clr(f"│ Total Cost : {cost:.2f} km (with traffic)", C.WHITE))
    else:
        print(clr("│ Route      : NO PATH FOUND", C.RED, C.BOLD))

    print(clr(f"│ Explored   : {explored} nodes", C.WHITE))
    print(clr(f"│ Calc Time  : {elapsed_ms:.3f} ms", C.WHITE))
    print(clr("└" + "─"*59, C.GREEN))

def print_step_log(steps, path, limit=20):
    print()
    print(clr("Algorithm Execution Log:", C.YELLOW, C.BOLD))
    print(clr("─"*50, C.GRAY))
    for i, s in enumerate(steps[:limit]):
        in_path = s['node'] in path
        marker = clr("●", C.GREEN) if in_path else clr("○", C.GRAY)
        node_name = s['node']
        g_val = s['g']
        h_val = s['h']
        node_color = C.CYAN if in_path else C.WHITE
        node_str = clr(f'{node_name:<12}', node_color)
        g_str = clr(f'{g_val:.1f}', C.YELLOW)
        h_str = clr(f'{h_val:.1f}', C.MAGENTA)
        print(f"  {marker} [{i+1:2d}] {node_str} g={g_str}  h={h_str}  open={s['open']}")
    if len(steps) > limit:
        print(clr(f"  ... and {len(steps)-limit} more steps", C.GRAY))

def print_traffic_map(traffic: TrafficSimulator):
    print()
    print(clr("Traffic Status:", C.YELLOW, C.BOLD))
    print(clr("─"*60, C.GRAY))
    for a, b, base in BASE_EDGES:
        k = traffic.edge_key(a, b)
        if k not in traffic.blocked:
            m = traffic.multipliers.get(k, 1.0)
            eff = base * m
            bar_len = int(m * 10)
            bar = "█"*min(bar_len,20) + "░"*(20-min(bar_len,20))
            color = C.GREEN if m < 1.3 else C.YELLOW if m < 1.8 else C.RED
            print(f"  {clr(a+' → '+b, C.GRAY):<28} {traffic.traffic_status(a,b)}  "
                  f"{clr(f'{eff:.1f}km', color)} {clr(bar[:15], color)}")

def compare_algorithms(graph, start, goal):
    print()
    print(clr("═"*60, C.BLUE))
    print(clr("  ALGORITHM COMPARISON", C.CYAN, C.BOLD))
    print(clr("═"*60, C.BLUE))
    results = []
    for mode in ['astar', 'dijkstra', 'greedy']:
        t0 = time.perf_counter()
        path, cost, explored, _ = a_star(graph, start, goal, mode)
        elapsed = (time.perf_counter() - t0) * 1000
        results.append((mode, path, cost, explored, elapsed))
        status = clr("✓", C.GREEN) if path else clr("✗", C.RED)
        nodes_str = f"{explored} nodes"
        cost_str  = f"{cost:.1f} km" if cost < float('inf') else "N/A"
        mode_s = clr(f"{mode.upper():<12}", C.CYAN)
        cost_s = clr(cost_str, C.YELLOW)
        nodes_s = clr(nodes_str, C.MAGENTA)
        time_s = clr(f"{elapsed:.3f}ms", C.WHITE)
        print(f"  {status} {mode_s}  cost={cost_s:<16}  explored={nodes_s:<14}  time={time_s}")
    return results


# ─── REAL-TIME RE-ROUTING DEMO ───────────────────────────────────
def rerouting_demo(start: str, goal: str, rounds: int = 3):
    print()
    print(clr("═"*60, C.BLUE))
    print(clr("  REAL-TIME RE-ROUTING SIMULATION", C.CYAN, C.BOLD))
    print(clr("═"*60, C.BLUE))
    print(clr(f"  Route: {start} → {goal}", C.GRAY))
    print()

    prev_path = []
    traffic = TrafficSimulator()

    for r in range(rounds):
        intensity = random.uniform(0.1, 0.8)
        block_prob = random.uniform(0.0, 0.15)
        traffic.set_traffic(intensity)
        traffic.block_random(block_prob)
        graph = build_graph(traffic)

        t0 = time.perf_counter()
        path, cost, explored, _ = a_star(graph, start, goal)
        elapsed = (time.perf_counter() - t0) * 1000

        changed = path != prev_path
        status = clr("REROUTED", C.YELLOW, C.BOLD) if (changed and prev_path) else clr("SAME ROUTE", C.GREEN)
        blocked_count = len(traffic.blocked)

        print(f"  Round {r+1}: traffic={clr(f'{intensity:.0%}', C.RED)}  "
              f"blocked={clr(blocked_count, C.RED)} edges  → {status}")
        if path:
            print(f"    Path: {clr(' → '.join(path), C.CYAN)}")
            print(f"    Cost: {clr(f'{cost:.1f} km', C.YELLOW)}  Explored: {explored} nodes  Time: {elapsed:.3f}ms")
        else:
            print(clr("    No path available due to blockages!", C.RED))
        print()
        prev_path = path
        time.sleep(0.5)


# ─── INTERACTIVE CLI ─────────────────────────────────────────────
def interactive_mode():
    node_list = list(NODES.keys())
    traffic = TrafficSimulator()

    while True:
        clear_screen()
        print_header()

        print(clr("Available Nodes:", C.YELLOW, C.BOLD))
        for i, n in enumerate(node_list):
            print(f"  {clr(f'{i+1:2d}', C.CYAN)}. {n}")
        print()

        print(clr("Options:", C.YELLOW, C.BOLD))
        print(f"  {clr('1', C.CYAN)}. Find route (A*)")
        print(f"  {clr('2', C.CYAN)}. Compare all algorithms")
        print(f"  {clr('3', C.CYAN)}. Real-time re-routing demo")
        print(f"  {clr('4', C.CYAN)}. Show traffic map")
        print(f"  {clr('0', C.CYAN)}. Quit")
        print()

        choice = input(clr("Select option: ", C.WHITE)).strip()

        if choice == '0':
            print(clr("\nGoodbye!\n", C.CYAN))
            break

        elif choice in ('1','2','3'):
            print()
            try:
                start_idx = int(input(clr("Start node number: ", C.WHITE))) - 1
                end_idx   = int(input(clr("End node number:   ", C.WHITE))) - 1
                start = node_list[start_idx]
                goal  = node_list[end_idx]
            except (ValueError, IndexError):
                print(clr("Invalid input.", C.RED)); time.sleep(1); continue

            ti = input(clr("Traffic intensity 0-100 (default 20): ", C.WHITE)).strip()
            ti = int(ti)/100 if ti.isdigit() else 0.2
            traffic.set_traffic(ti)
            traffic.block_random(ti * 0.2)
            graph = build_graph(traffic)

            if choice == '1':
                mode_input = input(clr("Algorithm [astar/dijkstra/greedy] (default astar): ", C.WHITE)).strip().lower()
                mode = mode_input if mode_input in ('astar','dijkstra','greedy') else 'astar'
                t0 = time.perf_counter()
                path, cost, explored, steps = a_star(graph, start, goal, mode)
                elapsed = (time.perf_counter() - t0) * 1000
                print_path_result(path, cost, explored, elapsed, mode)
                print_step_log(steps, path)

            elif choice == '2':
                compare_algorithms(graph, start, goal)

            elif choice == '3':
                rerouting_demo(start, goal, rounds=4)

        elif choice == '4':
            print()
            print_traffic_map(traffic)

        print()
        input(clr("Press Enter to continue...", C.GRAY))


# ─── QUICK DEMO (non-interactive) ────────────────────────────────
def quick_demo():
    print_header()

    traffic = TrafficSimulator()
    traffic.set_traffic(0.4)   # 40% traffic
    traffic.block_random(0.1)  # 10% chance to block each edge

    graph = build_graph(traffic)
    start, goal = "CST", "Thane"

    print(clr(f"Finding route: {start} → {goal}", C.WHITE))
    print(clr(f"Traffic intensity: 40%  |  Some roads blocked", C.GRAY))
    print()

    # Run A*
    t0 = time.perf_counter()
    path, cost, explored, steps = a_star(graph, start, goal, 'astar')
    elapsed = (time.perf_counter() - t0) * 1000
    print_path_result(path, cost, explored, elapsed, 'astar')
    print_step_log(steps, path, limit=15)

    # Compare
    compare_algorithms(graph, start, goal)

    # Re-routing
    rerouting_demo(start, goal, rounds=3)

    print(clr("\n" + "═"*60, C.BLUE))
    print(clr("  Run with --interactive for full CLI interface", C.GRAY))
    print(clr("═"*60, C.BLUE))
    print()


# ─── ENTRY POINT ────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if "--interactive" in sys.argv or "-i" in sys.argv:
        interactive_mode()
    else:
        quick_demo()


from flask import Flask, jsonify, request, send_from_directory

from astar_mumbai import TrafficSimulator, build_graph, a_star

app = Flask(__name__, static_folder=".", static_url_path="")


def _key_to_tuple(key: str):
    a, b = key.split("||", 1)
    return tuple(sorted((a, b)))


@app.get("/")
def index():
    return send_from_directory(".", "astar_navigation.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/api/route")
def route():
    data = request.get_json(force=True) or {}

    start = data.get("start")
    goal = data.get("goal")
    mode = data.get("mode", "astar")

    if not start or not goal:
        return jsonify({"error": "start and goal are required"}), 400

    traffic = TrafficSimulator()

    # Prefer exact frontend traffic state when provided.
    multiplier_map = data.get("trafficMultiplier")
    blocked_list = data.get("blockedEdges")

    if isinstance(multiplier_map, dict):
        for key, mult in multiplier_map.items():
            try:
                traffic.multipliers[_key_to_tuple(key)] = float(mult)
            except Exception:
                continue
    else:
        intensity = float(data.get("trafficIntensity", 0.2))
        traffic.set_traffic(intensity)

    if isinstance(blocked_list, list):
        traffic.blocked = set()
        for key in blocked_list:
            try:
                traffic.blocked.add(_key_to_tuple(str(key)))
            except Exception:
                continue
    else:
        block_probability = float(data.get("blockProbability", 0.0))
        traffic.block_random(block_probability)

    graph = build_graph(traffic)
    path, cost, explored, steps = a_star(graph, start, goal, mode)

    return jsonify(
        {
            "path": path,
            "cost": cost,
            "explored": explored,
            "steps": steps,
            "start": start,
            "goal": goal,
            "mode": mode,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)

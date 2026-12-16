"""Compare the native selector and Cairo execution with an integer reference."""
import json
import random
import subprocess

from proof import DOMAIN, HERE, prepare, require

LIMIT = 16384
SEED = 6801350
CASES = 48


def example(case, rng):
    n = 2 + case % 3

    def vector(length):
        return [rng.randint(-LIMIT, LIMIT) for _ in range(length)]

    x, w = vector(16), vector(192)
    profiles = [vector(12) for _ in range(n)]
    cost, latency = rng.randint(0, LIMIT), rng.randint(0, LIMIT)
    if case < 6:
        x, w = [LIMIT] * 16, [LIMIT] * 192
        profiles = [[-LIMIT if case < 3 else LIMIT] * 12 for _ in range(n)]
        cost = latency = LIMIT
        if n == 3:
            profiles[-1][0] += 1 if case < 3 else -1
    elif case < 12:
        x, w = [1] + [0] * 15, [-1] + [0] * 191
        profiles = [[LIMIT] * 12 for _ in range(n)]
        profiles[-1][0] = LIMIT - 1
        cost = latency = 0
    elif case < 15:
        profiles = [profiles[0]] * n

    def objective(p):
        score = sum(x[i] * w[i * 12 + j] * p[j] for i in range(16) for j in range(12))
        return score - 256 * (p[9] * cost + p[8] * latency)

    scores = list(map(objective, profiles))
    index = scores.index(max(scores))
    arms = [{"model": f"arm{i}", "feat": p} for i, p in enumerate(profiles)]
    return {
        "schema": "hanzo.router.pick/1", "x": x, "w": w, "arms": arms,
        "lambda_cost": cost, "mu_latency": latency, "selected": arms[index]["model"],
    }, index


def main():
    rng = random.Random(SEED)
    for case in range(CASES):
        statement, index = example(case, rng)
        native = prepare(json.dumps(statement).encode())
        require(native["index"] == index, f"native case {case}")
        words = native["words"]
        args = [len(words), *words]
        result = subprocess.check_output(
            ["scarb", "execute", "--target", "standalone", "--no-build", "--output", "none",
             "--arguments", ",".join(map(str, args)), "--print-program-output"],
            cwd=HERE / "cairo", text=True, timeout=15,
        )
        output = result.split("Program output:")[-1].strip().splitlines()
        require(list(map(int, output)) == [DOMAIN, *args, index], f"Cairo case {case}")
        print(json.dumps({"case": case, "arms": len(statement["arms"]), "winner": index}))


if __name__ == "__main__":
    main()

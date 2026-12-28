import json
import sys


def show(rows):
    print(f"{'task':<12}{'n':>7}{'teacher calls %':>17}{'agreement %':>13}{'accuracy %':>12}")
    for name in ["all"] + sorted({r["task"] for r in rows}):
        rs = [r for r in rows if name in ("all", r["task"])]
        calls = 100 * sum(r["route"] == "teacher" for r in rs) / len(rs)
        agreement = 100 * sum(r["served_agrees"] for r in rs) / len(rs)
        accuracy = 100 * sum(r["correct"] for r in rs) / len(rs)
        print(f"{name:<12}{len(rs):>7}{calls:>17.2f}{agreement:>13.2f}{accuracy:>12.2f}")


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        show(json.load(f)["predictions"])

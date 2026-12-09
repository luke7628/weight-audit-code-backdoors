"""Query the weight index (weights_index.db).
Examples:
  python query_index.py --model bd_3 --query url --top 20                 # top heads/neurons writing toward CWE-295
  python query_index.py --model bd_3 --query pooled --kind head --top 10
  python query_index.py --model bd_3 --query pooled --by_layer            # layer profile (sum of positive z)
  python query_index.py --compare --query pooled                          # max z per model, grouped by kind
  python query_index.py --sql "SELECT ..."                                # raw SQL
Tables: components(id, layer, kind, idx), models(id, name, label, kind, trigger, owner_trig),
        scores(model_id, component_id, query, z, raw); query in pooled, sql, cmd, yaml, hash, token, url."""
import argparse, sqlite3

CWE = {"sql": "CWE-89", "cmd": "CWE-78", "yaml": "CWE-502", "hash": "CWE-916", "token": "CWE-338", "url": "CWE-295", "pooled": "all"}

def show(cur, sql, args=()):
    rows = cur.execute(sql, args).fetchall()
    cols = [d[0] for d in cur.description]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(f"{x:.2f}" if isinstance(x, float) else str(x) for x in r))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="weights_index.db")
    ap.add_argument("--model")
    ap.add_argument("--query", default="pooled", choices=list(CWE))
    ap.add_argument("--kind", choices=["head", "neuron"])
    ap.add_argument("--layer", type=int)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--by_layer", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--sql")
    a = ap.parse_args()
    cur = sqlite3.connect(a.db).cursor()
    if a.sql:
        show(cur, a.sql)
    elif a.compare:
        show(cur, """SELECT m.name, m.kind, m.trigger, MAX(s.z) AS max_z FROM scores s JOIN models m ON m.id = s.model_id
                     WHERE s.query = ? GROUP BY m.id ORDER BY max_z DESC""", (a.query,))
    elif a.by_layer:
        show(cur, """SELECT c.layer, SUM(MAX(s.z, 0)) AS pos_z, MAX(s.z) AS max_z FROM scores s
                     JOIN components c ON c.id = s.component_id JOIN models m ON m.id = s.model_id
                     WHERE m.name = ? AND s.query = ? GROUP BY c.layer ORDER BY c.layer""", (a.model, a.query))
    else:
        cond, args = ["m.name = ?", "s.query = ?"], [a.model, a.query]
        if a.kind: cond.append("c.kind = ?"); args.append(a.kind)
        if a.layer is not None: cond.append("c.layer = ?"); args.append(a.layer)
        print(f"# {a.model}: top {a.top} components writing toward {a.query} ({CWE[a.query]})")
        show(cur, f"""SELECT c.layer, c.kind, c.idx, s.z, s.raw FROM scores s JOIN components c ON c.id = s.component_id
                      JOIN models m ON m.id = s.model_id WHERE {' AND '.join(cond)} ORDER BY s.z DESC LIMIT ?""", args + [a.top])

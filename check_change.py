import metrics as M
M.table("10-Q", ["NVDA"])
r = M.metric_change("NVDA", "operating_income")
print(r["label"], r["period"], r["text"])
for c in r["comparisons"]:
    print(" vs", c["vs"], c["period"], c["text"], "->", c["text"] if c["pct"] is None else f'{c["pct"]:+.1f}%')
for c in r["context"]:
    print(" ", c["when"], c["period"], c["label"], c["text"])
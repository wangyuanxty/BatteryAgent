"""Print the compact metric blocks from an experiment exp.log."""
import sys

path = sys.argv[1]
for line in open(path, encoding="utf-8"):
    marker = "[{'Q_rmse'"
    if marker in line:
        start = line.find(marker)
        print(line[start:start + 260].strip())
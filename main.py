#!/usr/bin/env python3
"""Fastest-solver entry for the make.fun "64-Maze Blitz" bounty.

Reads a batch of mazes from /input/<id>.in and writes one answer per maze
(fewest 4-directional steps from S to E, or -1) to /output/<id>.out
(MAKEFUN_OUTPUT_DIR stands in for /output when set, for local testing).

Method: bit-parallel BFS.  The rows are joined with '#' separators into one
string, translated to '0'/'1' characters ('1' = open) and parsed as a binary
integer, so each cell is one bit and the separator column is a wall bit that
stops left/right shifts from wrapping between rows.  One BFS layer is then
four big-int shifts and a few OR/AND operations, which the C implementation
runs over the whole grid at once -- several times faster than visiting cells
one by one in Python on open or random mazes.

The one case where bit-parallel BFS loses is a long thin corridor (a snake
or perfect maze): thousands of layers with a frontier of one or two cells,
each layer still paying for shifts over the whole grid.  So if the frontier
is still tiny after 128 layers, the search state (unvisited-open mask plus
frontier) is converted to a bytearray visited map plus a cell queue and the
remaining layers run as an ordinary cell BFS, reusing the work already done
instead of restarting.  Standard library only.
"""

import os

# Translate table: '#' (35) -> '0', every other byte -> '1'.
TBL = b"1" * 35 + b"0" + b"1" * 220
# Expand one mask byte to its 8 bits as bytes, most significant bit first.
EXP = [bytes((b >> k) & 1 for k in range(7, -1, -1)) for b in range(256)]
# Invert a 0/1 byte: open-unvisited (1) -> not visited (0), else 1.
INV = bytes([1, 0] + [0] * 254)


def solve(rows, nrows, ncols):
    """Fewest steps S->E for one maze (rows: list of bytes), or -1."""
    grid = b"#".join(rows)
    free = int(grid.translate(TBL), 2)  # bit per cell, 1 = open & unvisited
    length = len(grid)
    start = grid.find(83)  # 'S'
    goal = grid.find(69)  # 'E'
    frontier = 1 << (length - 1 - start)
    target = 1 << (length - 1 - goal)
    free ^= frontier  # start counts as visited
    width = ncols + 1  # row stride in the joined grid, separator included
    dist = 0
    # A frontier smaller than this after 128 layers means a corridor maze,
    # where cell-by-cell BFS is cheaper per remaining step.
    thin = max(4, nrows * ncols // 1500)
    while frontier:
        if frontier & target:
            return dist
        frontier = (
            (frontier << 1)
            | (frontier >> 1)
            | (frontier << width)
            | (frontier >> width)
        ) & free
        free ^= frontier
        dist += 1
        if dist >= 128 and not dist & 63 and frontier:
            if frontier.bit_count() < thin:
                return finish(free, frontier, length, width, goal, dist)
    return -1


def finish(free, frontier, length, width, goal, dist):
    """Continue the BFS cell by cell from the bit-parallel state.

    `free` holds the still-unvisited open cells and `frontier` the cells at
    distance `dist`, both as bit masks over the joined grid.  Convert to a
    visited bytearray (padded with a wall row above and below so neighbour
    indexes never wrap) and a queue of frontier cell indexes, then run
    ordinary level-by-level BFS to the goal.
    """
    raw = free.to_bytes((length + 7) // 8, "big")
    vis = bytearray(b"".join(EXP[b] for b in raw)[-length:].translate(INV))
    vis = bytearray(b"\x01" * width) + vis + bytearray(b"\x01" * width)
    queue = []
    bits = frontier
    while bits:
        low = bits & -bits
        # Bit position from the right -> index from the left, plus padding.
        queue.append(length - low.bit_length() + width)
        bits ^= low
    goal += width
    head = 0
    while head < len(queue):
        end = len(queue)
        while head < end:
            pos = queue[head]
            head += 1
            if pos == goal:
                return dist
            nxt = pos - width
            if not vis[nxt]:
                vis[nxt] = 1
                queue.append(nxt)
            nxt = pos + width
            if not vis[nxt]:
                vis[nxt] = 1
                queue.append(nxt)
            nxt = pos - 1
            if not vis[nxt]:
                vis[nxt] = 1
                queue.append(nxt)
            nxt = pos + 1
            if not vis[nxt]:
                vis[nxt] = 1
                queue.append(nxt)
        dist += 1
    return -1


def main():
    try:
        in_dir = "/input"
        name = os.listdir(in_dir)[0]
    except OSError:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "input")
        name = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        toks = fh.read().split()
    answers = []
    i = 1
    for _ in range(int(toks[0])):
        nrows = int(toks[i])
        ncols = int(toks[i + 1])
        i += 2
        answers.append(str(solve(toks[i:i + nrows], nrows, ncols)))
        i += nrows
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    data = ("\n".join(answers) + "\n").encode("utf-8")
    with open(os.path.join(out_dir, name[:-2] + "out"), "wb") as fh:
        fh.write(data)


if __name__ == "__main__":
    main()

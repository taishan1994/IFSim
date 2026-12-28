"""Global bounded Tile and Wave candidate search."""

from itertools import product


def search(tiles, waves=(1, 2, 4), top=16):
    rows = []
    for tile, wave in product(tiles, waves):
        k = float(tile.get("ms", tile) if isinstance(tile, dict) else tile)
        score = k / wave
        rows.append(dict(tile=tile, wave=wave, score=score))
    rows.sort(key=lambda x: x["score"])
    return dict(
        candidates=rows[:top],
        total=len(rows),
        exhaustive=len(rows) <= top,
        source="global_theoretical_tile_search",
    )

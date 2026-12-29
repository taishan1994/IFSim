"""Publish replay samples and threshold choices to the local MkDocs source."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = HERE.parents[2]/"docs"
START = "<!-- p0:begin -->"
END = "<!-- p0:end -->"


def load(suffix):
    return json.loads((HERE/f"pro6000-p0-{suffix}.json").read_text(encoding="utf8"))


def winner(rows, field):
    return max((r for r in rows if r["meets_slo"]),key=lambda r:(round(r[field],7),r["concurrency"]))


def main():
    base = load("replay")["scenarios"]
    pre = base["ttft_input"]["rows"]
    dec = base["tpot_output"]["rows"]
    extra = load("expanded")["rows"] + load("tail")["rows"]
    for rows, n, output in [(pre,19,1),(dec+extra,27,1024)]:
        assert [r["concurrency"] for r in rows] == list(range(1,n+1))
        for row in rows:
            runs = row["runs"]
            assert [r["seed"] for r in runs] == [2,5,7]
            assert all(r["requests"]==row["concurrency"]*10 and r["output"]==output for r in runs)
            rate = 3000*row["requests"]*output/sum(r["elapsed_ms"] for r in runs)
            assert abs(rate-row["output_tps"])<1e-6
            ms = sum(r["ttft_ms" if output==1 else "tpot_ms"] for r in runs)/3
            assert row["meets_slo"] == (all(r["fits"] for r in runs) and ms <= (2000 if output==1 else 30))
    p = winner(pre,"input_tps")
    a = winner(dec,"output_tps")
    b = winner(dec+extra,"output_tps")
    lines = ["| 场景 | 最优 C | 平均 TTFT | 平均 TPOT | 目标吞吐 | 单卡峰值 |",
             "|---|---:|---:|---:|---:|---:|"]
    for name,r in [("输入",p),("输出 · 原页上限",a),("输出 · 放宽页上限",b)]:
        tpot = f'{r["tpot_ms"]:.3f} ms' if r["tpot_ms"] else "不适用"
        rate = r["output_tps"] if r["tpot_ms"] else r["input_tps"]
        lines.append(f'| {name} | {r["concurrency"]} | {r["ttft_ms"]:.2f} ms | {tpot} | **{rate:.2f} token/s** | {r["peak_bytes"]/2**30:.2f} GiB |')
        print(name,lines[-1])
    lines += ["", "输入吞吐在 C=1–5 持平，表中用最大可行并发打破平局。C=1 的平均 TTFT 为 401.61 ms，C=6 为 2309.24 ms。", "",
              "### 长输出逐点结果", "",
              "下表的 TPOT 范围为三个种子各自的请求平均值。最大 ITL 为全部回放的最坏相邻输出间隔。", "",
              "| C | 逻辑页上限 | 平均 TPOT (ms) | 种子范围 (ms) | 最大 ITL (ms) | 输出 token/s | 达标 |",
              "|---:|---:|---:|---:|---:|---:|:---:|"]
    for r in dec+extra:
        c = r["concurrency"]
        samples = [x["tpot_ms"] for x in r["runs"]]
        lines.append(f'| {c} | {10000 if c<=17 else 65536} | {r["tpot_ms"]:.3f} | {min(samples):.3f}–{max(samples):.3f} | {r["max_itl_ms"]:.2f} | {r["output_tps"]:.2f} | {"是" if r["meets_slo"] else "否"} |')
    page = DOC/"deepseek-v41-pro6000.md"
    before,rest = page.read_text(encoding="utf8").split(START)
    page.write_text(before+START+"\n\n"+"\n".join(lines)+"\n\n"+END+rest.split(END)[1],encoding="utf8")


if __name__ == "__main__":
    main()

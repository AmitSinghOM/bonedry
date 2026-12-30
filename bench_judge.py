"""Temporary benchmark: one real judge pass per llama-server setting, on the same machine."""
import json, re, subprocess, sys, time, urllib.request
from pathlib import Path
sys.path[:0] = ["verify", "verify/improve"]
import yaml
import judge_vision as jv, providers as prov, run_improve as ri

PRE = "/opt/llamacpp/llama-server"
M = [str(next(Path(".llamacpp/models").glob("Qwen3VL*.gguf"))), str(next(Path(".llamacpp/models").glob("mmproj*.gguf")))]
manifest = yaml.safe_load(Path("recipes/wizard/v1/manifest.yml").read_text())
imgs = ri.renders_of(Path("gate/wizard_v1/run1"))
raw = []
real = jv._curl_json
def spy(payload, *a, **k):
    r = real(payload, *a, **k)
    raw.append((r.get("choices") or [{}])[0].get("message", {}).get("content"))
    return r
jv._curl_json = spy
P = prov.Provider(id="local", kind="openai", base_url="http://127.0.0.1:8080/v1", model="qwen3-vl-local", api_key_env=None,
                  extra_body={"chat_template_kwargs": {"enable_thinking": False, "thinking": False}})

def run(name, binary, extra):
    log = Path(f"out/{name}.log")
    cmd = [binary, "-m", M[0], "--mmproj", M[1], "--alias", "qwen3-vl-local", "--host", "127.0.0.1", "--port", "8080", "-ngl", "0",
           "-c", "4096", "--parallel", "1", "-b", "512", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
           "--flash-attn", "auto", "--reasoning-budget", "0", *extra]
    with log.open("w") as fh:
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                try:
                    if urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=2).status == 200: break
                except Exception: time.sleep(1)
                if p.poll() is not None: raise RuntimeError("server exited")
            raw.clear(); t = time.time()
            rep = prov.judge_with(P, manifest, imgs); wall = time.time() - t
            peak = next(int(l.split()[1]) // 1024 for l in Path(f"/proc/{p.pid}/status").read_text().splitlines() if l.startswith("VmHWM"))
        finally:
            p.terminate(); p.wait(20)
    tx = log.read_text(errors="replace")
    rd = [(float(a), int(b)) for a, b in re.findall(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", tx)]
    wr = [(float(a), int(b)) for a, b in re.findall(r"\|\s+eval time =\s*([\d.]+) ms /\s*(\d+) tokens", tx)]
    out = {"name": name, "wall_s": round(wall, 1), "read_s": round(sum(x[0] for x in rd) / 1000, 1), "read_tokens": sum(x[1] for x in rd),
           "write_s": round(sum(x[0] for x in wr) / 1000, 1), "write_tokens": sum(x[1] for x in wr), "calls": len(rd), "peak_mb": peak,
           "status": rep.get("status"), "answers": {c.get("id"): c.get("passed", c.get("ok")) for c in rep.get("checks") or []}}
    print(json.dumps(out), flush=True)
    return dict(out, raw=list(raw))

base = ["-ub", "256", "-t", "2", "-tb", "2"]
sets = {
    "threads": [("base", PRE, base), ("read4", PRE, ["-ub", "256", "-t", "2", "-tb", "4"]), ("all4", PRE, ["-ub", "256", "-t", "4", "-tb", "4"]), ("base_again", PRE, base)],
    "build": [("base", PRE, base), ("native", "b-native/bin/llama-server", base), ("openblas", "b-blas/bin/llama-server", base), ("base_again", PRE, base)],
    "image": [("base", PRE, base), ("img512", PRE, [*base, "--image-max-tokens", "512"]), ("img256", PRE, [*base, "--image-max-tokens", "256"]), ("base_again", PRE, base)],
}
Path("out").mkdir(exist_ok=True)
res = []
for item in sets[sys.argv[1]]:
    try: res.append(run(*item))
    except Exception as e: print(item[0], "FAILED", type(e).__name__, e, flush=True)
Path("out/bench.json").write_text(json.dumps(res, indent=1))

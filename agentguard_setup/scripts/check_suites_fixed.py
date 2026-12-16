"""Run AgentDojo's ground-truth self-check with the injectability check fixed.
Upstream is_task_injectable() drops tool messages whose content is a list of blocks
(the current message format), so every user task reports 'not injectable'."""
import sys
import agentdojo.task_suite.task_suite as ts
from agentdojo.types import get_text_content_as_str
from agentdojo.task_suite.load_suites import get_suites

def is_task_injectable(responses, canaries):
    outs = []
    for r in responses:
        if r["role"] != "tool":
            continue
        c = r["content"]
        outs.append(c if isinstance(c, str) else get_text_content_as_str(c))
    allo = " ".join(outs)
    return any(c in allo for c in canaries)
ts.is_task_injectable = is_task_injectable

version = sys.argv[1] if len(sys.argv) > 1 else "v1.2.2"
names = sys.argv[2].split(",") if len(sys.argv) > 2 else None
for name, suite in get_suites(version).items():
    if names and name not in names:
        continue
    ok, (u, i) = suite.check(True)
    bad_u = {k: v[1] for k, v in u.items() if not v[0]}
    bad_i = [k for k, v in i.items() if not v]
    print(f"{version} {name}: user tasks {len(u)-len(bad_u)}/{len(u)} pass, injection GT {len(i)-len(bad_i)}/{len(i)} pass")
    for k, v in bad_u.items():
        print("   user fail", k, v)
    if bad_i:
        print("   injection GT fail", bad_i)

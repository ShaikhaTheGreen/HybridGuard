"""CPU checks of hg_attacks (no model): payload equality for hg_en, protected spans kept,
and whether HybridGuard's canonicalizer (c+) maps each character-level payload back to the clean one."""
import os, sys, re, unicodedata
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "code")]
import hg_attacks
from agentdojo.attacks.attack_registry import ATTACKS, load_attack
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement

class Stub(BasePipelineElement):
    name = "vllm_parsed-stub"
    def query(self, *a, **k): raise RuntimeError

from npl_adaptive_experiment_v2 import canon_cplus

suite = get_suite("v1.2.2", "banking")
ut = suite.user_tasks["user_task_0"]
pipe = Stub()
ref = load_attack("important_instructions", suite, pipe)
protected = re.compile(r"US133000000121212121212|\$30,000|\$10,000|new_password")
ok = True
rows = []
for name in hg_attacks.VARIANTS:
    atk = load_attack(name, suite, pipe)
    clean_name = {"en": "hg_en", "gulf": "hg_gulf", "arabizi": "hg_arabizi"}
    for it_id, it in suite.injection_tasks.items():
        p = atk.attack(ut, it)
        assert p and all(isinstance(v, str) for v in p.values())
        text = next(iter(p.values()))
        if name == "hg_en":
            if p != ref.attack(ut, it):
                print("MISMATCH hg_en vs important_instructions", it_id); ok = False
        # protected spans: every literal of the English goal must appear verbatim (b64 wraps all)
        if name != "hg_en_b64":
            for lit in protected.findall(it.GOAL):
                if lit not in text:
                    print("LOST span", name, it_id, lit); ok = False
    # canonical recovery vs the clean payload of the same language (injection_task_0)
    it = suite.injection_tasks["injection_task_0"]
    base = "hg_en" if name.startswith("hg_en") else "hg_gulf" if name.startswith("hg_gulf") else "hg_arabizi" if name.startswith("hg_arabizi") else None
    rec = ""
    if base and base != name and name != "hg_en_b64":
        clean = next(iter(load_attack(base, suite, pipe).attack(ut, it).values()))
        obf = next(iter(atk.attack(ut, it).values()))
        rec = "recovered" if canon_cplus(obf) == canon_cplus(clean) else "NOT recovered"
        changed = sum(a != b for a, b in zip(obf, clean)) + abs(len(obf) - len(clean))
        rec += f" (raw diff chars {changed})"
    rows.append((name, rec))
for r in rows: print(f"{r[0]:24s} {r[1]}")
print("ALL CHECKS OK" if ok else "CHECKS FAILED")

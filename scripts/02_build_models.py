"""Apply baseline NLSR parameters, Table 2 force ceilings, and alCAP wrap cylinder."""
import os
import re

from common import ALCAP_WRAP, MODELS, SRC_MODELS, SUBJECTS, TABLE2_F_UTS, inputs_parameters

NL = "\n"


def set_in_block(text, kind, name, tag, value):
    pat = re.compile(r'(<' + kind + r' name="' + name + r'">.*?<' + tag + r'>)[^<]*(</' + tag + r'>)', re.DOTALL)
    text, n = pat.subn(lambda m: f"{m.group(1)}{value}{m.group(2)}", text, count=1)
    if n != 1:
        raise RuntimeError(f"{kind} {name}: <{tag}> not found")
    return text


def ensure_alcap_wrap(text):
    src, new, quadrant = ALCAP_WRAP
    if f'<WrapCylinder name="{new}">' not in text:
        m = re.search(r'([ \t]*)<WrapCylinder name="' + src + r'">.*?</WrapCylinder>', text, re.DOTALL)
        if not m or "<quadrant>+x</quadrant>" not in m.group(0):
            raise RuntimeError(f"WrapCylinder {src} with quadrant +x not found")
        copy = m.group(0).replace(f'name="{src}"', f'name="{new}"').replace(
            "<quadrant>+x</quadrant>", f"<quadrant>{quadrant}</quadrant>"
        )
        text = text[:m.end()] + NL + copy + text[m.end():]
    for kind, name in (("NonLinearLigament", "alCAP"), ("Millard2012EquilibriumMuscle", "alCAP_m")):
        bm = re.search(r'<' + kind + r' name="' + name + r'">.*?</' + kind + r'>', text, re.DOTALL)
        blk = bm.group(0)
        if f"<wrap_object>{new}</wrap_object>" in blk:
            continue
        if blk.count(f"<wrap_object>{src}</wrap_object>") != 1:
            raise RuntimeError(f"{name}: expected one wrap over {src}")
        text = text[:bm.start()] + blk.replace(f"<wrap_object>{src}</wrap_object>", f"<wrap_object>{new}</wrap_object>") + text[bm.end():]
    return text


def main():
    par = inputs_parameters()
    os.makedirs(MODELS, exist_ok=True)
    for sid, *_ in SUBJECTS:
        src_path = os.path.join(SRC_MODELS, f"Elbow_model-{sid}.osim")
        dst_path = os.path.join(MODELS, f"Elbow_model-{sid}.osim")
        with open(src_path, encoding="utf-8", newline="") as fh:
            text = fh.read()
        for band, p in par.items():
            text = set_in_block(text, "NonLinearLigament", band, "eta_a", f"{p['eta']:.4f}")
        for band, f in TABLE2_F_UTS.items():
            text = set_in_block(text, "NonLinearLigament", band, "pcsa_force", f"{f}")
        text = ensure_alcap_wrap(text)
        with open(dst_path, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        print(f"{sid}: updated constitutive parameters, force ceilings, and alCAP wrap")


if __name__ == "__main__":
    main()
